use crate::benchmarks;
use crate::client::{Client, PacingState};
use crate::config::{self, DockerConfig, Model};
use crate::shared::{BenchmarkResult, Diagnostic, TaskResult};
use crate::token_tracker::TokenTracker;
use crate::utils::format_duration;
use anyhow::Result;
use std::collections::{HashMap, HashSet};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::LazyLock;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Global tracker for the currently running model process PID.
/// Used by the ctrl-c handler to stop the model gracefully.
pub static CURRENT_MODEL_PID: LazyLock<Mutex<Option<u64>>> = LazyLock::new(|| Mutex::new(None));

/// Re-arm per-model iteration state on the shared benchmark singletons.
///
/// Benchmark instances are stateful singletons whose iteration cursor is reset
/// only in `pre_execute`; this must run at the start of every model's run or
/// every model after the first sees an exhausted cursor and silently scores
/// 0% with zero tasks. Datasets are disk-cached, so re-running `pre_execute`
/// is cheap for the benchmarks that download. A failure is **fatal** (named in
/// the error) rather than a warning: an empty item list would otherwise score
/// a confident-looking 0.0% for a model that was never evaluated.
pub fn rearm_benchmarks(
    model: &Model,
    benchmarks: &[String],
    benchmark_config: &HashMap<String, yaml_serde::Value>,
    docker_config: &DockerConfig,
) -> Result<()> {
    for bench_name in benchmarks {
        let bench_cfg = config::attach_docker_config(
            benchmark_config
                .get(bench_name)
                .cloned()
                .unwrap_or(yaml_serde::Value::Null),
            docker_config,
        );
        if let Err(e) = benchmarks::pre_execute_benchmark(bench_name, &bench_cfg) {
            return Err(anyhow::anyhow!(
                "pre-execute for benchmark '{}' failed before model '{}': {}",
                bench_name,
                model.display_name,
                e
            ));
        }
        // H3 guard: after re-arming, a benchmark that reports 0 total tasks
        // (via `progress`) would silently score 0% for this model, so fail
        // loudly here instead. Benchmarks that do not report `progress`
        // (total unknown) cannot be checked up front; they are covered by
        // the `guard_zero_task_result` check at the end of `run_benchmark`,
        // which rejects any benchmark that finishes without running a task.
        let progress = benchmarks::get_benchmark(bench_name)
            .ok()
            .and_then(|b| b.progress());
        guard_rearmed_task_count(bench_name, &model.display_name, progress)?;
    }
    Ok(())
}

/// H3 guard: pure check that a just re-armed benchmark is not reporting
/// zero total tasks. `None` means the benchmark does not expose a total
/// (open-ended) and is accepted; the zero-task result guard in
/// `run_benchmark` is the catch-all for those.
pub(crate) fn guard_rearmed_task_count(
    bench_name: &str,
    model_display: &str,
    progress: Option<(usize, usize)>,
) -> Result<()> {
    if let Some((_, total)) = progress && total == 0 {
        return Err(anyhow::anyhow!(
            "benchmark '{bench_name}' was re-armed for model '{model_display}' but reports \
             0 tasks — refusing to run; the model would otherwise silently score 0%. \
             Check the benchmark's dataset/config."
        ));
    }
    Ok(())
}

/// H3 guard: pure check that a benchmark actually ran at least one task
/// before its results are recorded as a success. A configured benchmark
/// finishing with 0 tasks (nothing completed, nothing failed) means the
/// run was skipped — e.g. a missing re-arm left an exhausted cursor, or
/// the dataset came up empty — which would otherwise be reported as a
/// confident-looking 0.0% score. The caller records this as a failure,
/// not a success.
pub(crate) fn guard_zero_task_result(bench_name: &str, task_count: usize) -> Result<()> {
    if task_count == 0 {
        return Err(anyhow::anyhow!(
            "benchmark '{bench_name}' finished with 0 tasks (nothing ran) — refusing to \
             record a 0% success; check re-arming (pre_execute) and the dataset"
        ));
    }
    Ok(())
}

/// Runs a model through the given benchmarks and returns (model_results, successful, failed, timings).
/// model_results is a HashMap from benchmark name to the in-memory BenchmarkResult.
///
/// `on_benchmark_done` is called after each benchmark finishes (success or
/// failure) with a snapshot of the results, the full completed list, the
/// failed list, and the number of tasks that benchmark covered. Callers use
/// it to persist progress (throttled, see main) so a run interrupted mid-model
/// still records the completed benchmarks and the next resume skips them
/// instead of re-running. A persistence error aborts the run.
#[allow(clippy::type_complexity)]
pub fn run_model(
    model: &Model,
    benchmarks: &[String],
    benchmark_config: &HashMap<String, yaml_serde::Value>,
    docker_config: &DockerConfig,
    completed_benchmarks: &[String],
    no_resume: bool,
    max_concurrency: usize,
    live: bool,
    on_benchmark_done: &mut dyn FnMut(
        &HashMap<String, BenchmarkResult>,
        &[String],
        &[String],
        u64,
    ) -> Result<()>,
) -> Result<(
    HashMap<String, BenchmarkResult>,
    Vec<String>,
    Vec<String>,
    HashMap<String, Vec<Duration>>,
)> {
    println!("\n  Starting model: {}", model.display_name);
    let process = start_model(&model.cmd)?;
    let mut process_guard = ModelProcessGuard::new(process, model.cmd_stop.clone());

    let client = Client::new_with_model_params(&model.proxy, model.set_params.as_ref())?;
    if let Some(ms) = model.rate_limit_ms {
        client.set_rate_limit(ms);
    }
    if !wait_for_health(&client) {
        return Err(anyhow::anyhow!("Proxy did not become healthy"));
    }

    let mut model_results: HashMap<String, BenchmarkResult> = HashMap::new();
    let mut new_successful = completed_benchmarks.to_vec();
    let mut new_failed = Vec::new();
    let mut per_bench_timings: HashMap<String, Vec<Duration>> = HashMap::new();

    // Invariant (H3): every model's run MUST start with `rearm_benchmarks`,
    // which resets each stateful benchmark singleton's cursor AND verifies
    // the re-arm did not yield a 0-task benchmark. Without it, any model
    // after the first sees an exhausted cursor and silently scores 0%.
    // The guard in `run_benchmark` (`guard_zero_task_result`) is the
    // catch-all: even if a caller forgets this re-arm, a benchmark that
    // finishes with 0 tasks is recorded as a failure, never as a 0% success.
    rearm_benchmarks(model, benchmarks, benchmark_config, docker_config)?;

    let total_benchmarks = benchmarks.len();
    let mut completed_count = 0;
    let mut total_timings = Duration::ZERO;

    for (idx, bench_name) in benchmarks.iter().enumerate() {
        let bench_start = Instant::now();

        let bench_cfg = config::attach_docker_config(
            benchmark_config
                .get(bench_name)
                .cloned()
                .unwrap_or(yaml_serde::Value::Null),
            docker_config,
        );

        let tasks_completed: u64;
        if wait_for_health(&client) {
            println!("  Proxy healthy before {}.", bench_name);
            // Try execute_one first; fall back to execute if not supported
            match run_benchmark(
                bench_name,
                model,
                &client,
                &bench_cfg,
                no_resume,
                max_concurrency,
                live,
            ) {
                Ok(result) => {
                    tasks_completed = result.task_count() as u64;
                    model_results.insert(bench_name.to_string(), result);
                    new_successful.push(bench_name.to_string());
                }
                Err(e) => {
                    eprintln!("  ERROR: {} - {}", bench_name, e);
                    let error_result = BenchmarkResult {
                        scores: std::collections::BTreeMap::new(),
                        breakdowns: std::collections::BTreeMap::new(),
                        error_classification: std::collections::BTreeMap::new(),
                        artifacts: vec![],
                        diagnostics: vec![Diagnostic {
                            level: "error".to_string(),
                            message: e.to_string(),
                        }],
                        raw: serde_json::json!({"error": e.to_string()}),
                    };
                    model_results.insert(bench_name.to_string(), error_result);
                    new_failed.push(bench_name.to_string());
                    tasks_completed = 0;
                }
            }
        } else {
            let message = "proxy not healthy before benchmark execution";
            eprintln!("  ERROR: {} - {}", bench_name, message);
            let error_result = BenchmarkResult {
                scores: std::collections::BTreeMap::new(),
                breakdowns: std::collections::BTreeMap::new(),
                error_classification: std::collections::BTreeMap::new(),
                artifacts: vec![],
                diagnostics: vec![Diagnostic {
                    level: "error".to_string(),
                    message: message.to_string(),
                }],
                raw: serde_json::json!({"error": message}),
            };
            model_results.insert(bench_name.to_string(), error_result);
            new_failed.push(bench_name.to_string());
            tasks_completed = 0;
        }
        let bench_duration = bench_start.elapsed();

        // Record timing and update running sum
        per_bench_timings
            .entry(bench_name.clone())
            .or_default()
            .push(bench_duration);
        total_timings += bench_duration;
        completed_count += 1;

        // Persist progress after each benchmark, throttled (see main): an
        // unconditional full rewrite on every completed benchmark would be
        // O(N²) in serialized bytes at scale. A persistence error aborts the
        // run: silent loss of resume state would be worse.
        if let Err(e) = on_benchmark_done(
            &model_results,
            &new_successful,
            &new_failed,
            tasks_completed,
        ) {
            return Err(anyhow::anyhow!(
                "failed to persist results after benchmark '{}': {}",
                bench_name,
                e
            ));
        }

        // Local ETA based on this model's own timings so far (running sum)
        let remaining_benchmarks = total_benchmarks - completed_count;
        if remaining_benchmarks > 0 {
            let eta_str = if completed_count == 0 {
                "–".to_string()
            } else {
                let mean = total_timings.div_f64(completed_count as f64);
                let eta = mean.mul_f64(remaining_benchmarks as f64);
                format_duration(eta)
            };
            let runtime = format_duration(bench_duration);
            println!(
                "  [benchmark {}/{}] {} runtime: {}, ETA: {}",
                idx + 1,
                total_benchmarks,
                bench_name,
                runtime,
                eta_str
            );
        }
    }

    println!("  Stopping model: {}", model.display_name);
    process_guard.stop();

    Ok((model_results, new_successful, new_failed, per_bench_timings))
}
#[cfg(unix)]
pub fn start_model(cmd: &str) -> Result<Child> {
    let process = unsafe {
        Command::new("/bin/bash")
            .arg("-c")
            .arg(cmd)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .pre_exec(|| {
                // SAFETY: `setsid()` is callable in the child just after fork(),
                // before any threads are spawned in the child, so it cannot
                // interfere with another thread's process group membership.
                // It returns -1 on error; we ignore the result to keep the
                // child running even if it fails to create a new session.
                libc::setsid();
                Ok(())
            })
            .spawn()?
    };
    Ok(process)
}
#[cfg(not(unix))]
pub fn start_model(cmd: &str) -> Result<Child> {
    let process = Command::new("/bin/bash")
        .arg("-c")
        .arg(cmd)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(process)
}
pub struct ModelProcessGuard {
    cmd_stop: Option<String>,
    process: Option<Child>,
}

impl ModelProcessGuard {
    pub fn new(process: Child, cmd_stop: Option<String>) -> Self {
        let pid = process.id() as u64;
        *CURRENT_MODEL_PID
            .lock()
            .expect(crate::shared::MUTEX_PANIC_MSG) = Some(pid);
        Self {
            cmd_stop,
            process: Some(process),
        }
    }

    pub fn stop(&mut self) {
        // Clear the global PID first to prevent double-kills from ctrl-c handler
        *CURRENT_MODEL_PID
            .lock()
            .expect(crate::shared::MUTEX_PANIC_MSG) = None;
        if let Some(process) = self.process.take() {
            stop_model(&self.cmd_stop, process);
        }
    }
}

impl Drop for ModelProcessGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Per-task checkpoint file path: `benchmark_results/checkpoints/{model}__{bench}.jsonl`.
fn checkpoint_path(model_name: &str, bench_name: &str) -> PathBuf {
    let safe: String = model_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    Path::new(CHECKPOINT_DIR).join(format!("{safe}__{bench_name}.jsonl"))
}

const CHECKPOINT_DIR: &str = "benchmark_results/checkpoints";

/// Load previously completed tasks from a JSONL checkpoint. Malformed lines are skipped.
fn load_checkpoint(path: &Path) -> Vec<TaskResult> {
    let Ok(content) = std::fs::read_to_string(path) else { return Vec::new() };
    content
        .lines()
        .filter_map(|line| serde_json::from_str::<TaskResult>(line).ok())
        .collect()
}

/// Global lock serializing checkpoint appends so concurrent worker threads
/// cannot interleave their writes and corrupt the JSONL file.
static CHECKPOINT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Append a single task result to the checkpoint file (creates parent dirs if needed).
/// Thread-safe: holds a global lock and writes the JSON line + newline in a
/// single `write_all` so concurrent workers cannot interleave.
fn append_checkpoint(path: &Path, task: &TaskResult) -> Result<()> {
    use std::io::Write;
    let _guard = CHECKPOINT_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut line = serde_json::to_string(task)?;
    line.push('\n');
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    f.write_all(line.as_bytes())?;
    f.flush()?;
    Ok(())
}

/// Remove all checkpoint files (called on `--no-resume`).
pub fn clear_all_checkpoints() {
    let _ = std::fs::remove_dir_all(CHECKPOINT_DIR);
}

/// Count of checkpoint-append failures during this process, surfaced in the
/// warning line so repeated failures are visible at a glance.
static CHECKPOINT_WRITE_FAILURES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Report a failed checkpoint append without aborting the run.
///
/// A failed checkpoint write must NOT kill an in-flight run (the benchmark
/// results are still being produced), but the progress loss is real: if the
/// run is interrupted before the next successful write, the tasks completed
/// since the last good write are lost on resume. So every failure logs a
/// prominent warning with the path, the error, and a running failure count
/// instead of being silently dropped.
fn checkpoint_write_failed(path: &Path, err: &anyhow::Error) {
    let n = CHECKPOINT_WRITE_FAILURES.fetch_add(1, Ordering::Relaxed) + 1;
    eprintln!(
        "⚠️  WARNING: checkpoint write failed (failure #{n}): path={} error={} — \
         in-flight progress will not be resumable until the next successful write",
        path.display(),
        err
    );
}

/// Runs a single benchmark via `execute_one`.
///
/// Accepts the model-level `&Client` (P6.5) and creates a fresh session
/// per benchmark so conversation history does not leak across benchmarks.
/// Creates a `TokenTracker` and passes it to each `execute_one` call. After each task,
/// takes a snapshot of the tracker to compute the per-task token delta and annotates
/// the `TaskResult` with those counts.
///
/// Supports per-task checkpointing (resume from an interrupted run) and parallel
/// execution (when `max_concurrency > 1` and the benchmark opts in via `max_parallel`).
fn run_benchmark(
    bench_name: &str,
    model: &Model,
    client: &Client,
    bench_cfg: &yaml_serde::Value,
    no_resume: bool,
    max_concurrency: usize,
    live: bool,
) -> Result<BenchmarkResult> {
    let bench_ref: Option<&dyn benchmarks::Benchmark> =
        benchmarks::get_benchmark(bench_name).ok();

    let mut task_results: Vec<TaskResult> = Vec::new();
    let mut passed_count: usize = 0;

    // --- Per-task checkpoint (resume from an interrupted run) ---
    let cp_path = checkpoint_path(&model.display_name, bench_name);
    let cp_enabled = !no_resume
        && bench_ref
            .map(|b| b.supports_task_resume())
            .unwrap_or(false);
    if cp_enabled && cp_path.exists() {
        let saved = load_checkpoint(&cp_path);
        if !saved.is_empty() {
            let ids: HashSet<String> = saved.iter().map(|t| t.task_id.clone()).collect();
            let matched = bench_ref.map(|b| b.load_completed_ids(&ids)).unwrap_or(0);
            if matched > 0 {
                println!(
                    "    {bench_name}: resuming — {matched} of {} checkpointed tasks recognized",
                    saved.len()
                );
                passed_count = saved.iter().filter(|t| t.passed).count();
                task_results = saved;
            } else {
                eprintln!(
                    "    {bench_name}: checkpoint has {} tasks but none match the current item list — starting fresh",
                    saved.len()
                );
                let _ = std::fs::remove_file(&cp_path);
            }
        }
    }

    // --- Determine parallelism ---
    // Global pacing (P-2): a shared pacer so the AGGREGATE send rate of all
    // parallel workers stays at ≤ 1 send per rate_limit_ms, instead of each
    // worker independently pacing (which would yield N× the provider rate).
    let pacing: Option<Arc<PacingState>> = model
        .rate_limit_ms
        .map(|ms| Arc::new(PacingState::new(Duration::from_millis(ms))));

    let parallel_n: usize = if let Some(b) = bench_ref
        && let Some((done, total)) = b.progress()
        && total > done
    {
        max_concurrency.min(b.max_parallel()).min(total - done)
    } else {
        1
    };

    if parallel_n > 1 {
        run_benchmark_parallel(
            bench_name,
            model,
            bench_cfg,
            parallel_n,
            &mut task_results,
            &mut passed_count,
            cp_enabled,
            &cp_path,
            live,
            &pacing,
        )?;
    } else {
        // --- Sequential path ---
        let session = client.fresh_session();
        if let Some(p) = &pacing {
            session.set_shared_pacing(Some(p.clone()));
        }
        let mut tracker = TokenTracker::new(session);

        loop {
            // Snapshot before the task
            let (prev_output, prev_thinking) = tracker.snapshot();
            let (prev_tc_total, prev_tc_valid, prev_tc_invalid) = tracker.tool_call_snapshot();

            match benchmarks::execute_benchmark_one(bench_name, model, bench_cfg, &mut tracker) {
                Ok(Some(mut task_result)) => {
                    // Annotate with per-task token delta from tracker
                    let (curr_output, curr_thinking) = tracker.snapshot();
                    task_result.output_tokens = curr_output.saturating_sub(prev_output);
                    task_result.thinking_tokens = curr_thinking.saturating_sub(prev_thinking);

                    // Annotate with per-task tool call delta from tracker
                    let (curr_tc_total, curr_tc_valid, curr_tc_invalid) = tracker.tool_call_snapshot();
                    task_result.tool_calls_total = curr_tc_total.saturating_sub(prev_tc_total);
                    task_result.tool_calls_valid = curr_tc_valid.saturating_sub(prev_tc_valid);
                    task_result.tool_calls_invalid = curr_tc_invalid.saturating_sub(prev_tc_invalid);

                    if task_result.passed { passed_count += 1; }
                    if live { print_task_live(&task_result); }
                    if cp_enabled {
                        if let Err(e) = append_checkpoint(&cp_path, &task_result) {
                            checkpoint_write_failed(&cp_path, &e);
                        }
                    }
                    task_results.push(task_result);

                    // Throttled progress line with pass count.
                    if let Some(b) = bench_ref
                        && let Some((done, total)) = b.progress()
                        && should_report_progress(done, total)
                    {
                        let pct = (done * 100) / total;
                        println!("    {bench_name}: {done}/{total} ({pct}%) passed {passed_count}/{done}");
                    }
                }
                Ok(None) => break,
                Err(e) => return Err(e),
            }
        }
    }

    // Check if benchmark supports batch evaluation
    if let Ok(bench) = benchmarks::get_benchmark(bench_name) {
        match bench.batch_evaluate(&task_results, bench_cfg) {
            Ok(Some(new_results)) => task_results = new_results,
            Ok(None) => { /* batch evaluator chose not to modify results */ }
            Err(e) => {
                return Err(anyhow::anyhow!(
                    "batch evaluation failed for {}: {}",
                    bench_name,
                    e
                ));
            }
        }
    }

    // H3 guard: 0 task results means nothing ran (e.g. a missing re-arm
    // left the cursor exhausted, or the dataset is empty). Failing here
    // makes `run_model` record the benchmark in the *failed* list with a
    // diagnostic instead of storing an empty result that reports a silent
    // 0%. The checkpoint (if any) is deliberately kept on this error path
    // since nothing has been verified this run.
    guard_zero_task_result(bench_name, task_results.len())?;

    // Benchmark completed successfully — remove the checkpoint.
    if cp_enabled { let _ = std::fs::remove_file(&cp_path); }

    Ok(BenchmarkResult::from_task_results(task_results))
}

/// Print one task's question/answers as a fixed-width, single-line block for
/// `--live`. Every cell has a constant width so blocks line up in the
/// terminal, and because the whole block is one `println!` (one write) the
/// parallel workers' blocks never interleave mid-line.
fn print_task_live(task: &TaskResult) {
    println!("{}", format_task_live_line(task));
}

/// Pure formatting for `--live`: builds the fixed-width single-line block.
/// Split out from `print_task_live` so the layout is unit-testable.
fn format_task_live_line(task: &TaskResult) -> String {
    let meta = task.metadata.as_ref().and_then(|v| v.as_object());
    let get = |k: &str| {
        meta.and_then(|m| m.get(k))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    };
    let expected = get("expected");
    let predicted = get("predicted");
    let expected_text = get("expected_text");

    // MCQ knowledge benchmarks carry expected/predicted. IFEval instead
    // reports how many instructions were followed; carwash has neither, so
    // both cells just show "-".
    let (exp_cell, pred_cell): (String, String) = if !expected.is_empty() || !predicted.is_empty()
    {
        // For expected: "letter (option text)". Short options fit in full;
        // long ones show their last 10 chars (ellipsised) so the cell stays
        // bounded while still hinting at the actual answer.
        let exp = if expected_text.is_empty() {
            if expected.is_empty() { "-".into() } else { expected }
        } else {
            let text = expected_text.split_whitespace().collect::<Vec<_>>().join(" ");
            let shown = if text.chars().count() <= 10 {
                text
            } else {
                // Last 10 chars (answer tails land at the end), trimmed of edge space.
                let tail: String = text.chars().rev().take(10)
                    .collect::<Vec<_>>().into_iter().rev().collect();
                format!("…{}", tail.trim())
            };
            if expected.is_empty() { shown } else { format!("{} ({})", expected, shown) }
        };
        (
            exp,
            if predicted.is_empty() { "(none)".into() } else { predicted },
        )
    } else if let (Some(followed), Some(total)) = (
        meta.and_then(|m| m.get("instruction_followed")).and_then(|v| v.as_u64()),
        meta.and_then(|m| m.get("instruction_total")).and_then(|v| v.as_u64()),
    ) {
        (format!("{}/{} instr", followed, total), "-".into())
    } else {
        ("-".into(), "-".into())
    };

    // Prefer the TAIL of the model's response — that's where CoT answers land.
    // Fall back to the raw response (carwash) or, for older checkpoints and
    // benchmarks without either, to the question. Collapse whitespace so the
    // block stays a single line.
    let (snippet_raw, from_response) = if !get("response_tail").is_empty() {
        (get("response_tail"), true)
    } else if !get("response").is_empty() {
        (get("response"), true)
    } else {
        (get("question"), false)
    };
    let collapsed: String = snippet_raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let snippet: String = if from_response {
        // Response: the END is the useful part (final answer / last step).
        collapsed
            .chars()
            .rev()
            .take(50)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    } else {
        // Question fallback: the beginning is the useful part.
        collapsed.chars().take(60).collect()
    };

    let verdict = if task.passed { "PASS" } else { "FAIL" };
    format!(
        "    [{:<12}] {:<4} | exp: {:<15} | pred: {} | {}",
        task.task_id, verdict, exp_cell, pred_cell, snippet
    )
}

/// Parallel execution path: spawns `n_workers` threads, each with its own
/// `Client` (the blocking reqwest client is `!Send`) and `TokenTracker`.
/// Each worker calls `execute_one` in a loop; the benchmark's mutex-protected
/// cursor ensures each task is claimed exactly once.
fn run_benchmark_parallel(
    bench_name: &str,
    model: &Model,
    bench_cfg: &yaml_serde::Value,
    n_workers: usize,
    task_results: &mut Vec<TaskResult>,
    passed_count: &mut usize,
    cp_enabled: bool,
    cp_path: &Path,
    live: bool,
    pacing: &Option<Arc<PacingState>>,
) -> Result<()> {
    let new_results: Arc<Mutex<Vec<TaskResult>>> = Arc::new(Mutex::new(Vec::new()));
    // Seed with the checkpoint-resumed count so the live progress line shows
    // the total pass count, not just tasks completed in this run.
    let passed = Arc::new(AtomicUsize::new(*passed_count));
    let failed: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let cp_path_owned = cp_path.to_path_buf();

    std::thread::scope(|s| {
        for _ in 0..n_workers {
            let new_results = Arc::clone(&new_results);
            let passed = Arc::clone(&passed);
            let failed = Arc::clone(&failed);
            let cp_path = cp_path_owned.clone();

            s.spawn(move || {
                // Each worker gets its own client (blocking reqwest is !Send).
                let Ok(worker_client) =
                    Client::new_with_model_params(&model.proxy, model.set_params.as_ref())
                else {
                    *failed.lock().expect(crate::shared::MUTEX_PANIC_MSG) = Some(format!(
                        "failed to create worker client for proxy {}", model.proxy
                    ));
                    return;
                };
                // P-2: share the model-level pacer across all workers so the
                // aggregate provider rate is bounded, not N × the per-worker rate.
                if let Some(p) = pacing {
                    worker_client.set_shared_pacing(Some(p.clone()));
                }
                if let Some(ms) = model.rate_limit_ms {
                    worker_client.set_rate_limit(ms);
                }
                let mut tracker = TokenTracker::new(worker_client.fresh_session());

                loop {
                    if failed.lock().expect(crate::shared::MUTEX_PANIC_MSG).is_some() { break; }

                    let (prev_output, prev_thinking) = tracker.snapshot();
                    let (prev_tc_t, prev_tc_v, prev_tc_i) = tracker.tool_call_snapshot();

                    match benchmarks::execute_benchmark_one(bench_name, model, bench_cfg, &mut tracker) {
                        Ok(Some(mut task_result)) => {
                            let (co, ct) = tracker.snapshot();
                            task_result.output_tokens = co.saturating_sub(prev_output);
                            task_result.thinking_tokens = ct.saturating_sub(prev_thinking);
                            let (tc_t, tc_v, tc_i) = tracker.tool_call_snapshot();
                            task_result.tool_calls_total = tc_t.saturating_sub(prev_tc_t);
                            task_result.tool_calls_valid = tc_v.saturating_sub(prev_tc_v);
                            task_result.tool_calls_invalid = tc_i.saturating_sub(prev_tc_i);

                            if task_result.passed {
                                passed.fetch_add(1, Ordering::Relaxed);
                            }
                            if live { print_task_live(&task_result); }
                            if cp_enabled {
                                if let Err(e) = append_checkpoint(&cp_path, &task_result) {
                                    checkpoint_write_failed(&cp_path, &e);
                                }
                            }

                            new_results.lock().expect(crate::shared::MUTEX_PANIC_MSG).push(task_result);

                            // Progress line (may interleave across workers).
                            if let Some((done, total)) =
                                benchmarks::get_benchmark(bench_name).ok().and_then(|b| b.progress())
                                && should_report_progress(done, total)
                            {
                                let pct = (done * 100) / total;
                                println!(
                                    "    {bench_name}: {done}/{total} ({pct}%) passed {}/{done}",
                                    passed.load(Ordering::Relaxed)
                                );
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            *failed.lock().expect(crate::shared::MUTEX_PANIC_MSG) = Some(e.to_string());
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = failed.lock().expect(crate::shared::MUTEX_PANIC_MSG).take() {
        return Err(anyhow::anyhow!("parallel execution of {bench_name} failed: {err}"));
    }
    task_results.extend(std::mem::take(
        &mut *new_results.lock().expect(crate::shared::MUTEX_PANIC_MSG),
    ));
    *passed_count = passed.load(Ordering::Relaxed);
    Ok(())
}

/// Decides whether to emit a progress line for a task that just completed at
/// index `done` (of `total`). Reports on even `(total / 20).max(1)` steps
/// (at most ~20 lines per benchmark) plus the final task.
fn should_report_progress(done: usize, total: usize) -> bool {
    if total == 0 {
        return false;
    }
    // Aim for ~20 updates, but never skip more than 50 tasks between lines
    // so long benchmarks (10k+ questions) still give visible progress.
    let step = ((total / 20).max(1)).min(50);
    done == 1 || done % step == 0 || done == total
}

pub fn wait_for_health(client: &Client) -> bool {
    // Fast path: a health check succeeded recently, skip redundant roundtrips.
    // Benchmarks within a model share the same Client, so this avoids 80+
    // repeated HTTP health checks across a run.
    if client.recently_healthy(Duration::from_secs(30)) {
        return true;
    }
    const STABLE_HEALTH_CHECKS: usize = 2;
    let timeout = Duration::from_secs(120);
    let poll = Duration::from_secs(2);
    let deadline = Instant::now() + timeout;
    let mut consecutive_successes = 0;

    while Instant::now() < deadline {
        match client.check_health() {
            Ok(_) => {
                consecutive_successes += 1;
                if consecutive_successes >= STABLE_HEALTH_CHECKS {
                    client.mark_healthy();
                    return true;
                }
                std::thread::sleep(poll);
            }
            Err(_) => {
                consecutive_successes = 0;
                std::thread::sleep(poll);
            }
        }
    }
    false
}
pub fn stop_model(cmd_stop: &Option<String>, mut process: Child) {
    let mut stopped = false;
    if let Some(cmd) = cmd_stop
        && let Ok(output) = Command::new("/bin/bash").arg("-c").arg(cmd).output()
        && output.status.success()
    {
        stopped = true;
        std::thread::sleep(Duration::from_secs(1));
    }
    let pid = process.id();
    if !stopped {
        crate::shared::graceful_kill_process(pid);
    }
    let _ = process.wait();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::sync::Mutex;

    /// Serialize tests that touch the global CURRENT_MODEL_PID to avoid
    /// flakiness when tests run in parallel.
    static TEST_PID_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn should_report_progress_on_steps_and_final() {
        // 12032 tasks: step = min(601, 50) = 50 → reports at 1, 50, 100, ... and 12032.
        assert!(should_report_progress(1, 12032));
        assert!(!should_report_progress(2, 12032));
        assert!(should_report_progress(50, 12032));
        assert!(!should_report_progress(51, 12032));
        assert!(should_report_progress(100, 12032));
        assert!(should_report_progress(12032, 12032));
        // Small totals: step clamps to 1 -> every task reported.
        assert!(should_report_progress(1, 5));
        assert!(should_report_progress(5, 5));
        // Degenerate totals.
        assert!(!should_report_progress(0, 0));
        assert!(should_report_progress(1, 1));
    }

    #[test]
    fn wait_for_health_returns_true_for_healthy_proxy() {
        let mut server = mockito::Server::new();
        let mock = server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"data":[{"id":"test-model"}]}"#)
            .expect(2)
            .create();
        let client = Client::new(&server.url()).unwrap();
        assert!(wait_for_health(&client));
        mock.assert();
    }

    #[test]
    fn rearm_benchmarks_fails_hard_naming_benchmark() {
        // pre-execute failure must be fatal and name the offending benchmark
        // (an empty item list would otherwise report a confident 0.0%).
        let model = Model {
            model_name: "m".to_string(),
            display_name: "Model A".to_string(),
            cmd: "true".to_string(),
            proxy: "http://127.0.0.1:1".to_string(),
            cmd_stop: None,
            set_params: None,
            rate_limit_ms: None,
        };
        let cfgs: HashMap<String, yaml_serde::Value> = HashMap::new();
        let docker = DockerConfig::default();
        let err = rearm_benchmarks(&model, &["does_not_exist".to_string()], &cfgs, &docker)
            .expect_err("pre_execute failure must abort the re-arm");
        let msg = err.to_string();
        assert!(
            msg.contains("does_not_exist"),
            "error should name the failing benchmark: {msg}"
        );
        assert!(
            msg.contains("Model A"),
            "error should name the model: {msg}"
        );
    }

    // ---- H3 zero-task guard tests ----

    #[test]
    fn guard_zero_task_result_rejects_empty_success() {
        // A benchmark that "succeeded" without running any task must be
        // rejected with an error that names the benchmark.
        let err = guard_zero_task_result("base64", 0)
            .expect_err("a 0-task result must be rejected, not recorded as success");
        let msg = err.to_string();
        assert!(
            msg.contains("base64"),
            "error should name the failing benchmark: {msg}"
        );
        assert!(
            msg.contains("0 tasks"),
            "error should explain nothing ran: {msg}"
        );
        // Any non-empty result is accepted.
        assert!(guard_zero_task_result("base64", 1).is_ok());
        assert!(guard_zero_task_result("base64", 100).is_ok());
    }

    #[test]
    fn guard_rearmed_task_count_rejects_zero_total() {
        // Re-arm produced 0 total tasks → hard failure naming bench + model.
        let err = guard_rearmed_task_count("base64", "Model A", Some((0, 0)))
            .expect_err("a re-arm yielding 0 total tasks must fail loudly");
        let msg = err.to_string();
        assert!(
            msg.contains("base64"),
            "error should name the benchmark: {msg}"
        );
        assert!(
            msg.contains("Model A"),
            "error should name the model: {msg}"
        );
        // Non-zero total is fine (done may be > 0 on resume).
        assert!(guard_rearmed_task_count("base64", "Model A", Some((0, 2))).is_ok());
        assert!(guard_rearmed_task_count("base64", "Model A", Some((1, 2))).is_ok());
        // No reported total (open-ended benchmark) is accepted up front;
        // the zero-task result guard in run_benchmark covers it at the end.
        assert!(guard_rearmed_task_count("base64", "Model A", None).is_ok());
    }

    #[test]
    fn model_process_guard_sets_and_clears_pid() {
        let _guard = TEST_PID_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let child = Command::new("sh").arg("-c").arg("exit 0").spawn().unwrap();
        let pid = child.id() as u64;
        let mut guard = ModelProcessGuard::new(child, None);
        assert_eq!(
            *CURRENT_MODEL_PID
                .lock()
                .expect(crate::shared::MUTEX_PANIC_MSG),
            Some(pid)
        );
        guard.stop();
        assert_eq!(
            *CURRENT_MODEL_PID
                .lock()
                .expect(crate::shared::MUTEX_PANIC_MSG),
            None
        );
    }

    // ---- ETA running-sum math tests ----

    /// Verify the running-sum ETA math (used inside `run_model`) produces results
    /// identical to the equivalent Vec-based recomputation.
    ///
    /// The loop in `run_model` does:
    ///   total_timings += bench_duration;
    ///   completed_count += 1;
    ///   mean = total_timings / completed_count;
    ///   eta = mean * (total_benchmarks - completed_count);
    ///
    /// The Vec-based equivalent does:
    ///   mean = timings.iter().sum::<Duration>() / timings.len();
    ///   eta = mean * remaining;
    #[test]
    fn eta_running_sum_matches_vec_based() {
        let timings = [
            Duration::from_secs(10),
            Duration::from_secs(20),
            Duration::from_secs(30),
            Duration::from_secs(15),
            Duration::from_secs(25),
        ];
        let total_benchmarks = timings.len();

        // Running-sum computation (mirrors the code in run_model)
        let mut total_timings = Duration::ZERO;
        let mut completed_count = 0usize;
        for (idx, &t) in timings.iter().enumerate() {
            total_timings += t;
            completed_count += 1;
            let remaining = total_benchmarks - completed_count;
            if remaining == 0 {
                continue;
            }
            let mean = total_timings.div_f64(completed_count as f64);
            let eta_running = mean.mul_f64(remaining as f64);

            // Vec-based recomputation: mean of all timings so far * remaining
            let mean_vec = timings[..=idx]
                .iter()
                .sum::<Duration>()
                .div_f64((idx + 1) as f64);
            let eta_vec = mean_vec.mul_f64(remaining as f64);

            assert_eq!(
                eta_running, eta_vec,
                "step {}: running-sum ETA ({:?}) != vec-based ETA ({:?})",
                idx, eta_running, eta_vec
            );
        }
    }

    #[test]
    fn eta_with_varied_durations() {
        // Use sub-second durations to test fractional arithmetic
        let timings = [
            Duration::from_millis(150),
            Duration::from_millis(350),
            Duration::from_millis(250),
            Duration::from_millis(450),
            Duration::from_millis(100),
            Duration::from_millis(300),
        ];
        let total_benchmarks = timings.len();

        let mut total_timings = Duration::ZERO;
        let mut completed_count = 0usize;
        for (idx, &t) in timings.iter().enumerate() {
            total_timings += t;
            completed_count += 1;
            let remaining = total_benchmarks - completed_count;
            if remaining == 0 {
                continue;
            }
            let mean = total_timings.div_f64(completed_count as f64);
            let eta_running = mean.mul_f64(remaining as f64);

            // Recompute from vec prefix
            let mean_vec = timings[..=idx]
                .iter()
                .sum::<Duration>()
                .div_f64((idx + 1) as f64);
            let eta_vec = mean_vec.mul_f64(remaining as f64);

            assert_eq!(
                eta_running, eta_vec,
                "step {}: running ETA {:?} != vec ETA {:?}",
                idx, eta_running, eta_vec
            );
        }
    }

    #[test]
    fn eta_zero_remaining_after_last_benchmark() {
        // After the last benchmark, remaining == 0, so eta == 0
        let timings = [Duration::from_secs(10), Duration::from_secs(20)];
        let total_benchmarks = 2;

        let mut total_timings = Duration::ZERO;
        let mut completed_count = 0usize;
        for (idx, &t) in timings.iter().enumerate() {
            total_timings += t;
            completed_count += 1;
            let remaining = total_benchmarks - completed_count;
            if remaining == 0 {
                // The loop in run_model skips ETA output when remaining == 0.
                assert_eq!(idx + 1, total_benchmarks, "should be last iteration");
                continue;
            }
            let mean = total_timings.div_f64(completed_count as f64);
            let eta = mean.mul_f64(remaining as f64);
            assert!(
                eta > Duration::ZERO,
                "ETA should be positive before last bench"
            );
        }
    }

    #[test]
    fn eta_first_benchmark_estimate() {
        // After the first benchmark, mean = first duration, eta = mean * (N-1)
        let first = Duration::from_secs(30);
        let total_benchmarks = 5;

        let total_timings = first;
        let completed_count = 1usize;
        let remaining = total_benchmarks - completed_count;
        let mean = total_timings.div_f64(completed_count as f64);
        let eta = mean.mul_f64(remaining as f64);

        // mean == first, eta == first * 4
        let expected_eta = first.mul_f64(remaining as f64);
        assert_eq!(eta, expected_eta);
        assert_eq!(mean, first);
    }

    // ---- Per-task checkpoint tests ----

    fn tmp_checkpoint_path(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("lbr_cp_test_{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("model__bench.jsonl")
    }

    #[test]
    fn checkpoint_append_load_roundtrip() {
        let path = tmp_checkpoint_path("roundtrip");
        let t0 = TaskResult::new("task-0", true, 1.0, vec!["a".into()]);
        let t1 = TaskResult::new("task-1", false, 0.0, vec!["b".into()]);
        append_checkpoint(&path, &t0).unwrap();
        append_checkpoint(&path, &t1).unwrap();
        let loaded = load_checkpoint(&path);
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].task_id, "task-0");
        assert!(loaded[0].passed);
        assert_eq!(loaded[1].task_id, "task-1");
        assert!(!loaded[1].passed);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    // A checkpoint write that cannot succeed (disk full, read-only path, …)
    // must return Err and flow into the warning reporter — never panic or
    // abort the run. A path through a regular file is guaranteed unwritable
    // on every platform, so no permissions are required for this test.
    #[test]
    fn checkpoint_write_failure_warns_without_panicking() {
        let dir = std::env::temp_dir()
            .join(format!("lbr_cp_nonwritable_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let blocker = dir.join("blocker");
        std::fs::write(&blocker, b"not a directory").unwrap();
        let bad_path = blocker.join("cp.jsonl");

        let task = TaskResult::new("task-x", true, 1.0, vec!["a".into()]);
        let before = CHECKPOINT_WRITE_FAILURES.load(Ordering::Relaxed);
        let err = append_checkpoint(&bad_path, &task)
            .expect_err("writing through a regular file must fail, not panic");

        // The failure path logs a warning and advances the count — it must
        // not panic.
        checkpoint_write_failed(&bad_path, &err);
        assert!(
            CHECKPOINT_WRITE_FAILURES.load(Ordering::Relaxed) > before,
            "failure counter must advance on a failed write"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checkpoint_load_skips_malformed_lines() {
        let path = tmp_checkpoint_path("malformed");
        std::fs::write(&path, "not json\n{\n{}").unwrap();
        assert!(load_checkpoint(&path).is_empty());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn checkpoint_concurrent_appends_not_corrupted() {
        // 8 threads x 50 appends: every line must be a valid TaskResult JSON.
        let path = tmp_checkpoint_path("concurrent");
        let n_threads = 8;
        let per_thread = 50;
        std::thread::scope(|s| {
            for t in 0..n_threads {
                let path = path.clone();
                s.spawn(move || {
                    for i in 0..per_thread {
                        let task = TaskResult::new(
                            format!("task-{}-{}", t, i),
                            i % 2 == 0,
                            1.0,
                            vec![],
                        );
                        append_checkpoint(&path, &task).unwrap();
                    }
                });
            }
        });
        let loaded = load_checkpoint(&path);
        assert_eq!(
            loaded.len(),
            n_threads * per_thread,
            "concurrent appends must not corrupt the checkpoint"
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn live_line_fixed_width_for_mcq_tasks() {
        let long_snippet = "z".repeat(200);
        let t_fail = TaskResult::new("task-1", false, 0.0, vec!["physics".into()])
            .with_metadata(Some(serde_json::json!({
                "question": long_snippet, "expected": "D", "predicted": "B",
            })));
        let t_pass = TaskResult::new("task-12031", true, 1.0, vec![])
            .with_metadata(Some(serde_json::json!({
                "question": long_snippet, "expected": "A", "predicted": "A",
            })));

        let l1 = format_task_live_line(&t_fail);
        let l2 = format_task_live_line(&t_pass);
        assert_eq!(l1.len(), l2.len(), "equal-length snippets must yield equal-width lines");
        assert!(l1.contains("FAIL"));
        assert!(l2.contains("PASS"));
        assert!(l1.contains("exp: D"));
        assert!(l1.contains("pred: B"));
        assert!(l2.contains("exp: A"));
        // Question-fallback snippet capped at 60 chars (response tails use 50).
        let snippet_count = l1.matches('z').count();
        assert_eq!(snippet_count, 60, "question-fallback snippet must be capped at 60 chars");
    }

    #[test]
    fn live_line_prefers_response_tail() {
        let t = TaskResult::new("task-9", false, 0.0, vec![])
            .with_metadata(Some(serde_json::json!({
                "question": "Q".repeat(100),
                "expected": "C",
                "predicted": "A",
                "response_tail": "blah blah\nblah. Therefore, the answer is (A).",
            })));
        let line = format_task_live_line(&t);
        // Shows the END of the response, not the question.
        assert!(line.contains("the answer is (A)."), "line: {}", line);
        assert!(!line.contains('Q'), "line must not show the question: {}", line);
        // Tails are capped at 50 chars.
        let after_last_pipe = line.rsplit('|').next().unwrap();
        assert!(after_last_pipe.trim().chars().count() <= 50, "line: {}", line);
        // Whitespace collapsed: single line.
        assert!(!line.contains('\n'));
    }

    #[test]
    fn live_line_shows_option_text_when_short() {
        let t_short = TaskResult::new("task-1", true, 1.0, vec![])
            .with_metadata(Some(serde_json::json!({
                "expected": "A", "predicted": "A",
                "expected_text": "$200", "predicted_text": "$200",
            })));
        let line = format_task_live_line(&t_short);
        assert!(line.contains("exp: A ($200)"), "line: {}", line);
        assert!(line.contains("pred: A |"), "pred column should be tight: {}", line);

        // Long option text (>10 chars) shows its last 10 chars, ellipsised.
        let t_long = TaskResult::new("task-2", true, 1.0, vec![])
            .with_metadata(Some(serde_json::json!({
                "expected": "B", "predicted": "B",
                "expected_text": "The correct pricing strategy here", "predicted_text": "The correct pricing strategy here",
            })));
        let line = format_task_live_line(&t_long);
        assert!(line.contains("exp: B (…ategy here)"), "line: {}", line);
        assert!(!line.contains("pricing"), "line: {}", line);
    }

    #[test]
    fn live_line_ifeval_and_missing_metadata() {
        let ifeval = TaskResult::new("task-7", false, 0.92, vec!["lowercase".into()])
            .with_metadata(Some(serde_json::json!({
                "instruction_followed": 12, "instruction_total": 13,
            })));
        let line = format_task_live_line(&ifeval);
        assert!(line.contains("12/13 instr"));

        let bare = TaskResult::new("task-0", true, 1.0, vec![]);
        let line = format_task_live_line(&bare);
        assert!(line.contains("PASS"));
        assert!(line.contains("exp: -"));
        assert!(line.contains("pred: -"));
    }
}
