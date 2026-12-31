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
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};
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
            .and_then(super::benchmarks::Benchmark::progress);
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
    if let Some((_, total)) = progress
        && total == 0
    {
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

/// Runs a model through the given benchmarks and returns (`model_results`, successful, failed, timings).
/// `model_results` is a `HashMap` from benchmark name to the in-memory `BenchmarkResult`.
///
/// `on_benchmark_done` is called after each benchmark finishes (success or
/// failure) with a snapshot of the results, the full completed list, the
/// failed list, and the number of tasks that benchmark covered. Callers use
/// it to persist progress (throttled, see main) so a run interrupted mid-model
/// still records the completed benchmarks and the next resume skips them
/// instead of re-running. A persistence error aborts the run.
type ModelRunOutput = (
    HashMap<String, BenchmarkResult>,
    Vec<String>,
    Vec<String>,
    HashMap<String, Vec<Duration>>,
);

/// Marker for failures that happen before any benchmark can execute.
///
/// The binary uses this to record a failed model and continue with the next
/// model. Benchmark execution and persistence errors deliberately do not use
/// this marker: those errors must still abort the run.
#[derive(Debug)]
struct ModelStartupError {
    message: String,
}

impl std::fmt::Display for ModelStartupError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ModelStartupError {}

fn model_startup_error(message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(ModelStartupError {
        message: message.into(),
    })
}

/// Whether an error represents a model startup failure that can be recorded
/// without aborting the remaining models in a multi-model run.
#[must_use]
pub fn is_model_startup_error(error: &anyhow::Error) -> bool {
    error.downcast_ref::<ModelStartupError>().is_some()
}

/// Run a model with the legacy default checkpoint location.
///
/// New callers that use `run --output` should use
/// [`run_model_with_context`] so checkpoints remain scoped to that output
/// directory and to the exact model/benchmark configuration.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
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
) -> Result<ModelRunOutput> {
    run_model_with_context(
        model,
        benchmarks,
        benchmark_config,
        docker_config,
        completed_benchmarks,
        no_resume,
        max_concurrency,
        live,
        on_benchmark_done,
        &CheckpointContext::new("benchmark_results"),
    )
}

/// Context-aware variant of [`run_model`].
///
/// This compatibility wrapper retains the original borrowed-snapshot callback.
/// New persistence callers should use [`run_model_with_context_owned`], which
/// transfers each newly completed result instead of cloning the whole snapshot.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn run_model_with_context(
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
    context: &CheckpointContext,
) -> Result<ModelRunOutput> {
    let mut snapshot = HashMap::new();
    let mut owned_callback = |delta: HashMap<String, BenchmarkResult>,
                              successful: &[String],
                              failed: &[String],
                              tasks_completed: u64|
     -> Result<HashMap<String, BenchmarkResult>> {
        snapshot.extend(
            delta
                .iter()
                .map(|(name, result)| (name.clone(), result.clone())),
        );
        on_benchmark_done(&snapshot, successful, failed, tasks_completed)?;
        Ok(delta)
    };
    run_model_with_context_owned(
        model,
        benchmarks,
        benchmark_config,
        docker_config,
        completed_benchmarks,
        no_resume,
        max_concurrency,
        live,
        &mut owned_callback,
        context,
    )
}

/// Context-aware model runner with ownership-transferring progress callbacks.
///
/// The callback receives only the benchmark results completed since the previous
/// callback. It returns the results the runner should retain for its final output;
/// a persistence caller can move them into its own result map and return an empty
/// map. This avoids cloning every result on every progress notification.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn run_model_with_context_owned(
    model: &Model,
    benchmarks: &[String],
    benchmark_config: &HashMap<String, yaml_serde::Value>,
    docker_config: &DockerConfig,
    completed_benchmarks: &[String],
    no_resume: bool,
    max_concurrency: usize,
    live: bool,
    on_benchmark_done: &mut dyn FnMut(
        HashMap<String, BenchmarkResult>,
        &[String],
        &[String],
        u64,
    ) -> Result<HashMap<String, BenchmarkResult>>,
    context: &CheckpointContext,
) -> Result<ModelRunOutput> {
    println!("\n  Starting model: {}", model.display_name);
    let process = start_model(&model.cmd).map_err(|error| {
        model_startup_error(format!(
            "failed to start model '{}': {error:#}",
            model.display_name
        ))
    })?;
    let mut process_guard = ModelProcessGuard::new(process, model.cmd_stop.clone());

    let client = Client::new_with_model_params(&model.proxy, model.set_params.as_ref()).map_err(
        |error| {
            model_startup_error(format!(
                "failed to create client for model '{}': {error:#}",
                model.display_name
            ))
        },
    )?;
    if let Some(ms) = model.rate_limit_ms {
        client.set_rate_limit(ms);
    }
    let healthy = wait_for_model_health(
        &client,
        process_guard
            .process
            .as_mut()
            .expect("new model process guard must own its child"),
    )
    .map_err(|error| {
        model_startup_error(format!(
            "failed to monitor startup of model '{}': {error:#}",
            model.display_name
        ))
    })?;
    if !healthy {
        return Err(model_startup_error(format!(
            "model '{}' process exited or proxy did not become healthy",
            model.display_name
        )));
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
        let mut delta = HashMap::new();
        if wait_for_health(&client) {
            println!("  Proxy healthy before {bench_name}.");
            // Try execute_one first; fall back to execute if not supported
            match run_benchmark(
                bench_name,
                model,
                &client,
                &bench_cfg,
                no_resume,
                max_concurrency,
                live,
                context,
            ) {
                Ok(result) => {
                    tasks_completed = result.task_count() as u64;
                    delta.insert(bench_name.clone(), result);
                    new_successful.push(bench_name.clone());
                }
                Err(e) => {
                    eprintln!("  ERROR: {bench_name} - {e}");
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
                    delta.insert(bench_name.clone(), error_result);
                    new_failed.push(bench_name.clone());
                    tasks_completed = 0;
                }
            }
        } else {
            let message = "proxy not healthy before benchmark execution";
            eprintln!("  ERROR: {bench_name} - {message}");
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
            delta.insert(bench_name.clone(), error_result);
            new_failed.push(bench_name.clone());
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
        // Transfer only this benchmark's result to the progress callback. The
        // callback returns any results it wants the runner to retain; main moves
        // its delta into the run-wide map and returns an empty map.
        match on_benchmark_done(delta, &new_successful, &new_failed, tasks_completed) {
            Ok(retained) => model_results.extend(retained),
            Err(e) => {
                return Err(anyhow::anyhow!(
                    "failed to persist results after benchmark '{bench_name}': {e}"
                ));
            }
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
        let pid = u64::from(process.id());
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

const DEFAULT_CHECKPOINT_OUTPUT_DIR: &str = "benchmark_results";
const CHECKPOINT_DIR: &str = "benchmark_results/checkpoints";

/// Output and dataset scope used to derive per-task checkpoint identities.
///
/// The output directory is part of the identity both because it separates
/// independent runs and because the same results file may be resumed from a
/// different location. Dataset revisions can be supplied explicitly with
/// [`CheckpointContext::with_dataset_revision`]; benchmark configuration and
/// environment-based revisions are also included automatically.
#[derive(Clone, Debug)]
pub struct CheckpointContext {
    output_dir: PathBuf,
    dataset_revisions: HashMap<String, String>,
}

impl CheckpointContext {
    pub fn new(output_dir: impl Into<PathBuf>) -> Self {
        Self {
            output_dir: output_dir.into(),
            dataset_revisions: HashMap::new(),
        }
    }

    /// Pin the dataset revision for one benchmark in the checkpoint identity.
    pub fn with_dataset_revision(
        mut self,
        bench_name: impl Into<String>,
        revision: impl Into<String>,
    ) -> Self {
        self.dataset_revisions
            .insert(bench_name.into(), revision.into());
        self
    }
}

impl Default for CheckpointContext {
    fn default() -> Self {
        Self::new(DEFAULT_CHECKPOINT_OUTPUT_DIR)
    }
}

fn absolute_output_dir(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    };
    // Normalize lexically rather than canonicalizing the filesystem. This is
    // stable before and after the output directory is created, and does not
    // make the identity depend on symlink resolution.
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            _ => normalized.push(component.as_os_str()),
        }
    }
    normalized
}

fn safe_checkpoint_component(value: &str) -> String {
    let safe: String = value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() {
        "unnamed".to_string()
    } else {
        safe
    }
}

fn yaml_identity_value(value: &yaml_serde::Value) -> serde_json::Value {
    serde_json::to_value(value).unwrap_or_else(|_| serde_json::Value::String(format!("{value:?}")))
}

fn model_identity_value(model: &Model) -> serde_json::Value {
    // Display name is deliberately excluded: it is a report label, not a
    // stable model identity. The API name, server command, proxy, and request
    // parameters distinguish models that happen to use the same API alias.
    serde_json::json!({
        "model_name": model.model_name.clone(),
        "cmd": model.cmd.clone(),
        "proxy": model.proxy.clone(),
        "cmd_stop": model.cmd_stop.clone(),
        "set_params": model.set_params.clone(),
        "rate_limit_ms": model.rate_limit_ms,
    })
}

fn canonical_identity_json(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(object) => {
            let mut entries: Vec<_> = object.into_iter().collect();
            entries.sort_by(|left, right| left.0.cmp(&right.0));
            let mut canonical = serde_json::Map::new();
            for (key, value) in entries {
                canonical.insert(key, canonical_identity_json(value));
            }
            serde_json::Value::Object(canonical)
        }
        serde_json::Value::Array(values) => {
            serde_json::Value::Array(values.into_iter().map(canonical_identity_json).collect())
        }
        other => other,
    }
}

fn identity_fingerprint(value: &serde_json::Value) -> String {
    let canonical = canonical_identity_json(value.clone());
    let encoded = serde_json::to_vec(&canonical).unwrap_or_default();
    crate::download::sha256_hex(&encoded)
}

/// Stable fingerprint for a model's execution identity.
#[must_use]
pub fn model_identity(model: &Model) -> String {
    identity_fingerprint(&model_identity_value(model))
}

fn revision_scalar(value: &yaml_serde::Value) -> Option<String> {
    if let Some(value) = value.as_str() {
        return Some(value.to_string());
    }
    if let Some(value) = value.as_i64() {
        return Some(value.to_string());
    }
    if let Some(value) = value.as_u64() {
        return Some(value.to_string());
    }
    if let Some(value) = value.as_f64() {
        return Some(value.to_string());
    }
    value.as_bool().map(|value| value.to_string())
}

fn configured_dataset_revision(config: &yaml_serde::Value) -> Option<String> {
    const KEYS: &[&str] = &[
        "dataset_revision",
        "dataset_rev",
        "dataset_version",
        "dataset_commit",
        "revision",
        "rev",
        "commit",
    ];
    for key in KEYS {
        if let Some(value) = config.get(*key)
            && let Some(revision) = revision_scalar(value)
        {
            return Some(revision);
        }
    }
    if let Some(dataset) = config.get("dataset") {
        if let Some(revision) = revision_scalar(dataset) {
            return Some(revision);
        }
        for key in KEYS {
            if let Some(value) = dataset.get(*key)
                && let Some(revision) = revision_scalar(value)
            {
                return Some(revision);
            }
        }
    }
    None
}

fn dataset_file_revision(config: &yaml_serde::Value) -> Option<String> {
    let mut revisions = Vec::new();
    for key in ["custom_prompts_path", "dataset_path", "dataset_file"] {
        if let Some(path) = config.get(key).and_then(|value| value.as_str())
            && let Ok(bytes) = std::fs::read(path)
        {
            revisions.push(format!("{key}:{}", crate::download::sha256_hex(&bytes)));
        }
    }
    if revisions.is_empty() {
        None
    } else {
        Some(revisions.join(","))
    }
}

/// Best-effort dataset provenance from the central manifest. Benchmark
/// modules remain responsible for loading their data; this only scopes the
/// runner's resume key and does not change dataset behavior.
fn manifest_dataset(bench_name: &str, config: &yaml_serde::Value) -> Option<serde_json::Value> {
    use crate::datasets as d;
    let (name, url, version) = match bench_name {
        "math500" => (d::MATH500.name, d::MATH500.url, d::MATH500.version),
        "ifeval" => (d::IF_EVAL.name, d::IF_EVAL.url, d::IF_EVAL.version),
        "supergpqa" => (d::SUPERGPQA.name, d::SUPERGPQA.url, d::SUPERGPQA.version),
        "faithdial" => (d::FAITHDIAL.name, d::FAITHDIAL.url, d::FAITHDIAL.version),
        "harmbench" => (d::HARMBENCH.name, d::HARMBENCH.url, d::HARMBENCH.version),
        "linux_kernel_security" => (
            d::LINUX_KERNEL_SECURITY.name,
            d::LINUX_KERNEL_SECURITY.url,
            d::LINUX_KERNEL_SECURITY.version,
        ),
        "halubench" => (d::HALUBENCH.name, d::HALUBENCH.url, d::HALUBENCH.version),
        "halueval" => (d::HALUEVAL.name, d::HALUEVAL.url, d::HALUEVAL.version),
        "snli" => (d::SNLI.name, d::SNLI.url, d::SNLI.version),
        "xsum" => (d::XSUM.name, d::XSUM.url, d::XSUM.version),
        "cnn_dailymail" => (
            d::CNN_DAILYMAIL.name,
            d::CNN_DAILYMAIL.url,
            d::CNN_DAILYMAIL.version,
        ),
        "mmlu_pro" => (d::MMLU_PRO.name, d::MMLU_PRO.url, d::MMLU_PRO.version),
        "mmlu_pro_plus" => (
            d::MMLU_PRO_PLUS.name,
            d::MMLU_PRO_PLUS.url,
            d::MMLU_PRO_PLUS.version,
        ),
        "popqa" => (d::POPQA.name, d::POPQA.url, d::POPQA.version),
        "race" => (d::RACE.name, d::RACE.url, d::RACE.version),
        "squad_v2" => (d::SQUAD_V2.name, d::SQUAD_V2.url, d::SQUAD_V2.version),
        "nq_open" => (d::NQ_OPEN.name, d::NQ_OPEN.url, d::NQ_OPEN.version),
        "triviaqa" => (d::TRIVIAQA.name, d::TRIVIAQA.url, d::TRIVIAQA.version),
        "cruxeval" => (d::CRUXEVAL.name, d::CRUXEVAL.url, d::CRUXEVAL.version),
        "truthful_qa" | "truthful_qa_mc2" => (
            d::TRUTHFUL_QA_MC.name,
            d::TRUTHFUL_QA_MC.url,
            d::TRUTHFUL_QA_MC.version,
        ),
        "true_false" | "truthful_qa_gen" => (
            d::TRUTHFUL_QA_GEN.name,
            d::TRUTHFUL_QA_GEN.url,
            d::TRUTHFUL_QA_GEN.version,
        ),
        "gpqa" => ("gpqa", d::GPQA_URL_TEMPLATE, "main"),
        "mmlu_prox" => ("mmlu_prox", d::MMLU_PROX_URL_TEMPLATE, "main"),
        "ea_mt" => ("ea_mt", d::EA_MT_URL_TEMPLATE, "main"),
        "bbh" => ("bbh", d::BBH_URL_TEMPLATE, "main"),
        "aime" => ("aime", d::AIME_URL_TEMPLATE, "main"),
        "medqa" => ("medqa", d::MEDQA_API_TEMPLATE, "main"),
        "kld" if config.get("prompt_source").and_then(|value| value.as_str()) == Some("mmlu") => {
            (d::MMLU_PRO.name, d::MMLU_PRO.url, d::MMLU_PRO.version)
        }
        _ => return None,
    };
    Some(serde_json::json!({
        "name": name,
        "url": url,
        "version": version,
    }))
}

fn dataset_scope(
    bench_name: &str,
    config: &yaml_serde::Value,
    context: &CheckpointContext,
) -> serde_json::Value {
    let mut scope = serde_json::Map::new();
    if let Some(revision) = context.dataset_revisions.get(bench_name) {
        scope.insert(
            "revision".to_string(),
            serde_json::Value::String(revision.clone()),
        );
    }
    if let Some(revision) = configured_dataset_revision(config) {
        scope.insert(
            "configured_revision".to_string(),
            serde_json::Value::String(revision),
        );
    }
    for key in ["DATASET_REVISION", "DATASET_REV", "DATASET_VERSION"] {
        if let Ok(revision) = std::env::var(key) {
            scope.insert(format!("env_{key}"), serde_json::Value::String(revision));
        }
    }
    let benchmark_env = format!(
        "{}_DATASET_REVISION",
        bench_name.to_ascii_uppercase().replace('-', "_")
    );
    if let Ok(revision) = std::env::var(benchmark_env) {
        scope.insert(
            "benchmark_dataset_revision".to_string(),
            serde_json::Value::String(revision),
        );
    }
    if bench_name == "terminal_bench" {
        // Use the same resolver as TerminalBench's pre_execute/cache path.
        // Calling it unconditionally is important: the default `main` ref is
        // part of identity even when TERMINAL_BENCH_COMMIT is unset, and an
        // explicit commit must select a different checkpoint namespace.
        let revision = crate::benchmarks::terminal_bench::terminal_bench_dataset_revision();
        scope.insert(
            "terminal_bench_dataset_revision".to_string(),
            serde_json::Value::String(revision),
        );
    }
    if bench_name == crate::benchmarks::deep_swe::DEEP_SWE_REGISTRY_NAME {
        // The checkout is always resolved to an exact commit, never to a
        // mutable branch. Include Pier, little-coder, and the adapter bytes so
        // a tool or adapter update cannot resume an incompatible checkpoint.
        scope.insert(
            "deep_swe_dataset_revision".to_string(),
            serde_json::Value::String(crate::benchmarks::deep_swe::resolved_dataset_revision(
                config,
            )),
        );
        scope.insert(
            "deep_swe_tools".to_string(),
            crate::benchmarks::deep_swe::tool_checkpoint_identity(config),
        );
    }
    if let Some(revision) = dataset_file_revision(config) {
        scope.insert(
            "file_sha256".to_string(),
            serde_json::Value::String(revision),
        );
    }
    if let Some(manifest) = manifest_dataset(bench_name, config) {
        scope.insert("manifest".to_string(), manifest);
    }
    serde_json::Value::Object(scope)
}

/// Fingerprint for one model/benchmark/output/dataset checkpoint scope.
#[must_use]
pub fn benchmark_identity(
    model: &Model,
    bench_name: &str,
    bench_cfg: &yaml_serde::Value,
    context: &CheckpointContext,
) -> String {
    let mut benchmark_config = yaml_identity_value(bench_cfg);
    if bench_name == "minebench"
        && let Some(object) = benchmark_config.as_object_mut()
    {
        let has_explicit_run_id = ["run_id", "run_name"].iter().any(|key| {
            config::extract_string(bench_cfg, key).is_some_and(|value| !value.trim().is_empty())
        });
        let generated_run_id = config::extract_bool(bench_cfg, "_checkpoint_run_id_generated")
            .unwrap_or(false)
            || !has_explicit_run_id;
        for key in [
            "output_dir",
            "artifact_dir",
            "run_output_dir",
            "_checkpoint_run_id_generated",
        ] {
            object.remove(key);
        }
        if generated_run_id {
            // Only the internally generated ID is artifact-only.  An explicit
            // operator run ID remains a deliberate checkpoint/resume scope.
            object.remove("run_id");
            object.remove("run_name");
        }
    }
    let identity = serde_json::json!({
        "schema": 1,
        "model": model_identity_value(model),
        "benchmark": bench_name,
        "benchmark_config": benchmark_config,
        "output_dir": absolute_output_dir(&context.output_dir).to_string_lossy(),
        "dataset": dataset_scope(bench_name, bench_cfg, context),
    });
    identity_fingerprint(&identity)
}

/// Per-task checkpoint file path, scoped by stable model and run identity.
fn checkpoint_path(
    model: &Model,
    bench_name: &str,
    bench_cfg: &yaml_serde::Value,
    context: &CheckpointContext,
) -> PathBuf {
    let model_component = if model.model_name.is_empty() {
        &model.display_name
    } else {
        &model.model_name
    };
    let identity = benchmark_identity(model, bench_name, bench_cfg, context);
    context.output_dir.join("checkpoints").join(format!(
        "{}__{}__{}.jsonl",
        safe_checkpoint_component(model_component),
        safe_checkpoint_component(bench_name),
        identity
    ))
}

/// Normalize numeric task positions so `task-01` and `task-1` cannot represent
/// two different logical tasks during checkpoint resume.
fn canonical_positional_task_id(id: &str) -> Option<String> {
    if !id.is_empty() && id.bytes().all(|byte| byte.is_ascii_digit()) {
        return id.parse::<usize>().ok().map(|index| index.to_string());
    }
    let (prefix, suffix) = if let Some(suffix) = id.strip_prefix("task-") {
        ("task", suffix)
    } else if let Some(suffix) = id.strip_prefix("test-") {
        ("test", suffix)
    } else {
        return None;
    };
    let parts = suffix
        .split('-')
        .map(|part| part.parse::<usize>().ok().map(|index| index.to_string()))
        .collect::<Option<Vec<_>>>()?;
    if parts.is_empty() {
        return None;
    }
    Some(format!("{prefix}-{}", parts.join("-")))
}

/// Load previously completed tasks from a JSONL checkpoint.
///
/// A malformed line invalidates the whole checkpoint rather than silently
/// dropping only that task. Missing files are an empty checkpoint; all other
/// read and parse failures are returned to the caller.
fn load_checkpoint(path: &Path) -> Result<Vec<TaskResult>> {
    let content = match std::fs::read_to_string(path) {
        Ok(content) => content,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(anyhow::anyhow!(
                "failed to read checkpoint '{}': {}",
                path.display(),
                error
            ));
        }
    };

    let mut results = Vec::new();
    let mut seen_ids = HashSet::new();
    for (line_index, line) in content.lines().enumerate() {
        let line_number = line_index + 1;
        let mut task = serde_json::from_str::<TaskResult>(line).map_err(|error| {
            anyhow::anyhow!(
                "invalid checkpoint JSON at '{}:{}' (line {}): {}",
                path.display(),
                line_number,
                line_number,
                error
            )
        })?;
        if let Some(canonical_id) = canonical_positional_task_id(&task.task_id) {
            task.task_id = canonical_id;
        }
        if !seen_ids.insert(task.task_id.clone()) {
            return Err(anyhow::anyhow!(
                "duplicate task id '{}' in checkpoint '{}' at line {}",
                task.task_id,
                path.display(),
                line_number
            ));
        }
        results.push(task);
    }
    Ok(results)
}

/// Global lock serializing checkpoint appends so concurrent worker threads
/// cannot interleave their writes and corrupt the JSONL file.
static CHECKPOINT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Append a single task result to the checkpoint file (creates parent dirs if needed).
/// Thread-safe: holds a global lock and writes the JSON line + newline in a
/// single `write_all` so concurrent workers cannot interleave.
fn append_checkpoint(path: &Path, task: &TaskResult) -> Result<()> {
    use std::io::Write;
    let _guard = CHECKPOINT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut line = serde_json::to_string(task)?;
    line.push('\n');
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    f.write_all(line.as_bytes())?;
    f.flush()?;
    Ok(())
}

/// Remove checkpoint files from the legacy default output directory.
pub fn clear_all_checkpoints() {
    let _ = std::fs::remove_dir_all(CHECKPOINT_DIR);
}

/// Remove checkpoint files belonging to one output directory.
pub fn clear_checkpoints_in(output_dir: &Path) {
    let _ = std::fs::remove_dir_all(output_dir.join("checkpoints"));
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

/// Compute the worker count without consulting `Benchmark::progress()`.
/// Progress is observational and may be partial after a checkpoint resume;
/// it must not disable or shrink a benchmark's declared parallelism.
fn parallel_worker_count(max_concurrency: usize, benchmark: &dyn benchmarks::Benchmark) -> usize {
    max_concurrency.max(1).min(benchmark.max_parallel().max(1))
}

/// Resolve the optional per-benchmark execution budget from the internal
/// sampling configuration. Full runs do not need a task count and retain their
/// original execution path.
fn sampling_task_limit(
    bench_name: &str,
    benchmark: Option<&dyn benchmarks::Benchmark>,
    bench_cfg: &yaml_serde::Value,
) -> Result<Option<usize>> {
    let percent_value = match bench_cfg {
        yaml_serde::Value::Mapping(map) => map.get(yaml_serde::Value::String(
            config::SAMPLE_PERCENT_KEY.to_string(),
        )),
        _ => None,
    };
    let Some(percent_value) = percent_value else {
        return Ok(None);
    };
    let percent = percent_value
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "benchmark '{bench_name}' has a non-numeric {} value",
                config::SAMPLE_PERCENT_KEY
            )
        })?;
    config::validate_sample_percent(percent)?;
    if percent == 100 {
        return Ok(None);
    }
    let benchmark = benchmark
        .ok_or_else(|| anyhow::anyhow!("cannot sample unknown benchmark '{bench_name}'"))?;
    let total = benchmark.task_count().ok_or_else(|| {
        anyhow::anyhow!(
            "benchmark '{bench_name}' does not expose its armed task count; \
             sampling requires Benchmark::task_count()"
        )
    })?;
    let limit = config::sample_limit(total, percent)?;
    println!(
        "    {bench_name}: sampling {limit}/{} tasks ({percent}%)",
        total
    );
    Ok(Some(limit))
}

/// Extract a stable numeric task position when a benchmark exposes one.
/// Most parallel benchmarks use `task-N` (and a few use `test-N` or compound
/// `task-N-M` IDs). Metadata indices are accepted as well for benchmarks that
/// already carry an explicit position. Dataset-defined string IDs are handled
/// by the deterministic fallback in `restore_task_order`.
fn stable_task_index(task: &TaskResult) -> Option<Vec<usize>> {
    if let Some(metadata) = task.metadata.as_ref().and_then(|value| value.as_object()) {
        for key in [
            "task_index",
            "task_idx",
            "stable_task_index",
            "__runner_task_index",
            "index",
        ] {
            if let Some(index) = metadata.get(key).and_then(|value| {
                value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .or_else(|| value.as_str().and_then(|value| value.parse().ok()))
            }) {
                return Some(vec![index]);
            }
        }
    }

    let id = &task.task_id;
    let suffix = id
        .strip_prefix("task-")
        .or_else(|| id.strip_prefix("test-"));
    let numeric_id = if let Some(suffix) = suffix {
        suffix
    } else if !id.is_empty() && id.bytes().all(|byte| byte.is_ascii_digit()) {
        id.as_str()
    } else {
        return None;
    };
    let indices: Option<Vec<usize>> = numeric_id
        .split('-')
        .map(|part| part.parse::<usize>().ok())
        .collect();
    indices.filter(|indices| !indices.is_empty())
}

fn compare_task_results(left: &TaskResult, right: &TaskResult) -> std::cmp::Ordering {
    match (stable_task_index(left), stable_task_index(right)) {
        (Some(left_index), Some(right_index)) => left_index.cmp(&right_index),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    }
    .then_with(|| left.task_id.cmp(&right.task_id))
}

/// Restore dataset order after workers finish out of order.
///
/// Numeric task indices are sorted numerically (not lexicographically), with
/// the task ID as a deterministic tie-breaker. For benchmarks whose IDs are
/// dataset-defined strings rather than positions, sorting by that stable ID
/// provides the same completion-order independence without changing the
/// benchmark modules or the public `TaskResult` schema.
fn restore_task_order(results: &mut [TaskResult]) {
    results.sort_by(compare_task_results);
}

/// Keep only checkpointed task IDs that still exist in the current dataset.
/// The normal path is one contract-compliant `load_completed_ids` call. If
/// some IDs are stale, probe them individually and then restore the valid set
/// for the benchmark's execution cursor.
fn filter_checkpoint_task_results(
    benchmark: &dyn benchmarks::Benchmark,
    saved: &mut Vec<TaskResult>,
) -> usize {
    let ids: HashSet<String> = saved.iter().map(|task| task.task_id.clone()).collect();
    let matched = benchmark.load_completed_ids(&ids);
    if matched == 0 {
        benchmark.load_completed_ids(&HashSet::new());
        return 0;
    }
    if matched == saved.len() {
        return matched;
    }

    let mut valid_ids = HashSet::new();
    for task in saved.iter() {
        let one_id = HashSet::from([task.task_id.clone()]);
        if benchmark.load_completed_ids(&one_id) > 0 {
            valid_ids.insert(task.task_id.clone());
        }
    }
    benchmark.load_completed_ids(&valid_ids);
    saved.retain(|task| valid_ids.contains(&task.task_id));
    valid_ids.len()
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
#[allow(clippy::too_many_arguments)]
fn run_benchmark(
    bench_name: &str,
    model: &Model,
    client: &Client,
    bench_cfg: &yaml_serde::Value,
    no_resume: bool,
    max_concurrency: usize,
    live: bool,
    context: &CheckpointContext,
) -> Result<BenchmarkResult> {
    let bench_ref: Option<&dyn benchmarks::Benchmark> = benchmarks::get_benchmark(bench_name).ok();
    let task_limit = sampling_task_limit(bench_name, bench_ref, bench_cfg)?;
    if let Some(limit) = task_limit
        && let Some(benchmark) = bench_ref
    {
        // Truncate before checkpoint filtering so saved IDs outside the
        // sampled prefix are discarded rather than counted as completed work.
        benchmark.sample_tasks(limit)?;
    }

    let mut task_results: Vec<TaskResult> = Vec::new();
    let mut passed_count: usize = 0;
    let mut checkpoint_restored = false;

    // --- Per-task checkpoint (resume from an interrupted run) ---
    let cp_path = checkpoint_path(model, bench_name, bench_cfg, context);
    let cp_enabled =
        !no_resume && bench_ref.is_some_and(super::benchmarks::Benchmark::supports_task_resume);
    if cp_enabled && cp_path.exists() {
        let mut saved = match load_checkpoint(&cp_path) {
            Ok(saved) => saved,
            Err(error) => {
                eprintln!(
                    "    {bench_name}: invalidating malformed checkpoint '{}': {}",
                    cp_path.display(),
                    error
                );
                if let Err(remove_error) = std::fs::remove_file(&cp_path) {
                    eprintln!(
                        "    {bench_name}: could not remove invalid checkpoint '{}': {}",
                        cp_path.display(),
                        remove_error
                    );
                }
                return Err(error);
            }
        };
        if !saved.is_empty() {
            let checkpoint_len = saved.len();
            let matched = bench_ref.map_or(0, |benchmark| {
                filter_checkpoint_task_results(benchmark, &mut saved)
            });
            if matched > 0 {
                println!(
                    "    {bench_name}: resuming — {matched} of {checkpoint_len} checkpointed tasks recognized"
                );
                task_results = saved;
                if let Some(limit) = task_limit
                    && task_results.len() > limit
                {
                    // A checkpoint from a larger sample must not inflate the
                    // quick result. Restore dataset order before truncating,
                    // then make the benchmark skip only the retained IDs.
                    restore_task_order(&mut task_results);
                    task_results.truncate(limit);
                    let retained_ids = task_results
                        .iter()
                        .map(|task| task.task_id.clone())
                        .collect::<HashSet<_>>();
                    if let Some(benchmark) = bench_ref {
                        benchmark.load_completed_ids(&retained_ids);
                    }
                }
                passed_count = task_results.iter().filter(|t| t.passed).count();
                checkpoint_restored = true;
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

    // Worker count is a property of the benchmark and the global concurrency
    // limit, not of the benchmark's current (possibly resumed) progress.
    // In particular, benchmarks such as KLD do not implement progress() but
    // still opt into parallelism through max_parallel().
    let parallel_n = bench_ref.map_or(1, |benchmark| {
        parallel_worker_count(max_concurrency, benchmark)
    });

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
            task_limit,
        )?;
    } else {
        // --- Sequential path ---
        let session = client.fresh_session();
        if let Some(p) = &pacing {
            session.set_shared_pacing(Some(p.clone()));
        }
        let mut tracker = TokenTracker::new(session);

        loop {
            if task_limit.is_some_and(|limit| task_results.len() >= limit) {
                break;
            }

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
                    let (curr_tc_total, curr_tc_valid, curr_tc_invalid) =
                        tracker.tool_call_snapshot();
                    task_result.tool_calls_total = curr_tc_total.saturating_sub(prev_tc_total);
                    task_result.tool_calls_valid = curr_tc_valid.saturating_sub(prev_tc_valid);
                    task_result.tool_calls_invalid =
                        curr_tc_invalid.saturating_sub(prev_tc_invalid);

                    if task_result.passed {
                        passed_count += 1;
                    }
                    if live {
                        print_task_live(&task_result);
                    }
                    if cp_enabled && let Err(e) = append_checkpoint(&cp_path, &task_result) {
                        checkpoint_write_failed(&cp_path, &e);
                    }
                    task_results.push(task_result);

                    // Throttled progress line with pass count.
                    if let Some(b) = bench_ref
                        && let Some((done, total)) = b.progress()
                        && should_report_progress(done, total)
                    {
                        let pct = (done * 100) / total;
                        println!(
                            "    {bench_name}: {done}/{total} ({pct}%) passed {passed_count}/{done}"
                        );
                    }
                }
                Ok(None) => break,
                Err(e) => return Err(e),
            }
        }
    }

    // Worker completion order is not dataset order. Restore it before any
    // batch evaluator (some evaluators rely on stable task positions) and
    // before the final aggregation below.
    if parallel_n > 1 || checkpoint_restored {
        restore_task_order(&mut task_results);
    }

    // Check if benchmark supports batch evaluation
    if let Ok(bench) = benchmarks::get_benchmark(bench_name) {
        match bench.batch_evaluate(&task_results, bench_cfg) {
            Ok(Some(new_results)) => task_results = new_results,
            Ok(None) => { /* batch evaluator chose not to modify results */ }
            Err(e) => {
                return Err(anyhow::anyhow!(
                    "batch evaluation failed for {bench_name}: {e}"
                ));
            }
        }
    }

    // Batch evaluators may return a newly allocated vector; enforce the same
    // stable order before BenchmarkResult::from_task_results aggregates it.
    if parallel_n > 1 || checkpoint_restored {
        restore_task_order(&mut task_results);
    }
    if let Some(limit) = task_limit
        && task_results.len() > limit
    {
        task_results.truncate(limit);
    }

    // H3 guard: 0 task results means nothing ran (e.g. a missing re-arm
    // left the cursor exhausted, or the dataset is empty). Failing here
    // makes `run_model` record the benchmark in the *failed* list with a
    // diagnostic instead of storing an empty result that reports a silent
    // 0%. The checkpoint (if any) is deliberately kept on this error path
    // since nothing has been verified this run.
    guard_zero_task_result(bench_name, task_results.len())?;

    // Benchmark completed successfully — remove the checkpoint.
    if cp_enabled {
        let _ = std::fs::remove_file(&cp_path);
    }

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
    let (exp_cell, pred_cell): (String, String) = if !expected.is_empty() || !predicted.is_empty() {
        // For expected: "letter (option text)". Short options fit in full;
        // long ones show their last 10 chars (ellipsised) so the cell stays
        // bounded while still hinting at the actual answer.
        let exp = if expected_text.is_empty() {
            if expected.is_empty() {
                "-".into()
            } else {
                expected
            }
        } else {
            let text = expected_text
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            let shown = if text.chars().count() <= 10 {
                text
            } else {
                // Last 10 chars (answer tails land at the end), trimmed of edge space.
                let tail: String = text
                    .chars()
                    .rev()
                    .take(10)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                format!("…{}", tail.trim())
            };
            if expected.is_empty() {
                shown
            } else {
                format!("{expected} ({shown})")
            }
        };
        (
            exp,
            if predicted.is_empty() {
                "(none)".into()
            } else {
                predicted
            },
        )
    } else if let (Some(followed), Some(total)) = (
        meta.and_then(|m| m.get("instruction_followed"))
            .and_then(serde_json::Value::as_u64),
        meta.and_then(|m| m.get("instruction_total"))
            .and_then(serde_json::Value::as_u64),
    ) {
        (format!("{followed}/{total} instr"), "-".into())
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
#[allow(clippy::too_many_arguments)]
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
    task_limit: Option<usize>,
) -> Result<()> {
    let new_results: Arc<Mutex<Vec<TaskResult>>> = Arc::new(Mutex::new(Vec::new()));
    // Reserve result slots before each worker calls execute_one. This keeps
    // parallel workers from overshooting the sampled task budget.
    let task_claims = Arc::new(AtomicUsize::new(task_results.len()));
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
            let task_claims = Arc::clone(&task_claims);

            s.spawn(move || {
                // Each worker gets its own client (blocking reqwest is !Send).
                let Ok(worker_client) =
                    Client::new_with_model_params(&model.proxy, model.set_params.as_ref())
                else {
                    *failed.lock().expect(crate::shared::MUTEX_PANIC_MSG) = Some(format!(
                        "failed to create worker client for proxy {}",
                        model.proxy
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
                    if failed
                        .lock()
                        .expect(crate::shared::MUTEX_PANIC_MSG)
                        .is_some()
                    {
                        break;
                    }
                    if let Some(limit) = task_limit {
                        let claim = task_claims.fetch_add(1, Ordering::Relaxed);
                        if claim >= limit {
                            break;
                        }
                    }

                    let (prev_output, prev_thinking) = tracker.snapshot();
                    let (prev_tc_t, prev_tc_v, prev_tc_i) = tracker.tool_call_snapshot();

                    match benchmarks::execute_benchmark_one(
                        bench_name,
                        model,
                        bench_cfg,
                        &mut tracker,
                    ) {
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
                            if live {
                                print_task_live(&task_result);
                            }
                            if cp_enabled && let Err(e) = append_checkpoint(&cp_path, &task_result)
                            {
                                checkpoint_write_failed(&cp_path, &e);
                            }

                            new_results
                                .lock()
                                .expect(crate::shared::MUTEX_PANIC_MSG)
                                .push(task_result);

                            // Progress line (may interleave across workers).
                            if let Some((done, total)) = benchmarks::get_benchmark(bench_name)
                                .ok()
                                .and_then(super::benchmarks::Benchmark::progress)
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
                            *failed.lock().expect(crate::shared::MUTEX_PANIC_MSG) =
                                Some(e.to_string());
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = failed.lock().expect(crate::shared::MUTEX_PANIC_MSG).take() {
        return Err(anyhow::anyhow!(
            "parallel execution of {bench_name} failed: {err}"
        ));
    }
    let mut completed =
        std::mem::take(&mut *new_results.lock().expect(crate::shared::MUTEX_PANIC_MSG));
    task_results.append(&mut completed);
    restore_task_order(task_results);
    *passed_count = task_results.iter().filter(|task| task.passed).count();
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
    let step = (total / 20).clamp(1, 50);
    done == 1 || done.is_multiple_of(step) || done == total
}

fn process_status(process: &mut Option<&mut Child>) -> Result<Option<std::process::ExitStatus>> {
    if let Some(child) = process.as_mut() {
        return Ok((**child).try_wait()?);
    }
    Ok(None)
}

fn wait_for_health_inner(client: &Client, mut process: Option<&mut Child>) -> Result<bool> {
    // A successful short-lived launcher is still supported when the proxy is
    // managed separately. A failed launcher is a startup failure even if an
    // external proxy happens to answer health checks.
    let mut process_failed = process_status(&mut process)?.is_some_and(|status| !status.success());
    if process_failed {
        return Ok(false);
    }
    // Fast path: a health check succeeded recently, skip redundant roundtrips.
    // Benchmarks within a model share the same Client, so this avoids 80+
    // repeated HTTP health checks across a run.
    if client.recently_healthy(Duration::from_secs(30)) {
        return Ok(true);
    }
    const STABLE_HEALTH_CHECKS: usize = 2;
    let timeout = Duration::from_mins(2);
    let poll = Duration::from_secs(2);
    let deadline = Instant::now() + timeout;
    let mut consecutive_successes = 0;

    while Instant::now() < deadline {
        process_failed |= process_status(&mut process)?.is_some_and(|status| !status.success());
        if process_failed {
            return Ok(false);
        }
        let health = client.check_health();
        process_failed |= process_status(&mut process)?.is_some_and(|status| !status.success());
        match health {
            Ok(()) => {
                if process_failed {
                    return Ok(false);
                }
                consecutive_successes += 1;
                if consecutive_successes >= STABLE_HEALTH_CHECKS {
                    client.mark_healthy();
                    return Ok(true);
                }
                std::thread::sleep(poll);
            }
            Err(_) if process_failed => return Ok(false),
            Err(_) => {
                consecutive_successes = 0;
                std::thread::sleep(poll);
            }
        }
    }
    Ok(false)
}

pub fn wait_for_health(client: &Client) -> bool {
    wait_for_health_inner(client, None).unwrap_or(false)
}

fn wait_for_model_health(client: &Client, process: &mut Child) -> Result<bool> {
    wait_for_health_inner(client, Some(process))
}
const STOP_COMMAND_TIMEOUT: Duration = Duration::from_secs(5);
const STOP_GRACE_PERIOD: Duration = Duration::from_secs(1);
const STOP_REAP_TIMEOUT: Duration = Duration::from_secs(2);
const CHILD_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Poll a child without ever making an unbounded `wait()` call.
///
/// `None` means either that the deadline elapsed or that `try_wait` failed.
/// Callers use the same fallback for both cases: terminate the child and make
/// one bounded reap attempt.
fn wait_for_child(child: &mut Child, timeout: Duration) -> Option<std::process::ExitStatus> {
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status),
            Ok(None) => {}
            Err(error) => {
                eprintln!(
                    "WARNING: failed to poll child process {}: {}",
                    child.id(),
                    error
                );
                return None;
            }
        }

        let elapsed = started.elapsed();
        if elapsed >= timeout {
            return None;
        }
        let sleep_for = timeout
            .checked_sub(elapsed)
            .unwrap()
            .min(CHILD_POLL_INTERVAL);
        if sleep_for.is_zero() {
            std::thread::yield_now();
        } else {
            std::thread::sleep(sleep_for);
        }
    }
}

#[cfg(unix)]
fn signal_child(child: &Child, signal: i32) {
    let pid = child.id() as i32;
    // `start_model` creates a session, so the child pid is also its process
    // group id. Signal both in case setsid failed in the child.
    unsafe {
        libc::kill(pid, signal);
        libc::killpg(pid, signal);
    }
}

#[cfg(not(unix))]
fn signal_child(child: &Child, signal: i32) {
    unsafe {
        libc::kill(child.id() as i32, signal);
    }
}

fn kill_and_reap(child: &mut Child, timeout: Duration) {
    signal_child(child, libc::SIGKILL);
    let _ = child.kill();
    let _ = wait_for_child(child, timeout);
}

fn terminate_model_process(process: &mut Child, reap_timeout: Duration) {
    // Keep the project's canonical SIGTERM/SIGKILL process-group sequence,
    // but do not follow it with an unbounded Child::wait().
    crate::shared::graceful_kill_process(process.id());
    let _ = wait_for_child(process, reap_timeout);
}

fn run_stop_command(cmd: &str, timeout: Duration, reap_timeout: Duration) -> bool {
    let mut command = Command::new("/bin/bash");
    command
        .arg("-c")
        .arg(cmd)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }

    let Ok(mut child) = command.spawn() else {
        return false;
    };
    let succeeded = wait_for_child(&mut child, timeout).is_some_and(|status| status.success());
    if !succeeded {
        kill_and_reap(&mut child, reap_timeout);
    }
    succeeded
}

fn stop_model_with_timeouts(
    cmd_stop: &Option<String>,
    mut process: Child,
    command_timeout: Duration,
    grace: Duration,
    reap_timeout: Duration,
) {
    // A process that already exited needs no stop command or kill.
    if wait_for_child(&mut process, Duration::ZERO).is_some() {
        return;
    }

    let stop_succeeded = cmd_stop
        .as_deref()
        .is_some_and(|cmd| run_stop_command(cmd, command_timeout, reap_timeout));

    // A successful stop command is only a request. In particular, `true` (or
    // any other no-op) must not make us skip the fallback kill and then block
    // forever in wait() while the model is still running.
    if stop_succeeded && wait_for_child(&mut process, grace).is_some() {
        return;
    }
    if wait_for_child(&mut process, Duration::ZERO).is_some() {
        return;
    }
    terminate_model_process(&mut process, reap_timeout);
}

/// Stop a model using its optional `cmd_stop`, with bounded command and reap
/// waits. If the command succeeds but does not actually stop the process, the
/// process is terminated and reaped rather than waited on indefinitely.
pub fn stop_model(cmd_stop: &Option<String>, process: Child) {
    stop_model_with_timeouts(
        cmd_stop,
        process,
        STOP_COMMAND_TIMEOUT,
        STOP_GRACE_PERIOD,
        STOP_REAP_TIMEOUT,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::sync::Mutex;

    /// Serialize tests that touch the global `CURRENT_MODEL_PID` to avoid
    /// flakiness when tests run in parallel.
    static TEST_PID_LOCK: Mutex<()> = Mutex::new(());
    static BENCHMARK_STATE_LOCK: Mutex<()> = Mutex::new(());

    fn lifecycle_model(proxy: &str) -> Model {
        Model {
            model_name: "mock".to_string(),
            display_name: "Mock".to_string(),
            cmd: "true".to_string(),
            proxy: proxy.to_string(),
            cmd_stop: None,
            set_params: None,
            rate_limit_ms: None,
        }
    }

    fn lifecycle_yaml(value: serde_json::Value) -> yaml_serde::Value {
        let yaml = yaml_serde::to_value(value).expect("test JSON to YAML");
        yaml_serde::from_value(yaml).expect("test YAML config")
    }

    fn lifecycle_chat_response(content: &str) -> String {
        serde_json::json!({
            "choices": [{"message": {"role": "assistant", "content": content}}]
        })
        .to_string()
    }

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
        let _guard = TEST_PID_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let child = Command::new("sh").arg("-c").arg("exit 0").spawn().unwrap();
        let pid = u64::from(child.id());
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

    #[cfg(unix)]
    #[test]
    fn successful_noop_stop_command_still_terminates_model() {
        let child = start_model("sleep 30").unwrap();
        let started = Instant::now();
        stop_model(&Some("true".to_string()), child);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "a no-op cmd_stop must not leave stop_model waiting forever"
        );
    }

    #[cfg(unix)]
    #[test]
    fn stop_command_and_model_waits_are_bounded() {
        let child = start_model("sleep 30").unwrap();
        let started = Instant::now();
        stop_model_with_timeouts(
            &Some("sleep 30".to_string()),
            child,
            Duration::from_millis(50),
            Duration::from_millis(50),
            Duration::from_millis(200),
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "stop command and model shutdown must both have deadlines"
        );
    }

    // ---- ETA running-sum math tests ----

    /// Verify the running-sum ETA math (used inside `run_model`) produces results
    /// identical to the equivalent Vec-based recomputation.
    ///
    /// The loop in `run_model` does:
    ///   `total_timings` += `bench_duration`;
    ///   `completed_count` += 1;
    ///   mean = `total_timings` / `completed_count`;
    ///   eta = mean * (`total_benchmarks` - `completed_count`);
    ///
    /// The Vec-based equivalent does:
    ///   mean = `timings.iter().sum::`<Duration>() / `timings.len()`;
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
                "step {idx}: running-sum ETA ({eta_running:?}) != vec-based ETA ({eta_vec:?})"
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
                "step {idx}: running ETA {eta_running:?} != vec ETA {eta_vec:?}"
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

    // ---- Parallel ordering and resume identity tests ----

    struct ParallelProgressBenchmark {
        valid_ids: Vec<String>,
        completed_ids: std::sync::Mutex<HashSet<String>>,
    }

    impl ParallelProgressBenchmark {
        fn new(valid_ids: &[&str]) -> Self {
            Self {
                valid_ids: valid_ids
                    .iter()
                    .map(std::string::ToString::to_string)
                    .collect(),
                completed_ids: std::sync::Mutex::new(HashSet::new()),
            }
        }
    }

    impl benchmarks::Benchmark for ParallelProgressBenchmark {
        fn name(&self) -> &'static str {
            "parallel_progress_test"
        }

        fn display_name(&self) -> &'static str {
            "Parallel progress test"
        }

        fn category(&self) -> crate::shared::BenchmarkCategory {
            crate::shared::BenchmarkCategory::Other("test".into())
        }

        fn execute_one(
            &self,
            _model: &Model,
            _config: &yaml_serde::Value,
            _tracker: &mut TokenTracker,
        ) -> Result<Option<TaskResult>> {
            Ok(None)
        }

        fn progress(&self) -> Option<(usize, usize)> {
            // A resumed benchmark can report only part of its dataset here.
            Some((7, 10))
        }

        fn max_parallel(&self) -> usize {
            8
        }

        fn load_completed_ids(&self, ids: &HashSet<String>) -> usize {
            let matched = ids.iter().filter(|id| self.valid_ids.contains(id)).count();
            *self
                .completed_ids
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = ids.clone();
            matched
        }
    }

    #[test]
    fn parallel_count_ignores_partial_progress() {
        let benchmark = ParallelProgressBenchmark::new(&[]);
        assert_eq!(parallel_worker_count(4, &benchmark), 4);
        assert_eq!(parallel_worker_count(16, &benchmark), 8);
        assert_eq!(parallel_worker_count(0, &benchmark), 1);

        // KLD opts into parallelism without exposing progress().
        let kld = benchmarks::get_benchmark(benchmarks::BENCHMARK_KLD).unwrap();
        assert!(kld.max_parallel() > 1);
        assert!(parallel_worker_count(8, kld) > 1);
    }

    #[test]
    fn checkpoint_filter_drops_stale_task_ids() {
        let benchmark = ParallelProgressBenchmark::new(&["task-0", "task-1"]);
        let mut saved = vec![
            TaskResult::new("task-0", true, 1.0, vec![]),
            TaskResult::new("task-9", false, 0.0, vec![]),
            TaskResult::new("task-1", true, 1.0, vec![]),
        ];
        assert_eq!(filter_checkpoint_task_results(&benchmark, &mut saved), 2);
        let ids: Vec<&str> = saved.iter().map(|task| task.task_id.as_str()).collect();
        assert_eq!(ids, vec!["task-0", "task-1"]);
        let completed = benchmark
            .completed_ids
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(
            *completed,
            HashSet::from(["task-0".to_string(), "task-1".to_string()])
        );
    }

    #[test]
    fn worker_results_are_restored_by_stable_task_index() {
        let mut results = vec![
            TaskResult::new("task-10", true, 1.0, vec![]),
            TaskResult::new("task-2", false, 0.0, vec![]),
            TaskResult::new("task-0", true, 1.0, vec![]),
            TaskResult::new("task-3-1", false, 0.0, vec![]),
            TaskResult::new("task-1", true, 1.0, vec![]),
            TaskResult::new("task-3-0", true, 1.0, vec![]),
        ];
        restore_task_order(&mut results);
        let ids: Vec<&str> = results.iter().map(|task| task.task_id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "task-0", "task-1", "task-2", "task-3-0", "task-3-1", "task-10"
            ]
        );

        // Dataset-defined IDs still have a deterministic completion-order-
        // independent fallback.
        let mut named = vec![
            TaskResult::new("question-b", true, 1.0, vec![]),
            TaskResult::new("question-a", false, 0.0, vec![]),
        ];
        restore_task_order(&mut named);
        assert_eq!(named[0].task_id, "question-a");
        assert_eq!(named[1].task_id, "question-b");
    }

    fn identity_test_model(command: &str) -> Model {
        Model {
            model_name: "api-model".into(),
            display_name: "Display name".into(),
            cmd: command.into(),
            proxy: "http://127.0.0.1:8000/v1".into(),
            cmd_stop: None,
            set_params: None,
            rate_limit_ms: None,
        }
    }

    fn identity_test_config(value: serde_json::Value) -> yaml_serde::Value {
        yaml_serde::from_value(yaml_serde::to_value(value).unwrap()).unwrap()
    }

    #[test]
    fn model_identity_is_independent_of_parameter_map_order() {
        let mut first = identity_test_model("server-a");
        first.set_params = Some(HashMap::from([
            ("temperature".to_string(), serde_json::json!(0.2)),
            ("top_p".to_string(), serde_json::json!(0.9)),
        ]));
        let mut second = identity_test_model("server-a");
        let mut params = HashMap::new();
        params.insert("top_p".to_string(), serde_json::json!(0.9));
        params.insert("temperature".to_string(), serde_json::json!(0.2));
        second.set_params = Some(params);
        assert_eq!(model_identity(&first), model_identity(&second));
    }

    #[test]
    fn checkpoint_identity_scopes_output_config_revision_and_command() {
        let model = identity_test_model("server --model-a");
        let config = identity_test_config(serde_json::json!({"num_prompts": 2}));
        let context = CheckpointContext::new("/tmp/lbr-identity-output-a")
            .with_dataset_revision("kld", "dataset-rev-a");
        let original = checkpoint_path(&model, "kld", &config, &context);
        assert_eq!(
            original,
            checkpoint_path(&model, "kld", &config, &context),
            "the same identity must produce the same checkpoint key"
        );

        let changed_command = checkpoint_path(
            &identity_test_model("server --model-b"),
            "kld",
            &config,
            &context,
        );
        assert_ne!(original, changed_command);

        let changed_config = identity_test_config(serde_json::json!({"num_prompts": 3}));
        assert_ne!(
            original,
            checkpoint_path(&model, "kld", &changed_config, &context)
        );

        let changed_revision = CheckpointContext::new("/tmp/lbr-identity-output-a")
            .with_dataset_revision("kld", "dataset-rev-b");
        assert_ne!(
            original,
            checkpoint_path(&model, "kld", &config, &changed_revision)
        );

        let changed_output = CheckpointContext::new("/tmp/lbr-identity-output-b")
            .with_dataset_revision("kld", "dataset-rev-a");
        assert_ne!(
            original,
            checkpoint_path(&model, "kld", &config, &changed_output)
        );
    }

    #[test]
    fn minebench_checkpoint_path_ignores_artifact_run_id() {
        let model = identity_test_model("server --model-a");
        let context = CheckpointContext::new("/tmp/lbr-minebench-checkpoint");
        let first = identity_test_config(serde_json::json!({
            "run_id": "artifact-run-one",
            "run_name": "artifact-run-one",
            "output_dir": "/tmp/artifact-output-one",
            "_checkpoint_run_id_generated": true
        }));
        let second = identity_test_config(serde_json::json!({
            "run_id": "artifact-run-two",
            "run_name": "artifact-run-two",
            "output_dir": "/tmp/artifact-output-two",
            "_checkpoint_run_id_generated": true
        }));
        assert_eq!(
            checkpoint_path(&model, "minebench", &first, &context),
            checkpoint_path(&model, "minebench", &second, &context),
            "run-scoped artifact paths must not create a new checkpoint"
        );

        let blank_first = identity_test_config(serde_json::json!({
            "run_id": "  ",
            "run_name": ""
        }));
        let blank_second = identity_test_config(serde_json::json!({
            "run_id": "\t",
            "run_name": " "
        }));
        assert_eq!(
            checkpoint_path(&model, "minebench", &blank_first, &context),
            checkpoint_path(&model, "minebench", &blank_second, &context),
            "blank run IDs must use the same generated-run identity scope"
        );

        let explicit_first = identity_test_config(serde_json::json!({
            "run_id": "explicit-run-one",
            "output_dir": "/tmp/artifact-output-one"
        }));
        let explicit_second = identity_test_config(serde_json::json!({
            "run_id": "explicit-run-two",
            "output_dir": "/tmp/artifact-output-two"
        }));
        assert_ne!(
            checkpoint_path(&model, "minebench", &explicit_first, &context),
            checkpoint_path(&model, "minebench", &explicit_second, &context),
            "explicit run IDs must retain their intentional checkpoint scope"
        );
    }

    #[test]
    fn terminal_bench_checkpoint_identity_uses_resolved_revision() {
        let model = identity_test_model("server --model-a");
        let config = identity_test_config(serde_json::json!({}));
        let context = CheckpointContext::new("/tmp/lbr-terminal-checkpoint");
        let previous = std::env::var_os("TERMINAL_BENCH_COMMIT");

        // Restore the caller's environment before asserting, so a failed
        // assertion cannot leak this test's revision into another test.
        unsafe { std::env::remove_var("TERMINAL_BENCH_COMMIT") };
        let default_revision = checkpoint_path(&model, "terminal_bench", &config, &context);
        unsafe { std::env::set_var("TERMINAL_BENCH_COMMIT", "main") };
        let explicit_main = checkpoint_path(&model, "terminal_bench", &config, &context);
        unsafe { std::env::set_var("TERMINAL_BENCH_COMMIT", "commit-a") };
        let commit_a = checkpoint_path(&model, "terminal_bench", &config, &context);
        unsafe { std::env::set_var("TERMINAL_BENCH_COMMIT", "commit-b") };
        let commit_b = checkpoint_path(&model, "terminal_bench", &config, &context);
        match previous {
            Some(value) => unsafe { std::env::set_var("TERMINAL_BENCH_COMMIT", value) },
            None => unsafe { std::env::remove_var("TERMINAL_BENCH_COMMIT") },
        }

        assert_eq!(default_revision, explicit_main);
        assert_ne!(default_revision, commit_a);
        assert_ne!(commit_a, commit_b);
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
        let loaded = load_checkpoint(&path).unwrap();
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
        let dir = std::env::temp_dir().join(format!("lbr_cp_nonwritable_{}", std::process::id()));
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
    fn checkpoint_load_rejects_malformed_lines() {
        let path = tmp_checkpoint_path("malformed");
        let valid = serde_json::to_string(&TaskResult::new("task-0", true, 1.0, vec![])).unwrap();
        std::fs::write(&path, format!("{valid}\nnot json\n{{}}")).unwrap();
        let error = load_checkpoint(&path).expect_err("malformed checkpoint must not be skipped");
        let message = error.to_string();
        assert!(message.contains("invalid checkpoint JSON"), "{message}");
        assert!(message.contains("line 2"), "{message}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn checkpoint_load_rejects_duplicate_task_ids() {
        let path = tmp_checkpoint_path("duplicate");
        let task = TaskResult::new("task-0", true, 1.0, vec![]);
        let line = serde_json::to_string(&task).unwrap();
        std::fs::write(&path, format!("{line}\n{line}\n")).unwrap();
        let error = load_checkpoint(&path).unwrap_err();
        assert!(error.to_string().contains("duplicate task id"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn checkpoint_normalizes_numeric_task_ids_before_deduplication() {
        let path = tmp_checkpoint_path("canonical-ids");
        let first = TaskResult::new("task-01", true, 1.0, vec![]);
        let second = TaskResult::new("task-1", true, 1.0, vec![]);
        std::fs::write(
            &path,
            format!(
                "{}\n{}\n",
                serde_json::to_string(&first).unwrap(),
                serde_json::to_string(&second).unwrap()
            ),
        )
        .unwrap();
        let error = load_checkpoint(&path).unwrap_err();
        assert!(error.to_string().contains("duplicate task id 'task-1'"));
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
                        let task =
                            TaskResult::new(format!("task-{t}-{i}"), i % 2 == 0, 1.0, vec![]);
                        append_checkpoint(&path, &task).unwrap();
                    }
                });
            }
        });
        let loaded = load_checkpoint(&path).unwrap();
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
        let t_fail = TaskResult::new("task-1", false, 0.0, vec!["physics".into()]).with_metadata(
            Some(serde_json::json!({
                "question": long_snippet, "expected": "D", "predicted": "B",
            })),
        );
        let t_pass = TaskResult::new("task-12031", true, 1.0, vec![]).with_metadata(Some(
            serde_json::json!({
                "question": long_snippet, "expected": "A", "predicted": "A",
            }),
        ));

        let l1 = format_task_live_line(&t_fail);
        let l2 = format_task_live_line(&t_pass);
        assert_eq!(
            l1.len(),
            l2.len(),
            "equal-length snippets must yield equal-width lines"
        );
        assert!(l1.contains("FAIL"));
        assert!(l2.contains("PASS"));
        assert!(l1.contains("exp: D"));
        assert!(l1.contains("pred: B"));
        assert!(l2.contains("exp: A"));
        // Question-fallback snippet capped at 60 chars (response tails use 50).
        let snippet_count = l1.matches('z').count();
        assert_eq!(
            snippet_count, 60,
            "question-fallback snippet must be capped at 60 chars"
        );
    }

    #[test]
    fn live_line_prefers_response_tail() {
        let t =
            TaskResult::new("task-9", false, 0.0, vec![]).with_metadata(Some(serde_json::json!({
                "question": "Q".repeat(100),
                "expected": "C",
                "predicted": "A",
                "response_tail": "blah blah\nblah. Therefore, the answer is (A).",
            })));
        let line = format_task_live_line(&t);
        // Shows the END of the response, not the question.
        assert!(line.contains("the answer is (A)."), "line: {line}");
        assert!(
            !line.contains('Q'),
            "line must not show the question: {line}"
        );
        // Tails are capped at 50 chars.
        let after_last_pipe = line.rsplit('|').next().unwrap();
        assert!(after_last_pipe.trim().chars().count() <= 50, "line: {line}");
        // Whitespace collapsed: single line.
        assert!(!line.contains('\n'));
    }

    #[test]
    fn live_line_shows_option_text_when_short() {
        let t_short =
            TaskResult::new("task-1", true, 1.0, vec![]).with_metadata(Some(serde_json::json!({
                "expected": "A", "predicted": "A",
                "expected_text": "$200", "predicted_text": "$200",
            })));
        let line = format_task_live_line(&t_short);
        assert!(line.contains("exp: A ($200)"), "line: {line}");
        assert!(
            line.contains("pred: A |"),
            "pred column should be tight: {line}"
        );

        // Long option text (>10 chars) shows its last 10 chars, ellipsised.
        let t_long = TaskResult::new("task-2", true, 1.0, vec![])
            .with_metadata(Some(serde_json::json!({
                "expected": "B", "predicted": "B",
                "expected_text": "The correct pricing strategy here", "predicted_text": "The correct pricing strategy here",
            })));
        let line = format_task_live_line(&t_long);
        assert!(line.contains("exp: B (…ategy here)"), "line: {line}");
        assert!(!line.contains("pricing"), "line: {line}");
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

    #[test]
    fn sequential_rearm_restarts_benchmark_for_each_model() {
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut server = mockito::Server::new();
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(lifecycle_chat_response("ba"))
            .expect(2)
            .create();
        let model = lifecycle_model(&server.url());
        let client = Client::new(&server.url()).unwrap();
        let config = lifecycle_yaml(serde_json::json!({"words": ["ab"]}));
        let temp = tempfile::tempdir().unwrap();
        let context = CheckpointContext::new(temp.path().to_str().unwrap());

        for _ in 0..2 {
            benchmarks::pre_execute_benchmark("reverse", &config).unwrap();
            let result = run_benchmark(
                "reverse", &model, &client, &config, true, 1, false, &context,
            )
            .unwrap();
            assert_eq!(result.task_count(), 1);
            assert_eq!(result.raw["passed_tasks"], 1);
        }
        mock.assert();
    }

    #[test]
    fn quick_sampling_limits_sequential_execution() {
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut server = mockito::Server::new();
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(lifecycle_chat_response("x"))
            .expect(2)
            .create();
        let model = lifecycle_model(&server.url());
        let client = Client::new(&server.url()).unwrap();
        let words = (0..20).map(|index| format!("w{index}")).collect::<Vec<_>>();
        let base = lifecycle_yaml(serde_json::json!({"words": words}));
        let config = crate::config::attach_sample_percent(base, 10);
        let temp = tempfile::tempdir().unwrap();
        let context = CheckpointContext::new(temp.path().to_str().unwrap());

        benchmarks::pre_execute_benchmark("reverse", &config).unwrap();
        let result = run_benchmark(
            "reverse", &model, &client, &config, true, 1, false, &context,
        )
        .unwrap();

        assert_eq!(result.task_count(), 2);
        mock.assert();
    }

    #[test]
    fn quick_sampling_limits_parallel_execution() {
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut server = mockito::Server::new();
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(lifecycle_chat_response("x"))
            .expect(2)
            .create();
        let model = lifecycle_model(&server.url());
        let words = (0..20).map(|index| format!("w{index}")).collect::<Vec<_>>();
        let base = lifecycle_yaml(serde_json::json!({"words": words}));
        let config = crate::config::attach_sample_percent(base, 10);
        benchmarks::pre_execute_benchmark("reverse", &config).unwrap();
        let benchmark = benchmarks::get_benchmark("reverse").unwrap();
        let limit = sampling_task_limit("reverse", Some(benchmark), &config).unwrap();
        assert_eq!(limit, Some(2));

        let temp = tempfile::tempdir().unwrap();
        let mut results = Vec::new();
        let mut passed = 0;
        run_benchmark_parallel(
            "reverse",
            &model,
            &config,
            4,
            &mut results,
            &mut passed,
            false,
            &temp.path().join("checkpoint.jsonl"),
            false,
            &None,
            limit,
        )
        .unwrap();

        assert_eq!(results.len(), 2);
        mock.assert();
    }

    #[test]
    fn malformed_internal_sample_percent_is_rejected() {
        let config = lifecycle_yaml(serde_json::json!({"_sample_percent": "10"}));
        let benchmark = benchmarks::get_benchmark("reverse").unwrap();
        let error = sampling_task_limit("reverse", Some(benchmark), &config).unwrap_err();
        assert!(error.to_string().contains("non-numeric"));
    }

    #[test]
    fn legacy_context_callback_keeps_cumulative_snapshot_and_results() {
        let _pid_guard = TEST_PID_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut server = mockito::Server::new();
        let health = server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"data":[{"id":"mock"}]}"#)
            .expect(2)
            .create();
        let reverse = server
            .mock("POST", "/chat/completions")
            .match_body(mockito::Matcher::Regex("Write the word".to_string()))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(lifecycle_chat_response("ba"))
            .expect(1)
            .create();
        let base64 = server
            .mock("POST", "/chat/completions")
            .match_body(mockito::Matcher::Regex("Base64 encode".to_string()))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(lifecycle_chat_response("YQ=="))
            .expect(1)
            .create();
        let mut model = lifecycle_model(&server.url());
        model.cmd_stop = Some("exit 1".to_string());
        let mut benchmark_config = HashMap::new();
        benchmark_config.insert(
            "reverse".to_string(),
            lifecycle_yaml(serde_json::json!({"words": ["ab"]})),
        );
        benchmark_config.insert(
            "base64".to_string(),
            lifecycle_yaml(serde_json::json!({"words": ["a"], "num_samples": 1})),
        );
        let benchmarks = vec!["reverse".to_string(), "base64".to_string()];
        let temp = tempfile::tempdir().unwrap();
        let context = CheckpointContext::new(temp.path().to_str().unwrap());
        let mut snapshot_sizes = Vec::new();
        let mut callback = |snapshot: &HashMap<String, BenchmarkResult>,
                            _successful: &[String],
                            _failed: &[String],
                            _tasks: u64|
         -> Result<()> {
            snapshot_sizes.push(snapshot.len());
            Ok(())
        };
        let (results, successful, failed, timings) = run_model_with_context(
            &model,
            &benchmarks,
            &benchmark_config,
            &DockerConfig::default(),
            &[],
            true,
            1,
            false,
            &mut callback,
            &context,
        )
        .unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(snapshot_sizes, vec![1, 2]);
        assert_eq!(successful.len(), 2);
        assert!(failed.is_empty());
        assert_eq!(timings.len(), 2);
        health.assert();
        reverse.assert();
        base64.assert();
    }

    #[test]
    fn checkpoint_resume_recovers_interrupted_sequential_run() {
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut server = mockito::Server::new();
        let model = lifecycle_model(&server.url());
        let config = lifecycle_yaml(serde_json::json!({"words": ["ab", "cd"]}));
        let temp = tempfile::tempdir().unwrap();
        let context = CheckpointContext::new(temp.path().to_str().unwrap());
        let cp_path = checkpoint_path(&model, "reverse", &config, &context);

        {
            let first = server
                .mock("POST", "/chat/completions")
                .match_body(mockito::Matcher::Regex("ab".to_string()))
                .with_status(200)
                .with_header("content-type", "application/json")
                .with_body(lifecycle_chat_response("ba"))
                .expect(1)
                .create();
            let interrupted = server
                .mock("POST", "/chat/completions")
                .match_body(mockito::Matcher::Regex("cd".to_string()))
                .with_status(400)
                .with_body("{\"error\":\"interrupted\"}")
                .expect(1)
                .create();
            let client = Client::new(&server.url()).unwrap();
            benchmarks::pre_execute_benchmark("reverse", &config).unwrap();
            let error = run_benchmark(
                "reverse", &model, &client, &config, false, 1, false, &context,
            )
            .unwrap_err();
            assert!(error.to_string().contains("400"));
            first.assert();
            interrupted.assert();
        }

        assert_eq!(load_checkpoint(&cp_path).unwrap().len(), 1);
        {
            let resumed = server
                .mock("POST", "/chat/completions")
                .match_body(mockito::Matcher::Regex("cd".to_string()))
                .with_status(200)
                .with_header("content-type", "application/json")
                .with_body(lifecycle_chat_response("dc"))
                .expect(1)
                .create();
            let client = Client::new(&server.url()).unwrap();
            benchmarks::pre_execute_benchmark("reverse", &config).unwrap();
            let result = run_benchmark(
                "reverse", &model, &client, &config, false, 1, false, &context,
            )
            .unwrap();
            resumed.assert();
            assert_eq!(result.task_count(), 2);
            let tasks = result.raw["per_task"].as_array().unwrap();
            assert_eq!(tasks[0]["task_id"], "task-0");
            assert_eq!(tasks[1]["task_id"], "task-1");
            assert_eq!(tasks[0]["passed"], true);
            assert_eq!(tasks[1]["passed"], true);
        }
        assert!(!cp_path.exists(), "successful resume removes checkpoint");
    }

    #[test]
    fn quick_checkpoint_resume_stops_at_sample_limit() {
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut server = mockito::Server::new();
        let model = lifecycle_model(&server.url());
        let words = (0..20).map(|index| format!("w{index}")).collect::<Vec<_>>();
        let base = lifecycle_yaml(serde_json::json!({"words": words}));
        let config = crate::config::attach_sample_percent(base, 10);
        let temp = tempfile::tempdir().unwrap();
        let context = CheckpointContext::new(temp.path().to_str().unwrap());
        let cp_path = checkpoint_path(&model, "reverse", &config, &context);

        {
            let first = server
                .mock("POST", "/chat/completions")
                .match_body(mockito::Matcher::Regex("w0".to_string()))
                .with_status(200)
                .with_header("content-type", "application/json")
                .with_body(lifecycle_chat_response("x"))
                .expect(1)
                .create();
            let interrupted = server
                .mock("POST", "/chat/completions")
                .match_body(mockito::Matcher::Regex("w1".to_string()))
                .with_status(400)
                .with_body("{\"error\":\"interrupted\"}")
                .expect(1)
                .create();
            let client = Client::new(&server.url()).unwrap();
            benchmarks::pre_execute_benchmark("reverse", &config).unwrap();
            let error = run_benchmark(
                "reverse", &model, &client, &config, false, 1, false, &context,
            )
            .unwrap_err();
            assert!(error.to_string().contains("400"));
            first.assert();
            interrupted.assert();
        }

        assert_eq!(load_checkpoint(&cp_path).unwrap().len(), 1);
        {
            let resumed = server
                .mock("POST", "/chat/completions")
                .match_body(mockito::Matcher::Regex("w1".to_string()))
                .with_status(200)
                .with_header("content-type", "application/json")
                .with_body(lifecycle_chat_response("x"))
                .expect(1)
                .create();
            let client = Client::new(&server.url()).unwrap();
            benchmarks::pre_execute_benchmark("reverse", &config).unwrap();
            let result = run_benchmark(
                "reverse", &model, &client, &config, false, 1, false, &context,
            )
            .unwrap();
            resumed.assert();
            assert_eq!(result.task_count(), 2);
            let tasks = result.raw["per_task"].as_array().unwrap();
            assert_eq!(tasks[0]["task_id"], "task-0");
            assert_eq!(tasks[1]["task_id"], "task-1");
        }
        assert!(!cp_path.exists());
    }

    #[test]
    fn quick_sampling_discards_stale_checkpoint_ids() {
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut server = mockito::Server::new();
        let mock = server
            .mock("POST", "/chat/completions")
            .match_body(mockito::Matcher::Regex("w0".to_string()))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(lifecycle_chat_response("x"))
            .expect(1)
            .create();
        let model = lifecycle_model(&server.url());
        let client = Client::new(&server.url()).unwrap();
        let words = (0..20).map(|index| format!("w{index}")).collect::<Vec<_>>();
        let base = lifecycle_yaml(serde_json::json!({"words": words}));
        let config = crate::config::attach_sample_percent(base, 10);
        let temp = tempfile::tempdir().unwrap();
        let context = CheckpointContext::new(temp.path().to_str().unwrap());
        let cp_path = checkpoint_path(&model, "reverse", &config, &context);

        benchmarks::pre_execute_benchmark("reverse", &config).unwrap();
        for index in [1, 2, 19] {
            append_checkpoint(
                &cp_path,
                &TaskResult::new(format!("task-{index}"), true, 1.0, vec![]),
            )
            .unwrap();
        }
        let result = run_benchmark(
            "reverse", &model, &client, &config, false, 1, false, &context,
        )
        .unwrap();

        assert_eq!(result.task_count(), 2);
        let tasks = result.raw["per_task"].as_array().unwrap();
        assert_eq!(tasks[0]["task_id"], "task-0");
        assert_eq!(tasks[1]["task_id"], "task-1");
        mock.assert();
        assert!(!cp_path.exists());
    }

    #[test]
    fn parallel_workers_execute_and_restore_dataset_order() {
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut server = mockito::Server::new();
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(lifecycle_chat_response("ba"))
            .expect(2)
            .create();
        let model = lifecycle_model(&server.url());
        let config = lifecycle_yaml(serde_json::json!({"words": ["ab", "ab"]}));
        benchmarks::pre_execute_benchmark("reverse", &config).unwrap();
        let temp = tempfile::tempdir().unwrap();
        let mut results = Vec::new();
        let mut passed = 0;
        run_benchmark_parallel(
            "reverse",
            &model,
            &config,
            2,
            &mut results,
            &mut passed,
            false,
            &temp.path().join("checkpoint.jsonl"),
            false,
            &None,
            None,
        )
        .unwrap();
        mock.assert();
        assert_eq!(results.len(), 2);
        assert_eq!(passed, 2);
        assert_eq!(results[0].task_id, "task-0");
        assert_eq!(results[1].task_id, "task-1");
    }

    #[test]
    fn parallel_worker_failure_is_returned_to_caller() {
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut server = mockito::Server::new();
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(400)
            .with_body("{\"error\":\"bad request\"}")
            .expect(1)
            .create();
        let model = lifecycle_model(&server.url());
        let config = lifecycle_yaml(serde_json::json!({"words": ["ab"]}));
        benchmarks::pre_execute_benchmark("reverse", &config).unwrap();
        let temp = tempfile::tempdir().unwrap();
        let mut results = Vec::new();
        let mut passed = 0;
        let error = run_benchmark_parallel(
            "reverse",
            &model,
            &config,
            2,
            &mut results,
            &mut passed,
            false,
            &temp.path().join("checkpoint.jsonl"),
            false,
            &None,
            None,
        )
        .unwrap_err();
        mock.assert();
        assert!(error.to_string().contains("parallel execution of reverse"));
    }

    #[test]
    fn tools_execution_records_valid_tool_calls() {
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut server = mockito::Server::new();
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                serde_json::json!({
                    "choices": [{"message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call-1",
                            "function": {
                                "name": "reverse_string",
                                "arguments": "{\"input\":\"ab\"}"
                            }
                        }]
                    }}]
                })
                .to_string(),
            )
            .expect(1)
            .create();
        let model = lifecycle_model(&server.url());
        let client = Client::new(&server.url()).unwrap();
        let config = lifecycle_yaml(serde_json::json!({"words": ["ab"]}));
        benchmarks::pre_execute_benchmark("reverse_tools", &config).unwrap();
        let temp = tempfile::tempdir().unwrap();
        let context = CheckpointContext::new(temp.path().to_str().unwrap());
        let result = run_benchmark(
            "reverse_tools",
            &model,
            &client,
            &config,
            true,
            1,
            false,
            &context,
        )
        .unwrap();
        mock.assert();
        assert_eq!(result.task_count(), 1);
        assert_eq!(result.raw["passed_tasks"], 1);
        assert_eq!(result.raw["tool_calls_total"], 1);
        assert_eq!(result.raw["tool_calls_valid"], 1);
        assert_eq!(
            result.raw["per_task"][0]["metadata"]["tool_name"],
            "reverse_string"
        );
    }

    #[test]
    fn logprobs_are_captured_and_stripped_after_kld_execution() {
        let _state = BENCHMARK_STATE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let temp = tempfile::tempdir().unwrap();
        let prompts = temp.path().join("prompts.json");
        std::fs::write(&prompts, serde_json::json!(["prompt one"]).to_string()).unwrap();
        let mut server = mockito::Server::new();
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                serde_json::json!({
                    "choices": [{
                        "message": {"role": "assistant", "content": "x"},
                        "logprobs": {"content": [{
                            "top_logprobs": [{"token": "x", "logprob": -0.25}]
                        }]}
                    }]
                })
                .to_string(),
            )
            .expect(1)
            .create();
        let model = lifecycle_model(&server.url());
        let client = Client::new(&server.url()).unwrap();
        let config = lifecycle_yaml(serde_json::json!({
            "custom_prompts_path": prompts.to_string_lossy(),
            "num_prompts": 1
        }));
        benchmarks::pre_execute_benchmark("kld", &config).unwrap();
        let context = CheckpointContext::new(temp.path().to_str().unwrap());
        let mut result =
            run_benchmark("kld", &model, &client, &config, true, 1, false, &context).unwrap();
        mock.assert();
        assert_eq!(result.task_count(), 1);
        let entries = result.raw["per_task"][0]["metadata"]["logprobs"]
            .as_array()
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["token"], "x");
        crate::benchmarks::kld::strip_logprobs(&mut result);
        assert!(
            result.raw["per_task"][0]["metadata"]
                .get("logprobs")
                .is_none()
        );
    }

    #[test]
    fn fresh_sessions_do_not_share_conversation_history() {
        let mut server = mockito::Server::new();
        let response = lifecycle_chat_response("ok");
        let first = server
            .mock("POST", "/chat/completions")
            .match_body(mockito::Matcher::PartialJson(serde_json::json!({
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "one"}
                ]
            })))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(response.clone())
            .expect(1)
            .create();
        let second = server
            .mock("POST", "/chat/completions")
            .match_body(mockito::Matcher::PartialJson(serde_json::json!({
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "two"}
                ]
            })))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(response.clone())
            .expect(1)
            .create();
        let isolated = server
            .mock("POST", "/chat/completions")
            .match_body(mockito::Matcher::PartialJson(serde_json::json!({
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "three"}
                ]
            })))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(response)
            .expect(1)
            .create();
        let client = Client::new(&server.url()).unwrap();
        let mut tracker = TokenTracker::new(client.fresh_session());
        tracker
            .chat_completion_with_tools("mock", "sys", "one", vec![], None, true)
            .unwrap();
        tracker
            .chat_completion_with_tools("mock", "sys", "two", vec![], None, true)
            .unwrap();
        let mut isolated_tracker = TokenTracker::new(client.fresh_session());
        isolated_tracker
            .chat_completion_with_tools("mock", "sys", "three", vec![], None, true)
            .unwrap();
        first.assert();
        second.assert();
        isolated.assert();
    }

    #[test]
    fn deep_swe_checkpoint_scope_includes_resolved_revision_and_tools() {
        let revision = "0123456789abcdef0123456789abcdef01234567";
        let config = yaml_serde::to_value(serde_json::json!({
            "dataset_revision": revision,
        }))
        .unwrap();
        let context = CheckpointContext::new("benchmark_results");
        let scope = dataset_scope("deep_swe", &config, &context);
        assert_eq!(scope["deep_swe_dataset_revision"], revision);
        assert_eq!(scope["deep_swe_tools"]["pier_version"], "0.3.1");
        assert_eq!(
            scope["deep_swe_tools"]["little_coder_revision"],
            "7b271d6c6cb83dac6bf221260f966364c0ced04f"
        );
        let other = dataset_scope(
            "deep_swe",
            &yaml_serde::to_value(serde_json::json!({
                "dataset_revision": "fedcba9876543210fedcba9876543210fedcba98",
            }))
            .unwrap(),
            &context,
        );
        assert_ne!(
            scope["deep_swe_dataset_revision"],
            other["deep_swe_dataset_revision"]
        );
    }
}
