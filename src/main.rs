use llm_benchmark_runner::benchmarks;
use llm_benchmark_runner::client;
use llm_benchmark_runner::config;
use llm_benchmark_runner::report;
use llm_benchmark_runner::runner;
use llm_benchmark_runner::utils;

mod mock_report;

use anyhow::Result;
use clap::{Parser, Subcommand};
use llm_benchmark_runner::reports::model::BenchmarkResult;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Signal handler for Ctrl-C (SIGINT): stops the current model process and exits.
fn stop_model_and_exit() {
    let mut pid_lock = runner::CURRENT_MODEL_PID
        .lock()
        .expect(llm_benchmark_runner::shared::MUTEX_PANIC_MSG);
    if let Some(pid) = *pid_lock {
        *pid_lock = None;
        drop(pid_lock); // Release the lock before sending signals

        llm_benchmark_runner::shared::graceful_kill_process(pid as u32);
    }
    // Exit the main process (guards will already be dropped if they're in scope,
    // but we don't rely on that; the model is already stopped)
    std::process::exit(1);
}

const DEFAULT_CONFIG: &str = "models_config.yaml";
const RESULTS_FILE: &str = "benchmark_results/results.json";

/// Throttle for the mid-run full rewrite of results.json (P-1): rewrite at
/// most every K completed tasks or every T seconds, whichever comes first.
/// Unconditional writes at model end and run end are not throttled.
const PERSIST_THROTTLE_TASKS: u64 = 25;
const PERSIST_THROTTLE_SECS: std::time::Duration = std::time::Duration::from_secs(30);

/// Pure throttling decision for the mid-run full rewrite of results.json.
///
/// Returns true when the work accumulated since the last full write has
/// crossed EITHER threshold: at least `tasks_threshold` completed tasks, or
/// at least `time_threshold` elapsed. Either threshold alone triggers the
/// (expensive) full rewrite.
fn should_persist_results(
    tasks_since_last_write: u64,
    time_since_last_write: std::time::Duration,
    tasks_threshold: u64,
    time_threshold: std::time::Duration,
) -> bool {
    tasks_since_last_write >= tasks_threshold || time_since_last_write >= time_threshold
}

/// Mid-run persistence throttle state (P-1): tracks how much work has
/// accumulated since the last full rewrite of results.json.
struct PersistThrottle {
    tasks_since_last_write: u64,
    last_write: Option<std::time::Instant>,
}

impl PersistThrottle {
    fn new() -> Self {
        Self {
            tasks_since_last_write: 0,
            last_write: None,
        }
    }

    /// Should the full rewrite happen now? `None` (nothing written yet in
    /// this run) always writes: the first completed benchmark stays durable
    /// as early as before the throttle existed.
    fn should_write(&self) -> bool {
        match self.last_write {
            None => true,
            Some(t) => should_persist_results(
                self.tasks_since_last_write,
                t.elapsed(),
                PERSIST_THROTTLE_TASKS,
                PERSIST_THROTTLE_SECS,
            ),
        }
    }

    /// Accumulate work from a benchmark whose write was deferred.
    fn add_tasks(&mut self, tasks: u64) {
        self.tasks_since_last_write += tasks;
    }

    /// Record that a full rewrite just happened.
    fn mark_written(&mut self) {
        self.tasks_since_last_write = 0;
        self.last_write = Some(std::time::Instant::now());
    }
}

/// Default `run` output directory (results.json + reports). `RESULTS_FILE`
/// above is the results path under this directory; the `run --output` flag
/// overrides the directory for a single run.
const DEFAULT_OUTPUT_DIR: &str = "benchmark_results";

/// Derive the run output directory from the optional `--output` flag, falling
/// back to the default CWD-relative directory.
fn run_output_dir(output_flag: Option<&str>) -> String {
    output_flag
        .map(str::to_string)
        .unwrap_or_else(|| DEFAULT_OUTPUT_DIR.to_string())
}

/// Derive the results JSON path for a run output directory.
fn run_results_file(output_dir: &str) -> String {
    format!("{output_dir}/results.json")
}

/// Per-model benchmark state recovered from a previously-saved results file,
/// used to resume an interrupted run.
struct ResumeState {
    completed_benchmarks_per_model: HashMap<String, Vec<String>>,
    failed_benchmarks_per_model: HashMap<String, Vec<String>>,
    all_models_results: HashMap<String, HashMap<String, BenchmarkResult>>,
}

impl ResumeState {
    fn empty() -> Self {
        Self {
            completed_benchmarks_per_model: HashMap::new(),
            failed_benchmarks_per_model: HashMap::new(),
            all_models_results: HashMap::new(),
        }
    }
}

/// Parse a previously-saved results JSON into per-model completed/failed lists and
/// full results, enabling resume of interrupted runs. Returns a `ResumeState`.
fn load_resume_state(existing_results: Option<&serde_json::Value>) -> ResumeState {
    let mut state = ResumeState::empty();
    let known_benchmarks = benchmarks::get_benchmark_names();

    if let Some(existing) = existing_results
        && let Some(models) = existing.get("models").and_then(|v| v.as_object())
    {
        for (name, data) in models {
            if let Some(completed) = data.get("benchmarks_completed").and_then(|v| v.as_array()) {
                let completed_list: Vec<String> = completed
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect();
                // Warn if any completed benchmark no longer exists in the registry
                for bench_name in &completed_list {
                    if !known_benchmarks.contains(bench_name) {
                        eprintln!(
                            "Warning: resumed benchmark '{}' for model '{}' \
                             no longer exists in registry, skipping",
                            bench_name, name
                        );
                    }
                }
                state
                    .completed_benchmarks_per_model
                    .insert(name.clone(), completed_list);
            }
            if let Some(failed) = data.get("benchmarks_failed").and_then(|v| v.as_array()) {
                state.failed_benchmarks_per_model.insert(
                    name.clone(),
                    failed
                        .iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect(),
                );
            }
            // Deserialize the BenchmarkResult objects from the saved JSON.
            let mut per_model_benchmarks: HashMap<String, BenchmarkResult> = HashMap::new();
            if let Some(benchmark_data) = data.get("benchmarks").and_then(|v| v.as_object()) {
                for (bench_name, bench_result) in benchmark_data {
                    if let Ok(result) =
                        serde_json::from_value::<BenchmarkResult>(bench_result.clone())
                    {
                        per_model_benchmarks.insert(bench_name.clone(), result);
                    }
                }
            }
            state
                .all_models_results
                .insert(name.clone(), per_model_benchmarks);
        }
    }

    state
}

/// Running-sum timing accumulator used for O(1) ETA estimation across the model
/// loop. Avoids rebuilding/scanning timing vectors each model iteration.
struct TimingAccumulator {
    global_sum: std::time::Duration,
    global_count: usize,
    bench_sum: HashMap<String, std::time::Duration>,
    bench_count: HashMap<String, usize>,
}

impl TimingAccumulator {
    fn new() -> Self {
        Self {
            global_sum: std::time::Duration::from_secs(0),
            global_count: 0,
            bench_sum: HashMap::new(),
            bench_count: HashMap::new(),
        }
    }

    fn merge(&mut self, per_bench_timings: HashMap<String, Vec<std::time::Duration>>) {
        for (bench_name, timings) in per_bench_timings {
            let s = self.bench_sum.entry(bench_name.clone()).or_default();
            for t in &timings {
                *s += *t;
            }
            *self.bench_count.entry(bench_name).or_default() += timings.len();
            self.global_sum += timings.iter().cloned().sum::<std::time::Duration>();
            self.global_count += timings.len();
        }
    }

    /// Estimate the total remaining runtime for future models/benchmarks, using
    /// the per-benchmark average where known, else the global overall average.
    fn estimate_remaining(
        &self,
        model_idx: usize,
        models: &[config::Model],
        benchmarks: &[String],
        completed_benchmarks_per_model: &HashMap<String, Vec<String>>,
    ) -> std::time::Duration {
        let overall_avg = if self.global_count == 0 {
            std::time::Duration::from_secs(0)
        } else {
            self.global_sum.div_f64(self.global_count as f64)
        };
        if model_idx + 1 >= models.len() {
            return std::time::Duration::from_secs(0);
        }
        let mut remaining_est: std::time::Duration = std::time::Duration::from_secs(0);
        for future_model in &models[model_idx + 1..] {
            let future_completed = completed_benchmarks_per_model
                .get(&future_model.display_name)
                .cloned()
                .unwrap_or_default();
            for bench in benchmarks {
                if !future_completed.contains(bench) {
                    let bench_avg = self.bench_sum.get(bench).map(|s| {
                        let n = *self.bench_count.get(bench).unwrap_or(&0);
                        if n > 0 {
                            s.div_f64(n as f64)
                        } else {
                            // No completed timings for this benchmark yet; fall
                            // back to the overall average to avoid NaN from
                            // div_f64(0.0).
                            overall_avg
                        }
                    });
                    remaining_est += bench_avg.unwrap_or(overall_avg);
                }
            }
        }
        remaining_est
    }
}

#[derive(Parser)]
#[command(name = "llm-benchmark-runner")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Run {
        #[arg(short, long, default_value = DEFAULT_CONFIG)]
        config: String,
        #[arg(long)]
        no_resume: bool,
        /// Print each task's question, expected answer, and predicted answer
        /// as a fixed-width block while running, for live inspection.
        #[arg(long)]
        live: bool,
        /// Directory to write run output (results.json + reports) to.
        /// Defaults to `benchmark_results/` in the current directory.
        #[arg(short, long)]
        output: Option<String>,
    },
    TestModels {
        #[arg(short, long, default_value = DEFAULT_CONFIG)]
        config: String,
    },
    Report {
        #[arg(short, long, default_value = RESULTS_FILE)]
        results: String,
        #[arg(short, long, default_value = "benchmark_results")]
        output: String,
        #[arg(short = 'c', long, default_value = DEFAULT_CONFIG)]
        config: String,
    },
    /// Generate only comparison reports from existing results.
    Compare {
        #[arg(short = 'c', long, default_value = DEFAULT_CONFIG)]
        config: String,
        #[arg(short, long, default_value = RESULTS_FILE)]
        results: String,
        #[arg(short, long, default_value = "benchmark_results")]
        output: String,
    },
    /// Generate a mock report with synthetic minebench data for testing the voxel viewer.
    ///
    /// Development/preview utility only: bakes ~240 lines of synthetic data into the
    /// production build so report templates (HTML/Markdown, voxel viewer) can be
    /// rendered and eyeballed without a real benchmark run. Not part of the
    /// benchmarking workflow.
    MockReport,
    /// Browse individual questions, the model's answer, and the expected answer
    /// from a saved results file — useful for auditing why a pass rate is what it is.
    Browse {
        #[arg(short, long, default_value = RESULTS_FILE)]
        results: String,
        /// Only show tasks for this model (display name).
        #[arg(short, long)]
        model: Option<String>,
        /// Only show tasks for this benchmark (e.g. mmlu_pro).
        #[arg(short, long)]
        bench: Option<String>,
        /// Only show failed tasks.
        #[arg(long)]
        wrong: bool,
        /// Start offset (0-indexed) into the matching task list, for paging.
        #[arg(short, long, default_value_t = 0)]
        start: usize,
        /// Max tasks to show (0 = all). Default 100.
        #[arg(short, long, default_value_t = 100)]
        limit: usize,
        /// Dump each task's raw metadata as JSON instead of the pretty format.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // Install the Ctrl-C handler to stop the model process gracefully.
    ctrlc::set_handler(stop_model_and_exit).expect("Failed to set Ctrl-C handler");

    match cli.command {
        Commands::Run {
            config,
            no_resume,
            live,
            output,
        } => run_benchmarks(&config, no_resume, live, output.as_deref()),
        Commands::TestModels { config } => test_models(&config),
        Commands::Report {
            results,
            output,
            config,
        } => generate_report(&results, &output, &config),
        Commands::MockReport => mock_report::generate(),
        Commands::Compare {
            config,
            results,
            output,
        } => generate_comparison_reports(&config, &results, &output),
        Commands::Browse {
            results,
            model,
            bench,
            wrong,
            start,
            limit,
            json,
        } => browse_results(&results, model.as_deref(), bench.as_deref(), wrong, start, limit, json),
    }
}

fn run_benchmarks(
    config_path: &str,
    no_resume: bool,
    live: bool,
    output: Option<&str>,
) -> Result<()> {
    // Per-run output locations: `--output` relocates the results dir
    // (results.json + reports); without it, the default CWD-relative
    // `benchmark_results/` directory is used.
    let output_dir = run_output_dir(output);
    let results_file = run_results_file(&output_dir);

    println!("Loading config: {}", config_path);
    let config = config::load_config(config_path)?;
    if config.docker.mount_docker_socket {
        eprintln!(
            "⚠️  WARNING: mount_docker_socket is enabled — benchmark containers can access \
             the host Docker socket, granting full host root access on escape. Only use in \
             trusted environments."
        );
    }
    if config.models.is_empty() {
        return Err(anyhow::anyhow!("No models defined"));
    }
    let benchmarks: Vec<String> = if config.benchmarks.is_empty() {
        benchmarks::get_benchmark_names()
    } else {
        config.benchmarks.clone()
    };

    let existing_results = if !no_resume {
        load_existing_results(&results_file)?
    } else {
        runner::clear_all_checkpoints();
        None
    };
    // Build completed and failed benchmark tracking per model from any saved run
    let s = load_resume_state(existing_results.as_ref());
    let (
        mut completed_benchmarks_per_model,
        mut failed_benchmarks_per_model,
        mut all_models_results,
    ) = (
        s.completed_benchmarks_per_model,
        s.failed_benchmarks_per_model,
        s.all_models_results,
    );

    // Running-sum accumulator for O(1) ETA each model iteration.
    let mut timings = TimingAccumulator::new();

    println!("Benchmarks: {}", benchmarks.join(", "));

    // Pre-execute
    for bench_name in &benchmarks {
        let bench_cfg = config::attach_docker_config(
            config
                .benchmark
                .get(bench_name)
                .cloned()
                .unwrap_or(yaml_serde::Value::Null),
            &config.docker,
        );
        // Pre-execute failure (e.g. dataset download) is fatal: an empty item
        // list would otherwise score a confident-looking 0.0% for a model that
        // was never actually evaluated.
        //
        // Note: `run_model` re-runs `pre_execute` at the start of every model's
        // run to re-arm per-model iteration state on the shared benchmark
        // singletons (see `runner::run_model`).
        if let Err(e) = benchmarks::pre_execute_benchmark(bench_name, &bench_cfg) {
            eprintln!(
                "Error: pre-execute for benchmark '{}' failed: {}",
                bench_name, e
            );
            return Err(anyhow::anyhow!(
                "pre-execute for benchmark '{}' failed: {}",
                bench_name,
                e
            ));
        }
    }

    let total_models = config.models.len();
    let run_start = std::time::Instant::now();

    // Model loop
    for (model_idx, model) in config.models.iter().enumerate() {
        let model_completed_benchmarks = completed_benchmarks_per_model
            .get(&model.display_name)
            .cloned()
            .unwrap_or_default();
        let model_failed_benchmarks = failed_benchmarks_per_model
            .get(&model.display_name)
            .cloned()
            .unwrap_or_default();

        // Check if all benchmarks are completed (no failed ones to retry)
        let successful_count = model_completed_benchmarks.len();
        let failed_count = model_failed_benchmarks.len();
        if successful_count + failed_count == benchmarks.len() && failed_count == 0 {
            println!("\nSkipping completed model: {}", model.display_name);
            continue;
        }

        // Skip already-completed benchmarks; re-run the rest (failed + not-yet-attempted)
        let benchmarks_to_run: Vec<String> = benchmarks
            .iter()
            .filter(|b| !model_completed_benchmarks.contains(b))
            .cloned()
            .collect();

        // Persist results as the model's benchmarks complete, so an interrupted
        // run (Ctrl-C) still records what finished: the next resume skips it
        // instead of re-running (e.g. carwash otherwise pays its full cost on
        // every interrupted restart).
        //
        // Throttled full-rewrite (P-1): every persist_model_progress call
        // serializes the ENTIRE results.json, which grows with every completed
        // benchmark — an unconditional rewrite after each benchmark is O(N²) in
        // total serialized bytes at scale (many models × 10k-task benchmarks).
        // Mid-model writes are therefore throttled: at most every
        // PERSIST_THROTTLE_TASKS completed tasks or every PERSIST_THROTTLE_SECS,
        // whichever comes first (see should_persist_results). The first
        // completed benchmark of the run is always written (keeps early
        // progress durable, as before).
        //
        // Unconditional writes still happen:
        //   - at each model's end, via the model-loop save_results below,
        //   - at run end, via save_final_results.
        // The Ctrl-C handler does not persist (it stops the model process and
        // exits), so an interrupted run keeps whatever the last write saved.
        // Tradeoff: tasks completed after the last throttled write may be
        // re-run on resume. For benchmarks with per-task JSONL checkpoints
        // (runner::append_checkpoint), only the tasks since the last checkpoint
        // append are actually lost, so the practical re-run cost is small.
        let mut persist_throttle = PersistThrottle::new();
        let mut persist_progress = |partial: &HashMap<String, BenchmarkResult>,
                                   successful: &[String],
                                   failed: &[String],
                                   tasks_completed: u64| -> Result<()> {
            if persist_throttle.should_write() {
                persist_model_progress(
                    &mut all_models_results,
                    &mut completed_benchmarks_per_model,
                    &mut failed_benchmarks_per_model,
                    &model.display_name,
                    partial,
                    successful,
                    failed,
                    &results_file,
                )?;
                persist_throttle.mark_written();
            } else {
                persist_throttle.add_tasks(tasks_completed);
            }
            Ok(())
        };

        let (model_result, new_successful, new_failed, per_bench_timings) = runner::run_model(
            model,
            &benchmarks_to_run,
            &config.benchmark,
            &config.docker,
            &model_completed_benchmarks,
            no_resume,
            config.max_concurrency,
            live,
            &mut persist_progress,
        )?;
        // Merge per-model timings into running-sum accumulator.
        timings.merge(per_bench_timings);

        // Compute ETA: sum of estimated times for all remaining (model, benchmark) pairs.
        let remaining_est = timings.estimate_remaining(
            model_idx,
            &config.models,
            &benchmarks,
            &completed_benchmarks_per_model,
        );
        let eta_str = if remaining_est.is_zero() {
            "–".to_string()
        } else {
            utils::format_duration(remaining_est)
        };
        let total_runtime = run_start.elapsed();
        let runtime_str = utils::format_duration(total_runtime);
        println!(
            "\n  [model {}/{}] {} runtime: {}, ETA remaining: {}",
            model_idx + 1,
            total_models,
            model.display_name,
            runtime_str,
            eta_str
        );

        // Update in-memory results: merge the re-run (previously failed) results
        // into any already-completed results for this model. Replacing the whole
        // entry would discard successful benchmarks completed before the resume.
        all_models_results
            .entry(model.display_name.clone())
            .or_default()
            .extend(model_result);

        // Merge newly-completed benchmarks into the model's completed list so
        // benchmarks finished in an earlier run are not forgotten across resumes
        // (otherwise the next resume would re-run them).
        let mut merged_completed = model_completed_benchmarks.clone();
        for b in new_successful {
            if !merged_completed.contains(&b) {
                merged_completed.push(b);
            }
        }
        completed_benchmarks_per_model.insert(model.display_name.clone(), merged_completed);
        failed_benchmarks_per_model.insert(model.display_name.clone(), new_failed);

        // Unconditional full write at model end (P-1): every model's run ends
        // with a fresh full rewrite, so throttling only defers MID-model writes.
        // Errors mid-model abort before this point; the last throttled write
        // (plus per-task JSONL checkpoints) is what an interrupted resume sees.
        save_results(
            &all_models_results,
            &completed_benchmarks_per_model,
            &failed_benchmarks_per_model,
            &results_file,
        )?;
    }

    // Total runtime for the entire run
    let total_runtime = run_start.elapsed();
    let runtime_str = utils::format_duration(total_runtime);
    println!("\nTotal runtime: {}", runtime_str);

    // Post-execute for each benchmark (collects KLD pairwise + post results).
    let (kld_pairwise, post_execute_results) = run_post_execute(&benchmarks, &all_models_results);

    // Strip per-task logprobs from KLD results now that KL has been computed,
    // to avoid bloating the persisted JSON with large logprob arrays.
    for model_results in all_models_results.values_mut() {
        if let Some(kld_result) = model_results.get_mut(benchmarks::BENCHMARK_KLD) {
            crate::benchmarks::kld::strip_logprobs(kld_result);
        }
    }

    // Save final results JSON (with both models and kld_pairwise).
    let output_path = Path::new(&output_dir);
    save_final_results(
        &all_models_results,
        &completed_benchmarks_per_model,
        &failed_benchmarks_per_model,
        &kld_pairwise,
        &results_file,
    )?;

    // Generate reports from in-memory results, passing per-benchmark, per-model BenchmarkResult objects
    report::generate_reports(
        &all_models_results,
        output_path,
        &config.comparisons,
        &post_execute_results,
    )?;
    println!("\nBenchmark complete.");
    Ok(())
}

/// Run the post-execution phase for every benchmark, aggregating per-model results.
/// Returns the KLD pairwise map and the post-execute results.
fn run_post_execute(
    benchmarks: &[String],
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
) -> (
    serde_json::Map<String, serde_json::Value>,
    HashMap<String, BenchmarkResult>,
) {
    println!("\nPost-execution phase:");
    let mut kld_pairwise: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
    let mut post_execute_results: HashMap<String, BenchmarkResult> = HashMap::new();
    for bench_name in benchmarks {
        // Collect results from all models for this benchmark
        let model_results: HashMap<String, BenchmarkResult> = all_models_results
            .iter()
            .filter_map(|(model_name, bench_results)| {
                bench_results
                    .get(bench_name)
                    .map(|result| (model_name.clone(), result.clone()))
            })
            .collect();

        if model_results.is_empty() {
            eprintln!(
                "Warning: No model results for benchmark {}, skipping post_execute",
                bench_name
            );
            continue;
        }

        match benchmarks::post_execute_benchmark(bench_name, &model_results) {
            Ok(post_result) => {
                post_execute_results.insert(bench_name.clone(), post_result.clone());
                if bench_name == benchmarks::BENCHMARK_KLD {
                    // Extract raw JSON from the KLD post-execute result
                    if let Ok(value) = serde_json::to_value(&post_result)
                        && let Some(map) = value.as_object()
                    {
                        for (k, v) in map {
                            kld_pairwise.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("Warning: post-execute {} failed: {}", bench_name, e);
            }
        }
    }
    (kld_pairwise, post_execute_results)
}

/// Create the results output directory. On Unix, a directory we create is
/// restricted to the owning user (0700) so results (results.json carries
/// model outputs and diagnostics) are not world-readable; files inside keep
/// their default 0644 and are already unlistable via the directory mode.
/// Pre-existing directories (e.g. shared temp roots) are left as-is.
fn ensure_results_dir(path: &Path) -> Result<()> {
    let newly_created = !path.exists();
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    if newly_created
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path)?.permissions();
        perms.set_mode(0o700);
        fs::set_permissions(path, perms)?;
    }
    Ok(())
}

/// Write the final results JSON (models + kld_pairwise) atomically to RESULTS_FILE.
///
/// Reuses `build_model_json` so the persisted `benchmarks_completed`/
/// `benchmarks_failed` resume metadata stays in sync with `save_results` —
/// this final save overwrites the mid-run file, so it must preserve resume state
/// or completed benchmarks would be re-run on the next launch.
fn save_final_results(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    completed_per_model: &HashMap<String, Vec<String>>,
    failed_per_model: &HashMap<String, Vec<String>>,
    kld_pairwise: &serde_json::Map<String, serde_json::Value>,
    path: &str,
) -> Result<()> {
    if let Some(parent) = Path::new(path).parent() {
        ensure_results_dir(parent)?;
    }

    let models_json: serde_json::Map<String, serde_json::Value> = all_models_results
        .iter()
        .map(|(model_name, bench_results)| {
            (
                model_name.clone(),
                build_model_json(model_name, bench_results, completed_per_model, failed_per_model),
            )
        })
        .collect();

    let final_results = serde_json::json!({
        "models": models_json,
        "kld_pairwise": kld_pairwise,
    });
    let tmp_path = format!("{}.tmp", path);
    let json = serde_json::to_string_pretty(&final_results)?;
    fs::write(&tmp_path, json)?;
    fs::rename(&tmp_path, path)?;
    Ok(())
}

fn test_models(config_path: &str) -> Result<()> {
    // Ctrl-C handling: ModelProcessGuard sets CURRENT_MODEL_PID, which the
    // global signal handler (installed in main) uses to stop the model process
    // gracefully. The guard's Drop impl also cleans up on normal exit.

    println!("Loading config: {}", config_path);
    let config = config::load_config(config_path)?;
    if config.models.is_empty() {
        return Err(anyhow::anyhow!("No models defined in config"));
    }

    let mut results: Vec<(String, bool, String)> = Vec::new(); // name, success, message

    for model in &config.models {
        println!("\n  Testing model: {} ...", model.display_name);
        let process = match runner::start_model(&model.cmd) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("  FAIL: Failed to start model: {}", e);
                results.push((
                    model.display_name.clone(),
                    false,
                    format!("start error: {}", e),
                ));
                continue;
            }
        };

        let mut process_guard = runner::ModelProcessGuard::new(process, model.cmd_stop.clone());

        let client = match client::Client::new(&model.proxy) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("  FAIL: Failed to create client: {}", e);
                results.push((
                    model.display_name.clone(),
                    false,
                    format!("client error: {}", e),
                ));
                continue;
            }
        };

        if !runner::wait_for_health(&client) {
            eprintln!("  FAIL: Model proxy did not become healthy");
            results.push((
                model.display_name.clone(),
                false,
                "proxy not healthy".to_string(),
            ));
            continue;
        }
        println!("  Proxy healthy.");

        // Send test prompt
        let test_prompt = "Say hello in one word.";
        let test_system = "You are a helpful assistant.";
        let model_name_for_api = &model.model_name;
        match client.chat_completion(model_name_for_api, test_system, test_prompt) {
            Ok((response, output_tokens, thinking_tokens)) => {
                println!("  Prompt: {}", test_prompt);
                println!("  Response: {}", response);
                println!(
                    "  Tokens: output={}, thinking={}",
                    output_tokens
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "–".to_string()),
                    thinking_tokens
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "–".to_string())
                );
                println!("  SUCCESS");
                results.push((model.display_name.clone(), true, response.clone()));
            }
            Err(e) => {
                eprintln!("  FAIL: Chat completion failed: {}", e);
                results.push((
                    model.display_name.clone(),
                    false,
                    format!("chat error: {}", e),
                ));
            }
        }

        println!("  Stopping model: {}", model.display_name);
        process_guard.stop();
    }

    // Print summary
    println!("\n=== Test Summary ===");
    for (name, success, msg) in &results {
        if *success {
            // Truncate the response snippet to keep the summary readable
            let truncated_msg = if msg.len() > 50 {
                format!("{}...", &msg[..47])
            } else {
                msg.clone()
            };
            println!("  [PASS] {} - {}", name, truncated_msg);
        } else {
            println!("  [FAIL] {} - {}", name, msg);
        }
    }
    let pass_count = results.iter().filter(|(_, s, _)| *s).count();
    let fail_count = results.iter().filter(|(_, s, _)| !*s).count();
    println!(
        "  Total: {} tests, {} passed, {} failed",
        results.len(),
        pass_count,
        fail_count
    );

    if fail_count > 0 {
        Err(anyhow::anyhow!("Some model tests failed"))
    } else {
        Ok(())
    }
}

fn load_existing_results(path: &str) -> Result<Option<serde_json::Value>> {
    if !Path::new(path).exists() {
        return Ok(None);
    }
    let content = fs::read_to_string(path)?;
    let results: serde_json::Value = serde_json::from_str(&content)?;
    Ok(Some(results))
}

/// Deserialize all per-model benchmark results from a results JSON value.
///
/// Navigates `models.<model_name>.benchmarks.<bench_name>` and deserializes
/// each entry into a `BenchmarkResult`. Skips entries that fail to deserialize
/// (e.g. schema drift after a version upgrade).
fn deserialize_models_results(
    results_json: &serde_json::Value,
) -> HashMap<String, HashMap<String, BenchmarkResult>> {
    results_json
        .get("models")
        .and_then(|v| v.as_object())
        .map(|models_obj| {
            models_obj
                .iter()
                .filter_map(|(model_name, model_data)| {
                    model_data
                        .get("benchmarks")
                        .and_then(|v| v.as_object())
                        .map(|benchmarks_obj| {
                            let bench_results: HashMap<String, BenchmarkResult> = benchmarks_obj
                                .iter()
                                .filter_map(|(bench_name, bench_result)| {
                                    serde_json::from_value(bench_result.clone())
                                        .ok()
                                        .map(|r| (bench_name.clone(), r))
                                })
                                .collect();
                            (model_name.clone(), bench_results)
                        })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Build the per-model JSON object shared by both result writers.
///
/// Centralizing this keeps `save_results` (mid-run) and `save_final_results`
/// (end-of-run) in sync — the final save overwrites the mid-run file, so a
/// divergence here would silently drop `benchmarks_completed`/`benchmarks_failed`
/// and break resume.
fn build_model_json(
    model_name: &str,
    bench_results: &HashMap<String, BenchmarkResult>,
    completed_per_model: &HashMap<String, Vec<String>>,
    failed_per_model: &HashMap<String, Vec<String>>,
) -> serde_json::Value {
    let bench_values: serde_json::Map<String, serde_json::Value> = bench_results
        .iter()
        .map(|(bench_name, result)| {
            (
                bench_name.clone(),
                serde_json::to_value(result).unwrap_or(serde_json::json!(null)),
            )
        })
        .collect();
    serde_json::json!({
        "benchmarks": bench_values,
        "benchmarks_completed": completed_per_model
            .get(model_name)
            .cloned()
            .unwrap_or_default(),
        "benchmarks_failed": failed_per_model
            .get(model_name)
            .cloned()
            .unwrap_or_default(),
    })
}

/// Browse individual questions / answers from a saved results file.
///
/// Results are stored at `models.<model>.benchmarks.<bench>.raw.per_task[]`,
/// each entry carrying `task_id`, `passed`, `score`, `categories`, and a
/// benchmark-specific `metadata` object (MCQ benchmarks store
/// `question`/`expected`/`predicted`; ifeval stores `instruction_results`;
/// carwash stores `response`). This command renders whatever is present.
fn browse_results(
    results_path: &str,
    model_filter: Option<&str>,
    bench_filter: Option<&str>,
    wrong_only: bool,
    start: usize,
    limit: usize,
    as_json: bool,
) -> Result<()> {
    let content = fs::read_to_string(results_path)
        .map_err(|e| anyhow::anyhow!("Could not read results file '{}': {}", results_path, e))?;
    let results_json: serde_json::Value =
        serde_json::from_str(&content).map_err(|e| anyhow::anyhow!("Invalid JSON in '{}': {}", results_path, e))?;

    let models = match results_json.get("models") {
        Some(m) if m.is_object() => m.as_object().unwrap(),
        _ => return Err(anyhow::anyhow!("No 'models' object in results file. Has a run completed?")),
    };

    // Collect (model, bench, task) tuples in a stable order.
    let mut collected: Vec<(&str, &str, &serde_json::Value)> = Vec::new();
    for (model_name, model_val) in models {
        if let Some(model_filter) = model_filter
            && model_name != model_filter
        {
            continue;
        }
        let Some(benchmarks) = model_val.get("benchmarks").and_then(|b| b.as_object()) else {
            continue;
        };
        for (bench_name, bench_val) in benchmarks {
            if let Some(bench_filter) = bench_filter
                && bench_name != bench_filter
            {
                continue;
            }
            let Some(per_task) = bench_val
                .get("raw")
                .and_then(|r| r.get("per_task"))
                .and_then(|t| t.as_array())
            else {
                continue;
            };
            for task in per_task {
                if wrong_only && task.get("passed").and_then(|p| p.as_bool()) == Some(true) {
                    continue;
                }
                collected.push((model_name.as_str(), bench_name.as_str(), task));
            }
        }
    }

    let total_matching = collected.len();
    if total_matching == 0 {
        println!("No tasks matched (model={:?}, bench={:?}, wrong_only={}).", model_filter, bench_filter, wrong_only);
        return Ok(());
    }

    // Apply paging: [start, start+limit). limit == 0 means unlimited.
    let end = if limit == 0 {
        total_matching
    } else {
        (start + limit).min(total_matching)
    };
    let to_show = if start >= total_matching {
        0
    } else {
        end.saturating_sub(start)
    };

    let limit_desc = if limit == 0 {
        "all".to_string()
    } else {
        limit.to_string()
    };
    println!(
        "{} matching task(s) (start={}, limit={}).\n",
        total_matching, start, limit_desc
    );

    for (offset, (model_name, bench_name, task)) in collected.iter().enumerate().skip(start).take(to_show) {
        let task_id = task.get("task_id").and_then(|v| v.as_str()).unwrap_or("?");
        let passed = task.get("passed").and_then(|v| v.as_bool()).unwrap_or(false);
        let score = task.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let verdict = if passed { "PASSED" } else { "FAILED" };
        let cats: Vec<String> = task
            .get("categories")
            .and_then(|c| c.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let cat_str = if cats.is_empty() {
            String::new()
        } else {
            format!(" [{}]", cats.join(", "))
        };

        println!(
            "──── [{}] {}/{}  {}  score={:.2}{}  (#{})",
            bench_name, model_name, task_id, verdict, score, cat_str, offset
        );

        if as_json {
            let null = serde_json::Value::Null;
            let meta = task.get("metadata").unwrap_or(&null);
            println!("  {}", serde_json::to_string_pretty(meta).unwrap_or_else(|_| "null".into()));
            continue;
        }

        let null = serde_json::Value::Null;
        let meta = task.get("metadata").unwrap_or(&null);
        // MCQ knowledge benchmarks: question / expected / predicted.
        if let Some(q) = meta.get("question").and_then(|v| v.as_str()) {
            println!("  Question : {}", q);
        } else if let Some(inst) = meta.get("instruction_results") {
            // IFEval: show how many instructions were followed plus their results.
            let followed = meta.get("instruction_followed").and_then(|v| v.as_u64());
            let total_inst = meta.get("instruction_total").and_then(|v| v.as_u64());
            if let (Some(f), Some(t)) = (followed, total_inst) {
                println!("  Instructions: {}/{} followed", f, t);
            }
            println!("  Results    : {}", inst.to_string());
        } else if let Some(resp) = meta.get("response").and_then(|v| v.as_str()) {
            // carwash: show the raw response.
            println!("  Response   : {}", resp);
        }

        if let Some(expected) = meta.get("expected").and_then(|v| v.as_str()) {
            let text = meta.get("expected_text").and_then(|v| v.as_str()).unwrap_or("");
            if text.is_empty() {
                println!("  Expected : {}", expected);
            } else {
                println!("  Expected : {} ({})", expected, text);
            }
        }
        if let Some(predicted) = meta.get("predicted").and_then(|v| v.as_str()) {
            let mark = if predicted.is_empty() { "(none)" } else { "" };
            let text = meta.get("predicted_text").and_then(|v| v.as_str()).unwrap_or("");
            if text.is_empty() {
                println!("  Predicted: {}{}", predicted, mark);
            } else {
                println!("  Predicted: {} {} ({})", predicted, mark, text);
            }
        }
        // Any other metadata keys we didn't surface explicitly.
        let surfaced: Vec<&str> = vec![
            "question",
            "expected",
            "predicted",
            "expected_text",
            "predicted_text",
            "instruction_results",
            "response",
            "response_tail",
        ];
        if let Some(tail) = meta.get("response_tail").and_then(|v| v.as_str()) {
            println!("  Tail     : …{}", tail);
        }
        let extra: Vec<String> = meta
            .as_object()
            .map(|o| {
                o.iter()
                    .filter(|(k, _)| !surfaced.contains(&k.as_str()))
                    .map(|(k, v)| format!("{}: {}", k, v))
                    .collect()
            })
            .unwrap_or_default();
        if !extra.is_empty() {
            println!("  Extra      : {}", extra.join("  "));
        }
    }

    if to_show < total_matching {
        println!("\n… {} more task(s) not shown. Use --start {} to continue.", total_matching - to_show, start + to_show);
    }

    Ok(())
}

/// Merge one model's partial in-run state into the resume bookkeeping and
/// persist it to `path`, so a run interrupted mid-model records the benchmarks
/// completed so far and the next resume skips them instead of re-running.
///
/// `successful` is the model's FULL completed list (run_model seeds it from
/// previously-completed benchmarks); `failed` is this run's failures.
fn persist_model_progress(
    all_models_results: &mut HashMap<String, HashMap<String, BenchmarkResult>>,
    completed_per_model: &mut HashMap<String, Vec<String>>,
    failed_per_model: &mut HashMap<String, Vec<String>>,
    model_name: &str,
    partial_results: &HashMap<String, BenchmarkResult>,
    successful: &[String],
    failed: &[String],
    path: &str,
) -> Result<()> {
    all_models_results
        .entry(model_name.to_string())
        .or_default()
        .extend(partial_results.iter().map(|(k, v)| (k.clone(), v.clone())));
    completed_per_model.insert(model_name.to_string(), successful.to_vec());
    failed_per_model.insert(model_name.to_string(), failed.to_vec());
    save_results(all_models_results, completed_per_model, failed_per_model, path)
}

fn save_results(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    completed_per_model: &HashMap<String, Vec<String>>,
    failed_per_model: &HashMap<String, Vec<String>>,
    path: &str,
) -> Result<()> {
    // Each model carries its OWN completed/failed lists (not the most recently
    // processed model's).
    let models_json: serde_json::Map<String, serde_json::Value> = all_models_results
        .iter()
        .map(|(model_name, bench_results)| {
            (
                model_name.clone(),
                build_model_json(model_name, bench_results, completed_per_model, failed_per_model),
            )
        })
        .collect();

    let result = serde_json::json!({ "models": models_json });
    let tmp_path = format!("{}.tmp", path);
    let json = serde_json::to_string_pretty(&result)?;
    fs::write(&tmp_path, json)?;
    fs::rename(&tmp_path, path)?;
    Ok(())
}

fn generate_report(results_path: &str, output_dir: &str, config_path: &str) -> Result<()> {
    // Load JSON and convert to in-memory BenchmarkResult objects
    let content = fs::read_to_string(results_path)?;
    let results_json: serde_json::Value = serde_json::from_str(&content)?;
    let output_path = Path::new(output_dir);
    fs::create_dir_all(output_path)?;
    // Load config for comparisons
    let comparisons = if let Ok(config) = config::load_config(config_path) {
        config.comparisons
    } else {
        Vec::new()
    };
    // Deserialize the models and benchmarks into BenchmarkResult objects
    let all_models_results = deserialize_models_results(&results_json);

    // No post-execute aggregate when running report from JSON; just pass empty post_execute_results
    let post_execute_results: HashMap<String, BenchmarkResult> = HashMap::new();
    report::generate_reports(
        &all_models_results,
        output_path,
        &comparisons,
        &post_execute_results,
    )?;
    Ok(())
}

/// Generate only comparison reports from existing results (standalone `compare` command).
fn generate_comparison_reports(
    config_path: &str,
    results_path: &str,
    output_dir: &str,
) -> Result<()> {
    let config = config::load_config(config_path)?;
    if config.comparisons.is_empty() {
        println!("No comparisons defined in config.");
        return Ok(());
    }

    // Load JSON and deserialize to in-memory BenchmarkResult objects
    let content = fs::read_to_string(results_path)?;
    let results_json: serde_json::Value = serde_json::from_str(&content)?;
    let output_path = Path::new(output_dir);
    fs::create_dir_all(output_path)?;

    let all_models_results = deserialize_models_results(&results_json);

    // No post-execute aggregate when running from JSON; pass empty post_execute_results
    let post_execute_results: HashMap<String, BenchmarkResult> = HashMap::new();

    // Build the report input once and reuse it for all comparison reports (P4.1)
    let input = report::build_report_input(&all_models_results, &post_execute_results);

    // Generate comparison reports using the in-memory results
    for (idx, comparison) in config.comparisons.iter().enumerate() {
        if comparison.models.is_empty() {
            continue;
        }
        let filename = utils::comparison_filename(&comparison.title, idx);

        report::generate_comparison_report(&input, output_path, &filename, comparison)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // A-3: run-level `--output` derivation. The flag must relocate the
    // results dir (results.json + reports) while the unflagged default stays
    // the CWD-relative `benchmark_results/` layout.
    #[test]
    fn run_output_dir_derivation_honors_flag() {
        // No flag → default dir, and the classic default results path.
        assert_eq!(run_output_dir(None), DEFAULT_OUTPUT_DIR);
        assert_eq!(run_results_file(&run_output_dir(None)), RESULTS_FILE);

        // Flag → results file lands inside the given dir.
        let tmp = tempfile::tempdir().unwrap();
        let flagged = run_output_dir(Some(tmp.path().to_str().unwrap()));
        assert_eq!(flagged, tmp.path().to_str().unwrap());
        let results = run_results_file(&flagged);
        assert_eq!(Path::new(&results), &tmp.path().join("results.json"));
    }

    // A-3: clap-level check that `run` exposes --output/-o (no benchmark is
    // executed) and that the value flows into the struct.
    #[test]
    fn run_subcommand_exposes_output_flag() {
        use clap::CommandFactory;
        let cli = Cli::command();
        let run = cli
            .get_subcommands()
            .find(|c| c.get_name() == "run")
            .expect("run subcommand must exist");
        assert!(
            run.get_arguments()
                .any(|a| a.get_long() == Some("output") && a.get_short() == Some('o')),
            "run subcommand must expose --output/-o"
        );
        let mut run = run.clone();
        let help = run.render_help().to_string();
        println!("\n--- `run --help` ---\n{help}");
        assert!(help.contains("--output <OUTPUT>"), "help: {help}");

        let parsed =
            Cli::try_parse_from(["llm-benchmark-runner", "run", "--output", "my_out"]).unwrap();
        match parsed.command {
            Commands::Run { output, .. } => assert_eq!(output.as_deref(), Some("my_out")),
            _ => panic!("expected Run subcommand"),
        }
    }

    #[test]
    fn load_resume_state_parses_saved_results() {
        let json = serde_json::json!({
            "models": {
                "MyModel Q4": {
                    "status": "completed",
                    "benchmarks_completed": ["mmlu_pro"],
                    "benchmarks": {
                        "mmlu_pro": {
                            "scores": {},
                            "breakdowns": {},
                            "error_classification": {},
                            "artifacts": [],
                            "diagnostics": [],
                            "raw": {}
                        }
                    }
                }
            }
        });
        let st = load_resume_state(Some(&json));
        assert_eq!(
            st.completed_benchmarks_per_model.get("MyModel Q4").unwrap(),
            &vec!["mmlu_pro".to_string()]
        );
        assert!(st.failed_benchmarks_per_model.is_empty());
        let model = st.all_models_results.get("MyModel Q4").unwrap();
        assert!(model.contains_key("mmlu_pro"));
    }

    #[test]
    fn load_resume_state_none_is_empty() {
        let st = load_resume_state(None);
        assert!(st.completed_benchmarks_per_model.is_empty());
        assert!(st.failed_benchmarks_per_model.is_empty());
        assert!(st.all_models_results.is_empty());
    }

    // M-SEC4: the results directory must be created owner-only on Unix so
    // world users cannot read results.json.
    #[cfg(unix)]
    #[test]
    fn results_dir_is_created_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("benchmark_results");
        ensure_results_dir(&dir).unwrap();
        let mode = fs::metadata(&dir).unwrap().permissions().mode();
        assert_eq!(
            mode & 0o077,
            0,
            "results dir must not grant group/other bits, mode={:o}",
            mode
        );
        assert_eq!(mode & 0o700, 0o700, "results dir must remain usable by owner");
    }

    // Regression: the end-of-run save overwrites the mid-run results file. If it
    // omits benchmarks_completed/benchmarks_failed, the next launch can't tell
    // which benchmarks are done and re-runs everything (e.g. carwash). The shared
    // builder must always attach both lists per model.
    #[test]
    fn build_model_json_always_carries_resume_metadata() {
        let completed = HashMap::from([("M".to_string(), vec!["carwash".to_string()])]);
        let failed = HashMap::from([("M".to_string(), vec!["gpqa".to_string()])]);
        let v = build_model_json("M", &HashMap::new(), &completed, &failed);

        let got_completed: Vec<String> = v["benchmarks_completed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        let got_failed: Vec<String> = v["benchmarks_failed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        assert_eq!(got_completed, vec!["carwash".to_string()]);
        assert_eq!(got_failed, vec!["gpqa".to_string()]);

        // Unknown model → both lists present but empty (not omitted).
        let v2 = build_model_json("Other", &HashMap::new(), &completed, &failed);
        assert!(v2["benchmarks_completed"].as_array().unwrap().is_empty());
        assert!(v2["benchmarks_failed"].as_array().unwrap().is_empty());
    }

    // Round-trip: a file written by the final save (models + kld_pairwise) must
    // still be resumable — completed benchmarks are recognized on reload.
    #[test]
    fn final_save_roundtrip_preserves_completed() {        // The model must appear in all_models_results for its entry (and thus its
        // completed/failed lists) to be written to the JSON.
        let mut all = HashMap::new();
        all.insert("M".to_string(), HashMap::new());
        let completed = HashMap::from([("M".to_string(), vec!["carwash".to_string()])]);
        let failed = HashMap::new();
        let kld = serde_json::Map::new();
        let path = std::env::temp_dir().join(format!("lbr_final_save_{}.json", std::process::id()));
        let path_str = path.to_str().unwrap();
        save_final_results(&all, &completed, &failed, &kld, path_str).unwrap();

        let reloaded = load_existing_results(path_str).unwrap().unwrap();
        let st = load_resume_state(Some(&reloaded));
        assert_eq!(
            st.completed_benchmarks_per_model.get("M"),
            Some(&vec!["carwash".to_string()])
        );
        let _ = std::fs::remove_file(&path);
    }

    // Regression (C1): after a completed run, save_final_results writes the
    // full results.json (models + resume lists + kld_pairwise), then
    // generate_reports rewrites results.json. The report step must MERGE, not
    // clobber, or the KLD matrix and resume metadata silently vanish and the
    // next `run` re-executes everything. This drives the real pipeline into a
    // temp dir and asserts the on-disk schema survives report generation.
    #[test]
    fn generate_reports_preserves_full_results_schema() {
        let dir = tempfile::tempdir().unwrap();
        let output_dir = dir.path();
        let results_path = output_dir.join("results.json");
        let results_path_str = results_path.to_str().unwrap();

        // One model with one benchmark result.
        let mut bench_results: HashMap<String, BenchmarkResult> = HashMap::new();
        bench_results.insert(
            "mmlu_pro".to_string(),
            BenchmarkResult {
                scores: std::collections::BTreeMap::new(),
                breakdowns: std::collections::BTreeMap::new(),
                error_classification: std::collections::BTreeMap::new(),
                artifacts: vec![],
                diagnostics: vec![],
                raw: serde_json::json!({ "accuracy": 0.7 }),
            },
        );
        let mut all: HashMap<String, HashMap<String, BenchmarkResult>> = HashMap::new();
        all.insert("M".to_string(), bench_results);

        let completed = HashMap::from([("M".to_string(), vec!["mmlu_pro".to_string()])]);
        let failed = HashMap::from([("M".to_string(), vec!["gpqa".to_string()])]);

        // A non-trivial KLD pairwise entry whose value must survive verbatim.
        let kld: serde_json::Map<String, serde_json::Value> = serde_json::json!({
            "A-vs-B": { "avg_kld": 0.123, "num_prompts_evaluated": 42 }
        })
        .as_object()
        .unwrap()
        .clone();

        // 1) save_final_results writes the full schema.
        save_final_results(&all, &completed, &failed, &kld, results_path_str).unwrap();

        // 2) generate_reports rewrites results.json (the bug path).
        let post_execute: HashMap<String, BenchmarkResult> = HashMap::new();
        report::generate_reports(&all, output_dir, &[], &post_execute).unwrap();

        // 3) Read back from disk and assert the schema was NOT clobbered.
        let on_disk: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&results_path).unwrap(),
        )
        .unwrap();

        assert!(on_disk.get("models").map(|m| m.is_object()).unwrap_or(false),
            "results.json must still contain a 'models' object");

        let model = &on_disk["models"]["M"];
        assert!(
            model.get("benchmarks").map(|b| b.is_object()).unwrap_or(false),
            "the model must still have its 'benchmarks'")
        ;
        assert!(model["benchmarks"].get("mmlu_pro").is_some(),
            "the benchmark result must be preserved");

        let completed_after: Vec<String> = model["benchmarks_completed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        let failed_after: Vec<String> = model["benchmarks_failed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        assert_eq!(completed_after, vec!["mmlu_pro".to_string()],
            "benchmarks_completed must survive report generation");
        assert_eq!(failed_after, vec!["gpqa".to_string()],
            "benchmarks_failed must survive report generation");

        assert_eq!(
            &on_disk["kld_pairwise"],
            &serde_json::Value::Object(kld),
            "kld_pairwise must be preserved verbatim after report generation"
        );
    }

    // ---- P-1 throttled full-rewrite tests ----

    // (a) Unit test on the pure throttle decision function: given
    // tasks_since_last_write and time_since_last_write → bool.
    #[test]
    fn should_persist_results_thresholds() {
        let tasks = PERSIST_THROTTLE_TASKS;
        let secs = PERSIST_THROTTLE_SECS;

        // Under both thresholds → no write.
        assert!(!should_persist_results(
            0,
            std::time::Duration::ZERO,
            tasks,
            secs
        ));
        assert!(!should_persist_results(
            tasks - 1,
            secs - std::time::Duration::from_secs(1),
            tasks,
            secs
        ));

        // Task threshold crossed (≥ K tasks) → write, regardless of time.
        assert!(should_persist_results(
            tasks,
            std::time::Duration::ZERO,
            tasks,
            secs
        ));
        assert!(should_persist_results(
            10_000,
            std::time::Duration::ZERO,
            tasks,
            secs
        ));

        // Time threshold crossed (≥ T seconds) → write, regardless of tasks.
        assert!(!should_persist_results(
            0,
            secs - std::time::Duration::from_secs(1),
            tasks,
            secs
        ));
        assert!(should_persist_results(0, secs, tasks, secs));
        assert!(should_persist_results(
            1,
            secs + std::time::Duration::from_secs(5),
            tasks,
            secs
        ));

        // Either threshold alone suffices.
        assert!(should_persist_results(
            100,
            std::time::Duration::ZERO,
            tasks,
            secs
        ));
        assert!(should_persist_results(
            0,
            std::time::Duration::from_secs(120),
            tasks,
            secs
        ));
    }

    // The throttle state machine: first write is unconditional (nothing
    // written yet), then the task threshold gates subsequent writes.
    #[test]
    fn persist_throttle_writes_first_then_throttles() {
        let mut t = PersistThrottle::new();
        // Nothing written yet → write.
        assert!(
            t.should_write(),
            "first completed benchmark must always be written"
        );
        t.mark_written();

        // Fresh state → deferred, and small tasks accumulate below the threshold.
        assert!(!t.should_write());
        t.add_tasks(PERSIST_THROTTLE_TASKS - 1);
        assert!(
            !t.should_write(),
            "one task short of the threshold must stay deferred"
        );

        // Crossing the task threshold → write.
        t.add_tasks(1);
        assert!(
            t.should_write(),
            "reaching the task threshold must trigger a write"
        );
        t.mark_written();
        assert!(!t.should_write(), "counter must reset after a write");
    }

    // Regression: an interrupted run (Ctrl-C mid-model) must still record the
    // benchmarks that completed earlier in the model, or the next resume
    // re-runs them (e.g. carwash). Per-benchmark persistence + reload must
    // round-trip the completed list AND the results themselves.
    #[test]
    fn persist_model_progress_survives_interrupted_run() {
        let mut all: HashMap<String, HashMap<String, BenchmarkResult>> = HashMap::new();
        let mut completed: HashMap<String, Vec<String>> = HashMap::new();
        let mut failed: HashMap<String, Vec<String>> = HashMap::new();

        // carwash finishes; run_model's completed list carries it.
        let mut partial: HashMap<String, BenchmarkResult> = HashMap::new();
        partial.insert(
            "carwash".to_string(),
            BenchmarkResult {
                scores: std::collections::BTreeMap::new(),
                breakdowns: std::collections::BTreeMap::new(),
                error_classification: std::collections::BTreeMap::new(),
                artifacts: vec![],
                diagnostics: vec![],
                raw: serde_json::json!({ "pass": true }),
            },
        );
        let path = std::env::temp_dir().join(format!("lbr_mid_run_{}.json", std::process::id()));
        let path_str = path.to_str().unwrap();
        persist_model_progress(
            &mut all,
            &mut completed,
            &mut failed,
            "Medium",
            &partial,
            &["carwash".to_string()],
            &[],
            path_str,
        )
        .unwrap();

        // Simulate the Ctrl-C: reload the file exactly like a fresh `run` does.
        let reloaded = load_existing_results(path_str).unwrap().unwrap();
        let st = load_resume_state(Some(&reloaded));
        assert_eq!(
            st.completed_benchmarks_per_model.get("Medium"),
            Some(&vec!["carwash".to_string()]),
            "carwash must be recognized as completed after an interrupted run"
        );
        assert!(
            st.failed_benchmarks_per_model.get("Medium").unwrap().is_empty()
        );
        let model = st.all_models_results.get("Medium").unwrap();
        assert!(
            model.contains_key("carwash"),
            "the completed benchmark's result must be persisted, not just its status"
        );
        assert_eq!(model["carwash"].raw["pass"], true);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn timing_accumulator_advances_and_estimates() {
        let mut t = TimingAccumulator::new();
        let mut per_bench = HashMap::new();
        per_bench.insert(
            "mmlu_pro".to_string(),
            vec![
                std::time::Duration::from_secs(4),
                std::time::Duration::from_secs(6),
            ],
        );
        t.merge(per_bench);

        // No future models → remaining estimate is zero.
        assert_eq!(
            t.estimate_remaining(0, &[], &["mmlu_pro".to_string()], &HashMap::new()),
            std::time::Duration::from_secs(0)
        );

        // One future model that still needs "mmlu_pro" → estimated via bench avg (5s).
        let completed = HashMap::new();
        let make_model = |name: &str| config::Model {
            model_name: name.into(),
            display_name: name.into(),
            cmd: "".into(),
            proxy: "".into(),
            cmd_stop: None,
            set_params: None,
            rate_limit_ms: None,
        };
        let models = vec![make_model("M1"), make_model("M2")];
        // model_idx=0 with 2 models → one future model remains.
        let est = t.estimate_remaining(0, &models, &["mmlu_pro".to_string()], &completed);
        // Average of 4s and 6s = 5s.
        assert_eq!(est, std::time::Duration::from_secs(5));
    }
}
