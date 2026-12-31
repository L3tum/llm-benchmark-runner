#![allow(
    clippy::assigning_clones,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::format_push_string,
    clippy::missing_errors_doc,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::implicit_hasher,
    clippy::float_cmp,
    clippy::match_same_arms,
    clippy::unnecessary_wraps,
    clippy::similar_names,
    clippy::needless_pass_by_value,
    clippy::missing_panics_doc,
    clippy::ref_option,
    clippy::semicolon_if_nothing_returned,
    clippy::manual_let_else,
    clippy::trivially_copy_pass_by_ref,
    clippy::format_collect,
    clippy::return_self_not_must_use,
    clippy::map_unwrap_or,
    clippy::default_trait_access,
    clippy::comparison_chain,
    clippy::needless_continue,
    clippy::unused_self,
    clippy::struct_excessive_bools,
    clippy::no_effect_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons
)]

use llm_benchmark_runner::benchmarks;
use llm_benchmark_runner::client;
use llm_benchmark_runner::config;
use llm_benchmark_runner::report;
use llm_benchmark_runner::runner;
use llm_benchmark_runner::utils;

mod mock_report;

use anyhow::Result;
use clap::{Parser, Subcommand};
use llm_benchmark_runner::reports::generator::{ReportContext, ReportGenerator};
use llm_benchmark_runner::reports::html::HtmlReportGenerator;
use llm_benchmark_runner::reports::markdown::MarkdownReportGenerator;
use llm_benchmark_runner::reports::model::{BenchmarkResult, ReportInput};
use serde::Serialize;
use serde::ser::{SerializeMap, Serializer};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Signal handler for Ctrl-C (SIGINT): stops the current model process and exits.
fn stop_model_and_exit() {
    // Pier runs in its own process group; stop it as well as the model server.
    benchmarks::deep_swe::interrupt_active_pier();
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
    output_flag.map_or_else(|| DEFAULT_OUTPUT_DIR.to_string(), str::to_string)
}

/// Derive the results JSON path for a run output directory.
fn run_results_file(output_dir: &str) -> String {
    format!("{output_dir}/results.json")
}

/// Per-model benchmark state recovered from a previously-saved results file,
/// used to resume an interrupted run.
#[derive(Debug)]
struct ResumeState {
    completed_benchmarks_per_model: HashMap<String, Vec<String>>,
    failed_benchmarks_per_model: HashMap<String, Vec<String>>,
    all_models_results: HashMap<String, HashMap<String, BenchmarkResult>>,
    /// Saved per-model identity metadata, retained separately so invalidation
    /// does not need to deserialize the large result payloads a second time.
    resume_identities: HashMap<String, serde_json::Value>,
}

impl ResumeState {
    fn empty() -> Self {
        Self {
            completed_benchmarks_per_model: HashMap::new(),
            failed_benchmarks_per_model: HashMap::new(),
            all_models_results: HashMap::new(),
            resume_identities: HashMap::new(),
        }
    }
}

/// Display names are the keys of the persisted results map and the public
/// report model labels. Reject duplicates instead of merging two different
/// models into one resume entry.
fn validate_model_display_names(models: &[config::Model]) -> Result<()> {
    let mut seen = HashSet::new();
    for model in models {
        if !seen.insert(model.display_name.as_str()) {
            return Err(anyhow::anyhow!(
                "duplicate model display name '{}'; display names must be unique for resume and checkpoints",
                model.display_name
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
fn parse_resume_benchmark_list(
    data: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    model_name: &str,
) -> Result<Option<Vec<String>>> {
    let Some(value) = data.get(field) else {
        return Ok(None);
    };
    let values = value.as_array().ok_or_else(|| {
        anyhow::anyhow!(
            "invalid results JSON: models.{model_name}.{field} must be an array of benchmark IDs"
        )
    })?;
    let mut names = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        let name = value.as_str().ok_or_else(|| {
            anyhow::anyhow!(
                "invalid results JSON: models.{model_name}.{field}[{index}] must be a string benchmark ID"
            )
        })?;
        names.push(name.to_string());
    }
    Ok(Some(names))
}

fn valid_resume_benchmark_names(
    names: Vec<String>,
    known_benchmarks: &HashSet<String>,
    model_name: &str,
    field: &str,
) -> Vec<String> {
    let mut seen = HashSet::new();
    names
        .into_iter()
        .filter(|name| {
            if !known_benchmarks.contains(name) {
                eprintln!(
                    "Warning: resumed benchmark '{name}' for model '{model_name}' \
                     in {field} no longer exists in registry, skipping"
                );
                return false;
            }
            if !seen.insert(name.clone()) {
                eprintln!(
                    "Warning: duplicate resumed benchmark '{name}' for model '{model_name}' \
                     in {field}, ignoring duplicate"
                );
                return false;
            }
            true
        })
        .collect()
}

fn deserialize_model_benchmarks(
    model_name: &str,
    model_data: &serde_json::Value,
) -> Result<HashMap<String, BenchmarkResult>> {
    let model_object = model_data.as_object().ok_or_else(|| {
        anyhow::anyhow!("invalid results JSON: model '{model_name}' must be an object")
    })?;
    let Some(benchmarks_value) = model_object.get("benchmarks") else {
        return Ok(HashMap::new());
    };
    let benchmark_objects = benchmarks_value.as_object().ok_or_else(|| {
        anyhow::anyhow!("invalid results JSON: models.{model_name}.benchmarks must be an object")
    })?;

    let mut results = HashMap::new();
    for (bench_name, bench_result) in benchmark_objects {
        let result = serde_json::from_value::<BenchmarkResult>(bench_result.clone()).map_err(
            |error| {
                anyhow::anyhow!(
                    "invalid results JSON for model '{model_name}', benchmark '{bench_name}': {error}"
                )
            },
        )?;
        results.insert(bench_name.clone(), result);
    }
    Ok(results)
}

/// Parse a previously-saved results JSON into per-model completed/failed lists
/// and full results. Malformed JSON and malformed result schemas are errors.
/// Unknown completed/failed IDs are warned about and invalidated; unknown but
/// valid result entries remain available for reporting and persistence.
#[cfg(test)]
fn load_resume_state(existing_results: Option<&serde_json::Value>) -> Result<ResumeState> {
    let mut state = ResumeState::empty();
    let Some(existing) = existing_results else {
        return Ok(state);
    };
    let existing_object = existing.as_object().ok_or_else(|| {
        anyhow::anyhow!("invalid results JSON: top-level value must be an object")
    })?;
    let Some(models_value) = existing_object.get("models") else {
        return Ok(state);
    };
    let models = models_value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("invalid results JSON: 'models' must be an object"))?;
    let known_benchmarks: HashSet<String> = benchmarks::get_benchmark_names().into_iter().collect();

    for (name, data) in models {
        let data_object = data.as_object().ok_or_else(|| {
            anyhow::anyhow!("invalid results JSON: model '{name}' must be an object")
        })?;
        if let Some(identity) = data_object.get("resume_identity") {
            let identity_object = identity.as_object().ok_or_else(|| {
                anyhow::anyhow!("invalid resume_identity for model '{name}': expected an object")
            })?;
            if identity_object
                .get("model")
                .and_then(|value| value.as_str())
                .is_none()
                || identity_object
                    .get("benchmarks")
                    .and_then(|value| value.as_object())
                    .is_none_or(|fingerprints| {
                        fingerprints.values().any(|value| !value.is_string())
                    })
            {
                return Err(anyhow::anyhow!(
                    "invalid resume_identity for model '{name}': missing or malformed model/benchmark fingerprints"
                ));
            }
            state
                .resume_identities
                .insert(name.clone(), identity.clone());
        }
        let per_model_benchmarks = deserialize_model_benchmarks(name, data)?;
        for bench_name in per_model_benchmarks.keys() {
            if !known_benchmarks.contains(bench_name) {
                eprintln!(
                    "Warning: resumed result for unknown benchmark '{bench_name}' \
                     on model '{name}'; retaining it for reporting, not resume"
                );
            }
        }
        let completed = parse_resume_benchmark_list(data_object, "benchmarks_completed", name)?
            .map(|names| {
                valid_resume_benchmark_names(names, &known_benchmarks, name, "benchmarks_completed")
            });
        let mut failed =
            parse_resume_benchmark_list(data_object, "benchmarks_failed", name)?.map(|names| {
                valid_resume_benchmark_names(names, &known_benchmarks, name, "benchmarks_failed")
            });
        if let (Some(completed), Some(failed)) = (&completed, &mut failed) {
            let before = failed.len();
            failed.retain(|benchmark| !completed.contains(benchmark));
            if failed.len() != before {
                eprintln!(
                    "Warning: model '{name}' has a benchmark in both completed and failed lists; \
                     keeping it completed"
                );
            }
        }
        if let Some(completed) = completed {
            state
                .completed_benchmarks_per_model
                .insert(name.clone(), completed);
        }
        if let Some(failed) = failed {
            state
                .failed_benchmarks_per_model
                .insert(name.clone(), failed);
        }
        state
            .all_models_results
            .insert(name.clone(), per_model_benchmarks);
    }

    Ok(state)
}

#[derive(serde::Deserialize)]
struct OwnedResumeModel {
    #[serde(default)]
    benchmarks: HashMap<String, serde_json::Value>,
    #[serde(default, deserialize_with = "deserialize_present_string_vec")]
    benchmarks_completed: Option<Vec<String>>,
    #[serde(default, deserialize_with = "deserialize_present_string_vec")]
    benchmarks_failed: Option<Vec<String>>,
    #[serde(default, deserialize_with = "deserialize_present_value")]
    resume_identity: Option<serde_json::Value>,
}

fn deserialize_present_string_vec<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    <Vec<String> as serde::Deserialize>::deserialize(deserializer).map(Some)
}

fn deserialize_present_value<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<serde_json::Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    <serde_json::Value as serde::Deserialize>::deserialize(deserializer).map(Some)
}

/// Owning resume loader used by the run loop. `serde_json::from_value` consumes
/// each result value, so no intermediate clone of the raw per-task payload is
/// needed and the original JSON can be dropped immediately afterwards.
fn load_resume_state_owned(existing_results: Option<serde_json::Value>) -> Result<ResumeState> {
    let mut state = ResumeState::empty();
    let Some(existing) = existing_results else {
        return Ok(state);
    };
    let serde_json::Value::Object(mut root) = existing else {
        return Err(anyhow::anyhow!(
            "invalid results JSON: top-level value must be an object"
        ));
    };
    let Some(models_value) = root.remove("models") else {
        return Ok(state);
    };
    let serde_json::Value::Object(models) = models_value else {
        return Err(anyhow::anyhow!(
            "invalid results JSON: 'models' must be an object"
        ));
    };
    let known_benchmarks: HashSet<String> = benchmarks::get_benchmark_names().into_iter().collect();

    for (name, model_value) in models {
        let model: OwnedResumeModel = serde_json::from_value(model_value)
            .map_err(|error| anyhow::anyhow!("invalid results JSON for model '{name}': {error}"))?;
        if let Some(identity) = model.resume_identity {
            let identity_object = identity.as_object().ok_or_else(|| {
                anyhow::anyhow!("invalid resume_identity for model '{name}': expected an object")
            })?;
            if identity_object
                .get("model")
                .and_then(|value| value.as_str())
                .is_none()
                || identity_object
                    .get("benchmarks")
                    .and_then(|value| value.as_object())
                    .is_none_or(|fingerprints| {
                        fingerprints.values().any(|value| !value.is_string())
                    })
            {
                return Err(anyhow::anyhow!(
                    "invalid resume_identity for model '{name}': missing or malformed model/benchmark fingerprints"
                ));
            }
            state.resume_identities.insert(name.clone(), identity);
        }

        let mut per_model_benchmarks = HashMap::new();
        for (bench_name, bench_value) in model.benchmarks {
            let result =
                serde_json::from_value::<BenchmarkResult>(bench_value).map_err(|error| {
                    anyhow::anyhow!(
                        "invalid results JSON for model '{name}', benchmark '{bench_name}': {error}"
                    )
                })?;
            per_model_benchmarks.insert(bench_name, result);
        }
        for bench_name in per_model_benchmarks.keys() {
            if !known_benchmarks.contains(bench_name) {
                eprintln!(
                    "Warning: resumed result for unknown benchmark '{bench_name}' \
                     on model '{name}'; retaining it for reporting, not resume"
                );
            }
        }
        let completed = model.benchmarks_completed.map(|names| {
            valid_resume_benchmark_names(names, &known_benchmarks, &name, "benchmarks_completed")
        });
        let mut failed = model.benchmarks_failed.map(|names| {
            valid_resume_benchmark_names(names, &known_benchmarks, &name, "benchmarks_failed")
        });
        if let (Some(completed), Some(failed)) = (&completed, &mut failed) {
            let before = failed.len();
            failed.retain(|benchmark| !completed.contains(benchmark));
            if failed.len() != before {
                eprintln!(
                    "Warning: model '{name}' has a benchmark in both completed and failed lists; \
                     keeping it completed"
                );
            }
        }
        if let Some(completed) = completed {
            state
                .completed_benchmarks_per_model
                .insert(name.clone(), completed);
        }
        if let Some(failed) = failed {
            state
                .failed_benchmarks_per_model
                .insert(name.clone(), failed);
        }
        state
            .all_models_results
            .insert(name.clone(), per_model_benchmarks);
    }
    Ok(state)
}

/// The small amount of post-execution state needed after the original resume
/// JSON has been deserialized and released. Keeping this separate prevents the
/// multi-megabyte results document from living for the whole model loop.
#[derive(Default)]
struct SavedRunResults {
    kld_pairwise: serde_json::Map<String, serde_json::Value>,
    post_execute_results: HashMap<String, BenchmarkResult>,
}

#[cfg(test)]
fn saved_run_results(saved: Option<&serde_json::Value>) -> SavedRunResults {
    let kld_pairwise = saved
        .and_then(|results| results.get("kld_pairwise"))
        .and_then(|saved| saved.as_object())
        .cloned()
        .unwrap_or_default();
    let post_execute_results = saved
        .map(crate::benchmarks::kld::saved_post_execute_results)
        .unwrap_or_default();
    SavedRunResults {
        kld_pairwise,
        post_execute_results,
    }
}

fn configured_minebench_run_id(benchmark: &yaml_serde::Value) -> Option<String> {
    for key in ["run_id", "run_name"] {
        if let Some(value) = config::extract_string(benchmark, key) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn with_minebench_run_config_inner(
    mut benchmark_config: HashMap<String, yaml_serde::Value>,
    output_dir: &str,
    run_id: &str,
    generated_run_id: bool,
) -> HashMap<String, yaml_serde::Value> {
    let minebench = benchmark_config
        .remove("minebench")
        .unwrap_or(yaml_serde::Value::Null);
    let minebench = match minebench {
        yaml_serde::Value::Mapping(mut map) => {
            map.insert(
                yaml_serde::Value::String("output_dir".to_string()),
                yaml_serde::Value::String(output_dir.to_string()),
            );
            map.insert(
                yaml_serde::Value::String("run_id".to_string()),
                yaml_serde::Value::String(run_id.to_string()),
            );
            map.insert(
                yaml_serde::Value::String("_checkpoint_run_id_generated".to_string()),
                yaml_serde::Value::Bool(generated_run_id),
            );
            yaml_serde::Value::Mapping(map)
        }
        yaml_serde::Value::Null => {
            let mut map = yaml_serde::Mapping::new();
            map.insert(
                yaml_serde::Value::String("output_dir".to_string()),
                yaml_serde::Value::String(output_dir.to_string()),
            );
            map.insert(
                yaml_serde::Value::String("run_id".to_string()),
                yaml_serde::Value::String(run_id.to_string()),
            );
            map.insert(
                yaml_serde::Value::String("_checkpoint_run_id_generated".to_string()),
                yaml_serde::Value::Bool(generated_run_id),
            );
            yaml_serde::Value::Mapping(map)
        }
        other => other,
    };
    benchmark_config.insert("minebench".to_string(), minebench);
    benchmark_config
}

/// Inject a randomly generated artifact run ID.  The marker tells checkpoint
/// identity normalization to ignore only this run-scoped value.
fn with_minebench_run_config(
    benchmark_config: HashMap<String, yaml_serde::Value>,
    output_dir: &str,
    run_id: &str,
) -> HashMap<String, yaml_serde::Value> {
    with_minebench_run_config_inner(benchmark_config, output_dir, run_id, true)
}

/// Inject an operator-configured run ID, which remains part of checkpoint
/// identity while artifact directories remain run-scoped.
fn with_explicit_minebench_run_config(
    benchmark_config: HashMap<String, yaml_serde::Value>,
    output_dir: &str,
    run_id: &str,
) -> HashMap<String, yaml_serde::Value> {
    with_minebench_run_config_inner(benchmark_config, output_dir, run_id, false)
}

/// Keep Pier's durable job directories under the runner's selected output
/// directory. This is internal configuration, not a user-facing DeepSWE knob.
fn with_deep_swe_output_config(
    mut benchmark_config: HashMap<String, yaml_serde::Value>,
    output_dir: &str,
    benchmarks: &[String],
) -> HashMap<String, yaml_serde::Value> {
    if !benchmarks.iter().any(|name| name == "deep_swe") {
        return benchmark_config;
    }
    let deep_swe = benchmark_config
        .remove("deep_swe")
        .unwrap_or(yaml_serde::Value::Null);
    let deep_swe = match deep_swe {
        yaml_serde::Value::Mapping(mut map) => {
            map.insert(
                yaml_serde::Value::String("_output_dir".to_string()),
                yaml_serde::Value::String(output_dir.to_string()),
            );
            yaml_serde::Value::Mapping(map)
        }
        _ => yaml_serde::to_value(serde_json::json!({"_output_dir": output_dir}))
            .unwrap_or(yaml_serde::Value::Null),
    };
    benchmark_config.insert("deep_swe".to_string(), deep_swe);
    benchmark_config
}

#[cfg(test)]
fn attached_benchmark_config(config: &config::Config, bench_name: &str) -> yaml_serde::Value {
    let bench_cfg = config::attach_docker_config(
        config
            .benchmark
            .get(bench_name)
            .cloned()
            .unwrap_or(yaml_serde::Value::Null),
        &config.docker,
    );
    if config.sample_percent == 100 {
        bench_cfg
    } else {
        config::attach_sample_percent(bench_cfg, config.sample_percent)
    }
}

#[cfg(test)]
fn remove_resume_benchmark(model_data: &mut serde_json::Value, bench_name: &str) {
    let Some(model_object) = model_data.as_object_mut() else {
        return;
    };
    if let Some(benchmark_objects) = model_object
        .get_mut("benchmarks")
        .and_then(|value| value.as_object_mut())
    {
        benchmark_objects.remove(bench_name);
    }
    for field in ["benchmarks_completed", "benchmarks_failed"] {
        if let Some(values) = model_object
            .get_mut(field)
            .and_then(|value| value.as_array_mut())
        {
            values.retain(|value| value.as_str() != Some(bench_name));
        }
    }
}

#[cfg(test)]
fn retain_resume_selection(model_data: &mut serde_json::Value, selected: &HashSet<String>) {
    let Some(model_object) = model_data.as_object_mut() else {
        return;
    };
    for field in ["benchmarks_completed", "benchmarks_failed"] {
        if let Some(values) = model_object
            .get_mut(field)
            .and_then(|value| value.as_array_mut())
        {
            // Leave malformed non-string entries untouched so the strict JSON
            // loader can report them instead of silently filtering them away.
            if values.iter().all(serde_json::Value::is_string) {
                values.retain(|value| value.as_str().is_some_and(|name| selected.contains(name)));
            }
        }
    }
}

/// Invalidate saved resume entries whose model/benchmark identity no longer
/// matches this run. Files written before identity metadata was introduced are
/// treated as legacy and remain resumable.
#[cfg(test)]
fn invalidate_resume_for_run(
    existing_results: &mut serde_json::Value,
    config: &config::Config,
    benchmarks: &[String],
    output_dir: &str,
) -> Result<()> {
    // Validate before mutating for standalone callers. The run loop uses the
    // unchecked variant below and validates the owning loader afterwards, so
    // it does not deserialize every large result twice.
    load_resume_state(Some(&*existing_results))?;
    invalidate_resume_for_run_unchecked(existing_results, config, benchmarks, output_dir)
}

/// Apply identity invalidation without a second full deserialization pass.
/// Callers must subsequently validate/load the mutated document (the run loop
/// uses `load_resume_state_owned` for this purpose).
#[cfg(test)]
fn invalidate_resume_for_run_unchecked(
    existing_results: &mut serde_json::Value,
    config: &config::Config,
    benchmarks: &[String],
    output_dir: &str,
) -> Result<()> {
    let Some(models_value) = existing_results.get_mut("models") else {
        return Ok(());
    };
    let models = models_value
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("invalid results JSON: 'models' must be an object"))?;
    let selected: HashSet<String> = benchmarks.iter().cloned().collect();
    let context = runner::CheckpointContext::new(output_dir);
    let mut remove_models = Vec::new();

    for model in &config.models {
        let Some(model_data) = models.get_mut(&model.display_name) else {
            continue;
        };
        let has_resume_identity = model_data.get("resume_identity").is_some();
        if let Some(identity) = model_data.get("resume_identity").cloned() {
            let identity_object = identity.as_object().ok_or_else(|| {
                anyhow::anyhow!(
                    "invalid resume identity for model '{}': expected an object",
                    model.display_name
                )
            })?;
            let saved_model = identity_object
                .get("model")
                .and_then(|value| value.as_str())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "invalid resume identity for model '{}': missing model fingerprint",
                        model.display_name
                    )
                })?;
            let expected_model = runner::model_identity(model);
            if saved_model != expected_model.as_str() {
                eprintln!(
                    "Model '{}' command/configuration changed; invalidating its saved resume state",
                    model.display_name
                );
                remove_models.push(model.display_name.clone());
                continue;
            }
            let saved_benchmarks = identity_object
                .get("benchmarks")
                .and_then(|value| value.as_object())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "invalid resume identity for model '{}': missing benchmark fingerprints",
                        model.display_name
                    )
                })?;
            for bench_name in benchmarks {
                let bench_config = attached_benchmark_config(config, bench_name);
                let expected =
                    runner::benchmark_identity(model, bench_name, &bench_config, &context);
                let matches = saved_benchmarks
                    .get(bench_name)
                    .and_then(|value| value.as_str())
                    == Some(expected.as_str());
                if !matches {
                    eprintln!(
                        "Benchmark '{}' configuration/dataset scope changed for model '{}'; \
                         invalidating its saved result",
                        bench_name, model.display_name
                    );
                    remove_resume_benchmark(model_data, bench_name);
                }
            }
        }
        if !has_resume_identity && config.sample_percent != 100 {
            // Legacy results predate sampling identity. They may contain full
            // benchmark results, so never reuse them for a sampled run.
            for bench_name in &selected {
                remove_resume_benchmark(model_data, bench_name);
            }
        } else if !has_resume_identity && selected.contains("terminal_bench") {
            // Legacy files predate dataset-revision fingerprints. Re-run
            // TerminalBench once so an old `main` result cannot be reused
            // after TERMINAL_BENCH_COMMIT changes.
            remove_resume_benchmark(model_data, "terminal_bench");
        }
        retain_resume_selection(model_data, &selected);
    }
    for model_name in remove_models {
        models.remove(&model_name);
    }
    Ok(())
}

/// Precomputed resume fingerprints shared by every durable save. Building this
/// once avoids re-reading dataset files and re-hashing configurations after
/// every progress write.
#[derive(Default)]
struct ResumeIdentitySet {
    per_model: HashMap<String, serde_json::Value>,
}

impl ResumeIdentitySet {
    #[cfg(test)]
    fn new(config: &config::Config, benchmarks: &[String], output_dir: &str) -> Self {
        Self::new_with_benchmark_config(config, benchmarks, output_dir, &config.benchmark)
    }

    /// Build identities from the exact benchmark configuration used by the
    /// runner.  Minebench's injected artifact run ID is consequently present
    /// here too; `benchmark_identity` removes that run-scoped key so two
    /// invocations with different random artifact IDs still resume the same
    /// checkpoint.
    fn new_with_benchmark_config(
        config: &config::Config,
        benchmarks: &[String],
        output_dir: &str,
        benchmark_config: &HashMap<String, yaml_serde::Value>,
    ) -> Self {
        let benchmark_config = config::with_sample_percent(
            benchmark_config.clone(),
            benchmarks,
            config.sample_percent,
        )
        .expect("resume identity requires a valid sample_percent");
        let context = runner::CheckpointContext::new(output_dir);
        let mut per_model = HashMap::new();
        for model in &config.models {
            let mut benchmark_identities = serde_json::Map::new();
            for bench_name in benchmarks {
                let bench_config = config::attach_docker_config(
                    benchmark_config
                        .get(bench_name)
                        .cloned()
                        .unwrap_or(yaml_serde::Value::Null),
                    &config.docker,
                );
                benchmark_identities.insert(
                    bench_name.clone(),
                    serde_json::Value::String(runner::benchmark_identity(
                        model,
                        bench_name,
                        &bench_config,
                        &context,
                    )),
                );
            }
            per_model.insert(
                model.display_name.clone(),
                serde_json::json!({
                    "version": 1,
                    "model": runner::model_identity(model),
                    "output_dir": output_dir,
                    "benchmarks": benchmark_identities,
                }),
            );
        }
        Self { per_model }
    }
}

/// Preserve identities for loaded models omitted from the current config.
/// `ModelsView` otherwise serializes those models without `resume_identity`,
/// making a later re-add look like a legacy file and skip fingerprint checks.
fn preserve_omitted_resume_identities(identities: &mut ResumeIdentitySet, state: &ResumeState) {
    for (model_name, identity) in &state.resume_identities {
        identities
            .per_model
            .entry(model_name.clone())
            .or_insert_with(|| identity.clone());
    }
}

/// Remove selected benchmarks from legacy resume state when sampling is active.
fn invalidate_legacy_sampled_benchmarks(
    state: &mut ResumeState,
    model_name: &str,
    selected: &HashSet<String>,
) {
    if let Some(results) = state.all_models_results.get_mut(model_name) {
        for bench_name in selected {
            results.remove(bench_name.as_str());
        }
    }
    if let Some(completed) = state.completed_benchmarks_per_model.get_mut(model_name) {
        completed.retain(|benchmark| !selected.contains(benchmark));
    }
    if let Some(failed) = state.failed_benchmarks_per_model.get_mut(model_name) {
        failed.retain(|benchmark| !selected.contains(benchmark));
    }
}

/// Invalidate an already-deserialized resume state using precomputed expected
/// identities. This is the owning-run counterpart of the JSON invalidation
/// helper; it preserves the same model/benchmark removal and list semantics
/// without cloning or reparsing any `BenchmarkResult`.
fn invalidate_resume_state_for_run(
    state: &mut ResumeState,
    config: &config::Config,
    benchmarks: &[String],
    identities: &ResumeIdentitySet,
) -> Result<()> {
    let selected: HashSet<String> = benchmarks.iter().cloned().collect();
    let mut remove_models = Vec::new();

    for model in &config.models {
        let model_name = model.display_name.clone();
        let Some(saved_identity) = state.resume_identities.get(&model_name).cloned() else {
            // Legacy files have no identity metadata and remain resumable for
            // full runs. Sampled runs must re-execute selected benchmarks since
            // legacy results may contain the full workload. TerminalBench also
            // needs re-execution for its dataset-revision fingerprint.
            if config.sample_percent != 100 {
                invalidate_legacy_sampled_benchmarks(state, &model_name, &selected);
            }
            if selected.contains("terminal_bench") {
                if let Some(results) = state.all_models_results.get_mut(&model_name) {
                    results.remove("terminal_bench");
                }
                if let Some(completed) = state.completed_benchmarks_per_model.get_mut(&model_name) {
                    completed.retain(|benchmark| benchmark != "terminal_bench");
                }
                if let Some(failed) = state.failed_benchmarks_per_model.get_mut(&model_name) {
                    failed.retain(|benchmark| benchmark != "terminal_bench");
                }
            }
            if let Some(completed) = state.completed_benchmarks_per_model.get_mut(&model_name) {
                completed.retain(|benchmark| selected.contains(benchmark));
            }
            if let Some(failed) = state.failed_benchmarks_per_model.get_mut(&model_name) {
                failed.retain(|benchmark| selected.contains(benchmark));
            }
            continue;
        };
        let identity_object = saved_identity.as_object().ok_or_else(|| {
            anyhow::anyhow!("invalid resume identity for model '{model_name}': expected an object")
        })?;
        let saved_model = identity_object
            .get("model")
            .and_then(|value| value.as_str())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "invalid resume identity for model '{model_name}': missing model fingerprint"
                )
            })?;
        let expected_identity = identities.per_model.get(&model_name).ok_or_else(|| {
            anyhow::anyhow!("missing expected resume identity for model '{model_name}'")
        })?;
        let expected_model = expected_identity
            .get("model")
            .and_then(|value| value.as_str())
            .ok_or_else(|| anyhow::anyhow!("missing expected model fingerprint"))?;
        if saved_model != expected_model {
            eprintln!(
                "Model '{model_name}' command/configuration changed; invalidating its saved resume state"
            );
            remove_models.push(model_name);
            continue;
        }

        let saved_benchmarks = identity_object
            .get("benchmarks")
            .and_then(|value| value.as_object())
            .ok_or_else(|| {
                anyhow::anyhow!("invalid resume identity for model '{model_name}': missing benchmark fingerprints")
            })?;
        let expected_benchmarks = expected_identity
            .get("benchmarks")
            .and_then(|value| value.as_object())
            .ok_or_else(|| anyhow::anyhow!("missing expected benchmark fingerprints"))?;
        for bench_name in benchmarks {
            let matches = expected_benchmarks
                .get(bench_name)
                .and_then(|value| value.as_str())
                .is_some_and(|expected| {
                    saved_benchmarks
                        .get(bench_name)
                        .and_then(|value| value.as_str())
                        == Some(expected)
                });
            if !matches {
                eprintln!(
                    "Benchmark '{bench_name}' configuration/dataset scope changed for model '{model_name}'; \
                     invalidating its saved result"
                );
                if let Some(results) = state.all_models_results.get_mut(&model_name) {
                    results.remove(bench_name);
                }
                if let Some(completed) = state.completed_benchmarks_per_model.get_mut(&model_name) {
                    completed.retain(|saved| saved != bench_name);
                }
                if let Some(failed) = state.failed_benchmarks_per_model.get_mut(&model_name) {
                    failed.retain(|saved| saved != bench_name);
                }
            }
        }
        if let Some(completed) = state.completed_benchmarks_per_model.get_mut(&model_name) {
            completed.retain(|benchmark| selected.contains(benchmark));
        }
        if let Some(failed) = state.failed_benchmarks_per_model.get_mut(&model_name) {
            failed.retain(|benchmark| selected.contains(benchmark));
        }
    }

    for model_name in remove_models {
        state.all_models_results.remove(&model_name);
        state.completed_benchmarks_per_model.remove(&model_name);
        state.failed_benchmarks_per_model.remove(&model_name);
        state.resume_identities.remove(&model_name);
    }
    Ok(())
}

/// Attach precomputed identities to an already-built in-memory document.
#[cfg(test)]
fn attach_resume_identity_to_value(
    value: &mut serde_json::Value,
    identities: &ResumeIdentitySet,
) -> Result<()> {
    let models = value
        .get_mut("models")
        .and_then(|value| value.as_object_mut())
        .ok_or_else(|| anyhow::anyhow!("saved results JSON has no models object"))?;
    for (model_name, identity) in &identities.per_model {
        if let Some(model_data) = models.get_mut(model_name) {
            let model_object = model_data
                .as_object_mut()
                .ok_or_else(|| anyhow::anyhow!("saved model '{model_name}' is not an object"))?;
            model_object.insert("resume_identity".to_string(), identity.clone());
        }
    }
    Ok(())
}

/// Add the current run's identity to a standalone results file. The normal
/// run loop uses the in-memory/streaming writers below and never needs this
/// read-modify-write round trip.
#[cfg(test)]
fn attach_resume_identity(
    results_path: &str,
    config: &config::Config,
    benchmarks: &[String],
    output_dir: &str,
) -> Result<()> {
    let content = fs::read_to_string(results_path)?;
    let mut value: serde_json::Value = serde_json::from_str(&content)?;
    let _ = deserialize_models_results(&value)?;
    let identities = ResumeIdentitySet::new(config, benchmarks, output_dir);
    attach_resume_identity_to_value(&mut value, &identities)?;
    write_json_atomic(results_path, &value)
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
            self.global_sum += timings.iter().copied().sum::<std::time::Duration>();
            self.global_count += timings.len();
        }
    }

    /// Estimate the total remaining runtime for the current and future
    /// models/benchmarks, using the per-benchmark average where known, else the
    /// global overall average.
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
        if model_idx >= models.len() {
            return std::time::Duration::from_secs(0);
        }
        let mut remaining_est: std::time::Duration = std::time::Duration::from_secs(0);
        // Include the current model: its failed/unattempted benchmarks are still
        // remaining work, and future models follow it in the run.
        for remaining_model in &models[model_idx..] {
            let remaining_completed =
                completed_benchmarks_per_model.get(&remaining_model.display_name);
            for bench in benchmarks {
                if !remaining_completed.is_some_and(|completed| completed.contains(bench)) {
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
        /// Only show tasks for this benchmark (e.g. `mmlu_pro`).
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
        } => browse_results(
            &results,
            model.as_deref(),
            bench.as_deref(),
            wrong,
            start,
            limit,
            json,
        ),
    }
}

fn startup_failure_result(message: &str) -> BenchmarkResult {
    BenchmarkResult {
        scores: std::collections::BTreeMap::new(),
        breakdowns: std::collections::BTreeMap::new(),
        error_classification: std::collections::BTreeMap::new(),
        artifacts: vec![],
        diagnostics: vec![llm_benchmark_runner::shared::Diagnostic {
            level: "error".to_string(),
            message: message.to_string(),
        }],
        raw: serde_json::json!({"error": message}),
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

    println!("Loading config: {config_path}");
    let config = config::load_config(config_path)?;
    let configured_run_id = config
        .benchmark
        .get("minebench")
        .and_then(configured_minebench_run_id);
    let has_configured_run_id = configured_run_id.is_some();
    let run_id = configured_run_id.unwrap_or_else(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        format!("run-{}-{}", std::process::id(), nanos)
    });
    let run_benchmark_config = if has_configured_run_id {
        with_explicit_minebench_run_config(config.benchmark.clone(), &output_dir, &run_id)
    } else {
        with_minebench_run_config(config.benchmark.clone(), &output_dir, &run_id)
    };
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
    validate_model_display_names(&config.models)?;
    let benchmarks: Vec<String> = if config.benchmarks.is_empty() {
        // DeepSWE is explicitly opt-in. An empty list historically means all
        // registered benchmarks; do not accidentally launch its 113-task
        // Docker/Pier pipeline through that compatibility behavior.
        benchmarks::get_benchmark_names()
            .into_iter()
            .filter(|name| name != benchmarks::deep_swe::DEEP_SWE_REGISTRY_NAME)
            .collect()
    } else {
        config.benchmarks.clone()
    };
    let run_benchmark_config =
        with_deep_swe_output_config(run_benchmark_config, &output_dir, &benchmarks);
    let run_benchmark_config =
        config::with_sample_percent(run_benchmark_config, &benchmarks, config.sample_percent)?;

    let mut existing_results = if no_resume {
        runner::clear_checkpoints_in(std::path::Path::new(&output_dir));
        None
    } else {
        load_existing_results(&results_file)?
    };
    let checkpoint_context = runner::CheckpointContext::new(&output_dir);
    let mut resume_identities = ResumeIdentitySet::new_with_benchmark_config(
        &config,
        &benchmarks,
        &output_dir,
        &run_benchmark_config,
    );

    // Extract only the small post-execution state before consuming the resume
    // document. The owning loader moves each BenchmarkResult out of the JSON;
    // the original multi-megabyte Value is then released before model execution.
    let saved_kld_pairwise = existing_results
        .as_ref()
        .and_then(|results| results.get("kld_pairwise"))
        .cloned();
    let mut s = load_resume_state_owned(existing_results.take())?;
    drop(existing_results);
    // Validate first (the owning loader above), then invalidate the owned state
    // using the precomputed identities. This preserves malformed-result errors
    // without a second full JSON deserialization pass.
    invalidate_resume_state_for_run(&mut s, &config, &benchmarks, &resume_identities)?;
    preserve_omitted_resume_identities(&mut resume_identities, &s);
    let mut kld_pairwise = saved_kld_pairwise
        .as_ref()
        .and_then(|saved| saved.as_object())
        .cloned()
        .unwrap_or_default();
    let mut saved_post_execute_results = saved_kld_pairwise
        .as_ref()
        .and_then(crate::benchmarks::kld::saved_kld_result)
        .map(|result| HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), result)]))
        .unwrap_or_default();
    // Identity invalidation removes changed models and changed dataset
    // scopes.  Drop saved KLD pairs for models whose KLD result did not
    // survive, and rebuild both the pair map and its saved post-execute view.
    let valid_kld_models: HashSet<String> = s
        .all_models_results
        .iter()
        .filter(|(_, results)| results.contains_key(benchmarks::BENCHMARK_KLD))
        .map(|(name, _)| name.clone())
        .collect();
    crate::benchmarks::kld::retain_saved_pairs_for_models(&mut kld_pairwise, &valid_kld_models);
    if kld_pairwise.is_empty() {
        saved_post_execute_results.remove(benchmarks::BENCHMARK_KLD);
    } else if let Some(result) =
        crate::benchmarks::kld::saved_kld_result(&serde_json::Value::Object(kld_pairwise.clone()))
    {
        saved_post_execute_results.insert(benchmarks::BENCHMARK_KLD.to_string(), result);
    }

    // Build completed and failed benchmark tracking per model from any saved run.
    let (
        mut completed_benchmarks_per_model,
        mut failed_benchmarks_per_model,
        mut all_models_results,
    ) = (
        s.completed_benchmarks_per_model,
        s.failed_benchmarks_per_model,
        s.all_models_results,
    );

    // A completed ID without its corresponding result is not a valid resume
    // entry. Retry it instead of skipping a model with missing scores.
    for (model_name, completed) in &mut completed_benchmarks_per_model {
        let before = completed.len();
        if let Some(results) = all_models_results.get(model_name) {
            completed.retain(|benchmark| results.contains_key(benchmark));
        } else {
            completed.clear();
        }
        if completed.len() != before {
            eprintln!(
                "Warning: model '{model_name}' has completed benchmark IDs without saved results; \
                 those benchmarks will be retried"
            );
        }
    }

    // Running-sum accumulator for O(1) ETA each model iteration.
    let mut timings = TimingAccumulator::new();

    println!("Benchmarks: {}", benchmarks.join(", "));

    // Pre-execute
    for bench_name in &benchmarks {
        let bench_cfg = config::attach_docker_config(
            run_benchmark_config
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
            eprintln!("Error: pre-execute for benchmark '{bench_name}' failed: {e}");
            return Err(anyhow::anyhow!(
                "pre-execute for benchmark '{bench_name}' failed: {e}"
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
        // A model-end write is still needed when callbacks deferred deltas;
        // if the last callback already wrote, it is skipped. Final report
        // persistence writes the merged document once at run end.
        // The Ctrl-C handler does not persist (it stops the model process and
        // exits), so an interrupted run keeps whatever the last write saved.
        // Tradeoff: tasks completed after the last throttled write may be
        // re-run on resume. For benchmarks with per-task JSONL checkpoints
        // (runner::append_checkpoint), only the tasks since the last checkpoint
        // append are actually lost, so the practical re-run cost is small.
        let mut persist_throttle = PersistThrottle::new();
        let mut persistence_dirty = false;
        let mut persist_progress = |partial: HashMap<String, BenchmarkResult>,
                                    successful: &[String],
                                    failed: &[String],
                                    tasks_completed: u64|
         -> Result<HashMap<String, BenchmarkResult>> {
            // Move each delta into the run-wide map on every callback, even when
            // the disk write is throttled. Returning an empty map tells the
            // runner not to retain a second copy of these results.
            all_models_results
                .entry(model.display_name.clone())
                .or_default()
                .extend(partial);
            completed_benchmarks_per_model.insert(model.display_name.clone(), successful.to_vec());
            failed_benchmarks_per_model.insert(model.display_name.clone(), failed.to_vec());
            persistence_dirty = true;
            if persist_throttle.should_write() {
                save_results_with_identity(
                    &all_models_results,
                    &completed_benchmarks_per_model,
                    &failed_benchmarks_per_model,
                    &kld_pairwise,
                    &resume_identities,
                    &results_file,
                )?;
                persist_throttle.mark_written();
                persistence_dirty = false;
            } else {
                persist_throttle.add_tasks(tasks_completed);
            }
            Ok(HashMap::new())
        };

        let run_output = runner::run_model_with_context_owned(
            model,
            &benchmarks_to_run,
            &run_benchmark_config,
            &config.docker,
            &model_completed_benchmarks,
            no_resume,
            config.max_concurrency,
            live,
            &mut persist_progress,
            &checkpoint_context,
        );
        let (new_successful, new_failed, per_bench_timings) = match run_output {
            Ok((_, successful, failed, timings)) => (successful, failed, timings),
            Err(error) if runner::is_model_startup_error(&error) => {
                eprintln!(
                    "  ERROR: model '{}' startup failed: {error:#}",
                    model.display_name
                );
                let message = format!("model startup failed: {error:#}");
                let mut failed = model_failed_benchmarks.clone();
                let mut delta = HashMap::new();
                for bench_name in &benchmarks_to_run {
                    if !failed.contains(bench_name) {
                        failed.push(bench_name.clone());
                    }
                    delta.insert(bench_name.clone(), startup_failure_result(&message));
                }
                // Startup failures are model-local: persist an error result
                // for every benchmark that could not run, then let the outer
                // loop proceed to the next model.
                persist_progress(delta, &model_completed_benchmarks, &failed, 0)?;
                (model_completed_benchmarks.clone(), failed, HashMap::new())
            }
            Err(error) => return Err(error),
        };
        // Merge per-model timings into running-sum accumulator.
        timings.merge(per_bench_timings);

        // The owned callback has already merged every result. The returned
        // successful list also contains the resumed completed benchmarks, so it
        // can be installed directly without another list clone/merge pass.
        completed_benchmarks_per_model.insert(model.display_name.clone(), new_successful);
        failed_benchmarks_per_model.insert(model.display_name.clone(), new_failed);

        // Compute ETA only after updating this model's completed/failed state.
        // TimingAccumulator includes the current model's unfinished benchmarks
        // as well as all future models.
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

        // If the last progress callback already wrote the complete state, the
        // model-end write is redundant. Otherwise flush the deferred deltas.
        if persistence_dirty {
            save_results_with_identity(
                &all_models_results,
                &completed_benchmarks_per_model,
                &failed_benchmarks_per_model,
                &kld_pairwise,
                &resume_identities,
                &results_file,
            )?;
        }
    }

    // Total runtime for the entire run
    let total_runtime = run_start.elapsed();
    let runtime_str = utils::format_duration(total_runtime);
    println!("\nTotal runtime: {runtime_str}");

    // Post-execute for each benchmark (collects KLD pairwise + post results).
    // The original resume JSON was released after deserialization; only the
    // extracted KLD/post-execution state is needed here.
    let (kld_pairwise, post_execute_results) = run_post_execute_with_saved(
        &benchmarks,
        &mut all_models_results,
        SavedRunResults {
            kld_pairwise,
            post_execute_results: saved_post_execute_results,
        },
    );

    // Strip per-task logprobs from KLD results now that KL has been computed,
    // to avoid bloating the persisted JSON with large logprob arrays.
    for model_results in all_models_results.values_mut() {
        if let Some(kld_result) = model_results.get_mut(benchmarks::BENCHMARK_KLD) {
            crate::benchmarks::kld::strip_logprobs(kld_result);
        }
    }

    // Build the final document in memory, merge report-enriched raw results into
    // it, and write it once. Report generation reuses the same converted input
    // for comparisons instead of reading results.json back from disk.
    let output_path = Path::new(&output_dir);
    let final_results = build_final_results_document(
        &all_models_results,
        &completed_benchmarks_per_model,
        &failed_benchmarks_per_model,
        &kld_pairwise,
        &resume_identities,
    )?;
    let input = report::build_report_input_with_output_dir(
        &all_models_results,
        &post_execute_results,
        Some(output_path),
    );
    // The converted input owns everything the renderers need; release the
    // source result trees before rendering and comparison filtering.
    drop(post_execute_results);
    drop(all_models_results);
    generate_reports_from_input(
        input,
        output_path,
        &config.comparisons,
        final_results,
        &results_file,
    )?;
    println!("\nBenchmark complete.");
    Ok(())
}

fn restore_post_execute_results(
    all_models_results: &mut HashMap<String, HashMap<String, BenchmarkResult>>,
    bench_name: &str,
    model_results: HashMap<String, BenchmarkResult>,
) {
    for (model_name, result) in model_results {
        all_models_results
            .entry(model_name)
            .or_default()
            .insert(bench_name.to_string(), result);
    }
}

/// Move results out for the duration of a post-execute hook and restore them on
/// every exit path (including unwinding). The benchmark trait requires an
/// owned map, but moving the values avoids a deep clone of every raw payload.
struct PostExecuteRestore<'a> {
    all_models_results: &'a mut HashMap<String, HashMap<String, BenchmarkResult>>,
    bench_name: String,
    model_results: HashMap<String, BenchmarkResult>,
}

impl Drop for PostExecuteRestore<'_> {
    fn drop(&mut self) {
        restore_post_execute_results(
            self.all_models_results,
            &self.bench_name,
            std::mem::take(&mut self.model_results),
        );
    }
}

/// Run post-execution with state extracted from the old resume document. The
/// original JSON is not needed here and may already have been dropped.
fn run_post_execute_with_saved(
    benchmarks: &[String],
    all_models_results: &mut HashMap<String, HashMap<String, BenchmarkResult>>,
    saved: SavedRunResults,
) -> (
    serde_json::Map<String, serde_json::Value>,
    HashMap<String, BenchmarkResult>,
) {
    println!("\nPost-execution phase:");
    let SavedRunResults {
        mut kld_pairwise,
        mut post_execute_results,
    } = saved;
    for bench_name in benchmarks {
        // Move each result out of the run-wide map. Names are the only data
        // cloned for the temporary hook input.
        let mut model_results = HashMap::new();
        for (model_name, bench_results) in all_models_results.iter_mut() {
            if let Some(result) = bench_results.remove(bench_name) {
                model_results.insert(model_name.clone(), result);
            }
        }
        if model_results.is_empty() {
            eprintln!(
                "Warning: No model results for benchmark {bench_name}, skipping post_execute"
            );
            continue;
        }

        let has_fresh_kld = model_results
            .values()
            .any(crate::benchmarks::kld::result_has_fresh_logprobs);
        let reuse_saved_kld =
            bench_name == benchmarks::BENCHMARK_KLD && !kld_pairwise.is_empty() && !has_fresh_kld;
        // A mixed resume has valid saved pairs and at least one fresh or
        // partial result.  Complete fresh pairs replace saved rows; partial
        // or stripped pairs retain the saved aggregate.
        let merge_saved_kld =
            bench_name == benchmarks::BENCHMARK_KLD && !kld_pairwise.is_empty() && has_fresh_kld;
        if reuse_saved_kld {
            restore_post_execute_results(all_models_results, bench_name, model_results);
            continue;
        }

        let restore = PostExecuteRestore {
            all_models_results,
            bench_name: bench_name.clone(),
            model_results,
        };
        let post_result = benchmarks::post_execute_benchmark(bench_name, &restore.model_results)
            .map(|post_result| {
                if merge_saved_kld {
                    crate::benchmarks::kld::merge_saved_kld_result(
                        &kld_pairwise,
                        &post_result,
                        &restore.model_results,
                    )
                } else {
                    post_result
                }
            });
        // Restore before processing the aggregate so every subsequent benchmark
        // sees the complete run-wide map.
        drop(restore);

        match post_result {
            Ok(post_result) => {
                if bench_name == benchmarks::BENCHMARK_KLD {
                    kld_pairwise.clear();
                    // Extract the canonical raw aggregate, not the whole
                    // BenchmarkResult wrapper.
                    if let Some(map) = crate::benchmarks::kld::kld_pairwise_raw(&post_result.raw) {
                        kld_pairwise.extend(map);
                    }
                }
                // Default hooks return BenchmarkResult::empty(). Do not retain
                // those entries; KLD and Minebench keep their sentinel entries
                // because report generation uses them explicitly.
                if !post_result.is_empty()
                    || bench_name == benchmarks::BENCHMARK_KLD
                    || bench_name == "minebench"
                {
                    post_execute_results.insert(bench_name.clone(), post_result);
                }
            }
            Err(e) => {
                eprintln!("Warning: post-execute {bench_name} failed: {e}");
            }
        }
    }
    (kld_pairwise, post_execute_results)
}

/// Compatibility/test wrapper for callers that still have the original JSON.
#[cfg(test)]
fn run_post_execute(
    benchmarks: &[String],
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    saved_results: Option<&serde_json::Value>,
) -> (
    serde_json::Map<String, serde_json::Value>,
    HashMap<String, BenchmarkResult>,
) {
    // Test compatibility wrapper: production uses the owning variant above so
    // it can move results out without cloning their raw payloads.
    let mut owned = all_models_results.clone();
    run_post_execute_with_saved(benchmarks, &mut owned, saved_run_results(saved_results))
}

/// Create the results output directory. On Unix, a directory we create is
/// restricted to the owning user (0700) so results (results.json carries
/// model outputs and diagnostics) are not world-readable; files inside keep
/// their default 0644 and are already unlistable via the directory mode.
/// Pre-existing directories (e.g. shared temp roots) are left as-is.
fn ensure_results_dir(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    let newly_created = !path.exists();
    fs::create_dir_all(path)?;
    #[cfg(unix)]
    if newly_created {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path)?.permissions();
        perms.set_mode(0o700);
        fs::set_permissions(path, perms)?;
    }
    Ok(())
}

/// Write the final results JSON (models + `kld_pairwise`) atomically to `RESULTS_FILE`.
///
/// The borrowing results view keeps `benchmarks_completed` and
/// `benchmarks_failed` in sync with progress saves. This final save overwrites
/// the mid-run file, so it must preserve resume state or completed benchmarks
/// would be re-run on the next launch.
#[cfg(test)]
fn save_final_results(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    completed_per_model: &HashMap<String, Vec<String>>,
    failed_per_model: &HashMap<String, Vec<String>>,
    kld_pairwise: &serde_json::Map<String, serde_json::Value>,
    path: &str,
) -> Result<()> {
    let view = ResultsView {
        all_models_results,
        completed_per_model,
        failed_per_model,
        kld_pairwise: Some(kld_pairwise),
        identities: None,
    };
    write_json_atomic(path, &view)
}

/// Keep a successful response summary readable without slicing through a
/// UTF-8 codepoint. The limit is expressed in characters, while the ellipsis
/// brings the final snippet to at most 50 characters.
fn truncate_response_for_summary(response: &str) -> String {
    const MAX_CHARS: usize = 50;
    const PREFIX_CHARS: usize = 47;
    if response.chars().count() <= MAX_CHARS {
        return response.to_string();
    }
    let mut snippet: String = response.chars().take(PREFIX_CHARS).collect();
    snippet.push_str("...");
    snippet
}

fn test_models(config_path: &str) -> Result<()> {
    // Ctrl-C handling: ModelProcessGuard sets CURRENT_MODEL_PID, which the
    // global signal handler (installed in main) uses to stop the model process
    // gracefully. The guard's Drop impl also cleans up on normal exit.

    println!("Loading config: {config_path}");
    let config = config::load_config(config_path)?;
    if config.models.is_empty() {
        return Err(anyhow::anyhow!("No models defined in config"));
    }
    validate_model_display_names(&config.models)?;

    let mut results: Vec<(String, bool, String)> = Vec::new(); // name, success, message

    for model in &config.models {
        println!("\n  Testing model: {} ...", model.display_name);
        let process = match runner::start_model(&model.cmd) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("  FAIL: Failed to start model: {e}");
                results.push((
                    model.display_name.clone(),
                    false,
                    format!("start error: {e}"),
                ));
                continue;
            }
        };

        let mut process_guard = runner::ModelProcessGuard::new(process, model.cmd_stop.clone());

        let client = match client::Client::new(&model.proxy) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("  FAIL: Failed to create client: {e}");
                results.push((
                    model.display_name.clone(),
                    false,
                    format!("client error: {e}"),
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
                println!("  Prompt: {test_prompt}");
                println!("  Response: {response}");
                println!(
                    "  Tokens: output={}, thinking={}",
                    output_tokens.map_or_else(|| "–".to_string(), |v| v.to_string()),
                    thinking_tokens.map_or_else(|| "–".to_string(), |v| v.to_string())
                );
                println!("  SUCCESS");
                results.push((model.display_name.clone(), true, response.clone()));
            }
            Err(e) => {
                eprintln!("  FAIL: Chat completion failed: {e}");
                results.push((
                    model.display_name.clone(),
                    false,
                    format!("chat error: {e}"),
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
            let truncated_msg = truncate_response_for_summary(msg);
            println!("  [PASS] {name} - {truncated_msg}");
        } else {
            println!("  [FAIL] {name} - {msg}");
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
    let results: serde_json::Value = serde_json::from_str(&content)
        .map_err(|error| anyhow::anyhow!("invalid results JSON in '{path}': {error}"))?;
    Ok(Some(results))
}

/// Deserialize all per-model benchmark results from a results JSON value.
///
/// Navigates `models.<model_name>.benchmarks.<bench_name>` and deserializes
/// every entry into a `BenchmarkResult`. A malformed entry is returned as an
/// error instead of being silently omitted from reports or resume state.
fn deserialize_models_results(
    results_json: &serde_json::Value,
) -> Result<HashMap<String, HashMap<String, BenchmarkResult>>> {
    let Some(models_value) = results_json.get("models") else {
        return Ok(HashMap::new());
    };
    let models = models_value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("invalid results JSON: 'models' must be an object"))?;
    let mut all_results = HashMap::new();
    for (model_name, model_data) in models {
        let model_object = model_data.as_object().ok_or_else(|| {
            anyhow::anyhow!("invalid results JSON: model '{model_name}' must be an object")
        })?;
        if !model_object.contains_key("benchmarks") {
            continue;
        }
        let bench_results = deserialize_model_benchmarks(model_name, model_data)?;
        all_results.insert(model_name.clone(), bench_results);
    }
    Ok(all_results)
}

/// Build the per-model JSON object shared by both result writers.
///
/// Centralizing this keeps `save_results` (mid-run) and `save_final_results`
/// (end-of-run) in sync — the final save overwrites the mid-run file, so a
/// divergence here would silently drop `benchmarks_completed`/`benchmarks_failed`
/// and break resume.
#[cfg(test)]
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

/// Borrowing views let progress saves serialize results directly from the
/// in-memory maps. They avoid building a second `serde_json::Value` tree for
/// every model and benchmark on every throttled write.
struct ResultsView<'a> {
    all_models_results: &'a HashMap<String, HashMap<String, BenchmarkResult>>,
    completed_per_model: &'a HashMap<String, Vec<String>>,
    failed_per_model: &'a HashMap<String, Vec<String>>,
    kld_pairwise: Option<&'a serde_json::Map<String, serde_json::Value>>,
    identities: Option<&'a ResumeIdentitySet>,
}

struct ModelsView<'a> {
    all_models_results: &'a HashMap<String, HashMap<String, BenchmarkResult>>,
    completed_per_model: &'a HashMap<String, Vec<String>>,
    failed_per_model: &'a HashMap<String, Vec<String>>,
    identities: Option<&'a ResumeIdentitySet>,
}

struct ModelView<'a> {
    bench_results: &'a HashMap<String, BenchmarkResult>,
    completed: &'a [String],
    failed: &'a [String],
    identity: Option<&'a serde_json::Value>,
}

struct BenchmarksView<'a> {
    bench_results: &'a HashMap<String, BenchmarkResult>,
}

impl Serialize for BenchmarksView<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.bench_results.len()))?;
        let mut entries: Vec<_> = self.bench_results.iter().collect();
        entries.sort_by_key(|(left, _)| *left);
        for (bench_name, result) in entries {
            map.serialize_entry(bench_name, result)?;
        }
        map.end()
    }
}

impl Serialize for ModelView<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let identity_len = usize::from(self.identity.is_some());
        let mut map = serializer.serialize_map(Some(3 + identity_len))?;
        map.serialize_entry(
            "benchmarks",
            &BenchmarksView {
                bench_results: self.bench_results,
            },
        )?;
        map.serialize_entry("benchmarks_completed", self.completed)?;
        map.serialize_entry("benchmarks_failed", self.failed)?;
        if let Some(identity) = self.identity {
            map.serialize_entry("resume_identity", identity)?;
        }
        map.end()
    }
}

impl Serialize for ModelsView<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.all_models_results.len()))?;
        let mut entries: Vec<_> = self.all_models_results.iter().collect();
        entries.sort_by_key(|(left, _)| *left);
        for (model_name, bench_results) in entries {
            let completed = self
                .completed_per_model
                .get(model_name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let failed = self
                .failed_per_model
                .get(model_name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let identity = self
                .identities
                .and_then(|identities| identities.per_model.get(model_name));
            map.serialize_entry(
                model_name,
                &ModelView {
                    bench_results,
                    completed,
                    failed,
                    identity,
                },
            )?;
        }
        map.end()
    }
}

impl Serialize for ResultsView<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map =
            serializer.serialize_map(Some(if self.kld_pairwise.is_some() { 2 } else { 1 }))?;
        map.serialize_entry(
            "models",
            &ModelsView {
                all_models_results: self.all_models_results,
                completed_per_model: self.completed_per_model,
                failed_per_model: self.failed_per_model,
                identities: self.identities,
            },
        )?;
        if let Some(kld_pairwise) = self.kld_pairwise {
            map.serialize_entry("kld_pairwise", kld_pairwise)?;
        }
        map.end()
    }
}

/// Serialize directly to a temporary file and atomically rename it. In
/// particular, this avoids allocating a second pretty-printed String for the
/// complete results document on every progress save.
fn write_json_atomic<T>(path: &str, value: &T) -> Result<()>
where
    T: Serialize + ?Sized,
{
    if let Some(parent) = Path::new(path).parent() {
        ensure_results_dir(parent)?;
    }
    let tmp_path = PathBuf::from(format!("{path}.tmp"));
    let file = fs::File::create(&tmp_path)?;
    let mut writer = std::io::BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, value)?;
    writer.flush()?;
    drop(writer);
    fs::rename(tmp_path, path)?;
    Ok(())
}

fn build_final_results_document(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    completed_per_model: &HashMap<String, Vec<String>>,
    failed_per_model: &HashMap<String, Vec<String>>,
    kld_pairwise: &serde_json::Map<String, serde_json::Value>,
    identities: &ResumeIdentitySet,
) -> Result<serde_json::Value> {
    let view = ResultsView {
        all_models_results,
        completed_per_model,
        failed_per_model,
        kld_pairwise: Some(kld_pairwise),
        identities: Some(identities),
    };
    Ok(serde_json::to_value(view)?)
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
        .map_err(|e| anyhow::anyhow!("Could not read results file '{results_path}': {e}"))?;
    let results_json: serde_json::Value = serde_json::from_str(&content)
        .map_err(|e| anyhow::anyhow!("Invalid JSON in '{results_path}': {e}"))?;
    // Validate nested BenchmarkResult entries instead of silently skipping
    // malformed model/benchmark objects while collecting tasks.
    let _ = deserialize_models_results(&results_json)?;

    let models = match results_json.get("models") {
        Some(m) if m.is_object() => m.as_object().unwrap(),
        _ => {
            return Err(anyhow::anyhow!(
                "No 'models' object in results file. Has a run completed?"
            ));
        }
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
                if wrong_only
                    && task.get("passed").and_then(serde_json::Value::as_bool) == Some(true)
                {
                    continue;
                }
                collected.push((model_name.as_str(), bench_name.as_str(), task));
            }
        }
    }

    let total_matching = collected.len();
    if total_matching == 0 {
        println!(
            "No tasks matched (model={model_filter:?}, bench={bench_filter:?}, wrong_only={wrong_only})."
        );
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
    println!("{total_matching} matching task(s) (start={start}, limit={limit_desc}).\n");

    for (offset, (model_name, bench_name, task)) in
        collected.iter().enumerate().skip(start).take(to_show)
    {
        let task_id = task.get("task_id").and_then(|v| v.as_str()).unwrap_or("?");
        let passed = task
            .get("passed")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let score = task
            .get("score")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let verdict = if passed { "PASSED" } else { "FAILED" };
        let cats: Vec<String> = task
            .get("categories")
            .and_then(|c| c.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let cat_str = if cats.is_empty() {
            String::new()
        } else {
            format!(" [{}]", cats.join(", "))
        };

        println!(
            "──── [{bench_name}] {model_name}/{task_id}  {verdict}  score={score:.2}{cat_str}  (#{offset})"
        );

        if as_json {
            let null = serde_json::Value::Null;
            let meta = task.get("metadata").unwrap_or(&null);
            println!(
                "  {}",
                serde_json::to_string_pretty(meta).unwrap_or_else(|_| "null".into())
            );
            continue;
        }

        let null = serde_json::Value::Null;
        let meta = task.get("metadata").unwrap_or(&null);
        // MCQ knowledge benchmarks: question / expected / predicted.
        if let Some(q) = meta.get("question").and_then(|v| v.as_str()) {
            println!("  Question : {q}");
        } else if let Some(inst) = meta.get("instruction_results") {
            // IFEval: show how many instructions were followed plus their results.
            let followed = meta
                .get("instruction_followed")
                .and_then(serde_json::Value::as_u64);
            let total_inst = meta
                .get("instruction_total")
                .and_then(serde_json::Value::as_u64);
            if let (Some(f), Some(t)) = (followed, total_inst) {
                println!("  Instructions: {f}/{t} followed");
            }
            println!("  Results    : {inst}");
        } else if let Some(resp) = meta.get("response").and_then(|v| v.as_str()) {
            // carwash: show the raw response.
            println!("  Response   : {resp}");
        }

        if let Some(expected) = meta.get("expected").and_then(|v| v.as_str()) {
            let text = meta
                .get("expected_text")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if text.is_empty() {
                println!("  Expected : {expected}");
            } else {
                println!("  Expected : {expected} ({text})");
            }
        }
        if let Some(predicted) = meta.get("predicted").and_then(|v| v.as_str()) {
            let mark = if predicted.is_empty() { "(none)" } else { "" };
            let text = meta
                .get("predicted_text")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if text.is_empty() {
                println!("  Predicted: {predicted}{mark}");
            } else {
                println!("  Predicted: {predicted} {mark} ({text})");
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
            println!("  Tail     : …{tail}");
        }
        let extra: Vec<String> = meta
            .as_object()
            .map(|o| {
                o.iter()
                    .filter(|(k, _)| !surfaced.contains(&k.as_str()))
                    .map(|(k, v)| format!("{k}: {v}"))
                    .collect()
            })
            .unwrap_or_default();
        if !extra.is_empty() {
            println!("  Extra      : {}", extra.join("  "));
        }
    }

    if to_show < total_matching {
        println!(
            "\n… {} more task(s) not shown. Use --start {} to continue.",
            total_matching - to_show,
            start + to_show
        );
    }

    Ok(())
}

/// Merge one model's partial in-run state into the resume bookkeeping and
/// persist it to `path`, so a run interrupted mid-model records the benchmarks
/// completed so far and the next resume skips them instead of re-running.
///
/// `successful` is the model's FULL completed list (`run_model` seeds it from
/// previously-completed benchmarks); `failed` is this run's failures.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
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
    save_results(
        all_models_results,
        completed_per_model,
        failed_per_model,
        path,
    )
}

#[cfg(test)]
fn save_results(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    completed_per_model: &HashMap<String, Vec<String>>,
    failed_per_model: &HashMap<String, Vec<String>>,
    path: &str,
) -> Result<()> {
    // Standalone compatibility writer: retain any existing KLD aggregate while
    // streaming the current models. The run loop uses the stateful writer below
    // and therefore does not perform this read-back.
    let saved_kld_pairwise = fs::read_to_string(path)
        .ok()
        .and_then(|content| serde_json::from_str::<serde_json::Value>(&content).ok())
        .and_then(|saved| {
            saved
                .get("kld_pairwise")
                .and_then(|value| value.as_object())
                .cloned()
        });
    let view = ResultsView {
        all_models_results,
        completed_per_model,
        failed_per_model,
        kld_pairwise: saved_kld_pairwise.as_ref(),
        identities: None,
    };
    write_json_atomic(path, &view)
}

/// Durable progress write with resume identities and KLD state supplied by the
/// run loop. No JSON is read back and no intermediate model/result Values are
/// allocated; serialization borrows the live result maps directly.
fn save_results_with_identity(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    completed_per_model: &HashMap<String, Vec<String>>,
    failed_per_model: &HashMap<String, Vec<String>>,
    kld_pairwise: &serde_json::Map<String, serde_json::Value>,
    identities: &ResumeIdentitySet,
    path: &str,
) -> Result<()> {
    let view = ResultsView {
        all_models_results,
        completed_per_model,
        failed_per_model,
        kld_pairwise: Some(kld_pairwise),
        identities: Some(identities),
    };
    write_json_atomic(path, &view)
}

/// Merge the report's raw model results into the already-owned final document.
/// Values are moved out of `raw_results`; resume metadata, identities, and the
/// top-level KLD matrix remain untouched.
fn merge_raw_results_into_document(
    document: &mut serde_json::Value,
    raw_results: serde_json::Value,
) -> Result<()> {
    let serde_json::Value::Object(mut raw_root) = raw_results else {
        return Ok(());
    };
    let Some(models_value) = raw_root.remove("models") else {
        return Ok(());
    };
    let serde_json::Value::Object(raw_models) = models_value else {
        return Ok(());
    };
    let root = document.as_object_mut().ok_or_else(|| {
        anyhow::anyhow!("results document is not a JSON object; cannot merge raw results")
    })?;
    let models = root
        .entry("models".to_string())
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("results document models field is not an object"))?;

    for (model_name, model_value) in raw_models {
        let serde_json::Value::Object(mut raw_model) = model_value else {
            continue;
        };
        let Some(incoming_benchmarks) = raw_model.remove("benchmarks") else {
            continue;
        };
        let existing_model = models
            .entry(model_name)
            .or_insert_with(|| serde_json::json!({}));
        let existing_object = existing_model.as_object_mut().ok_or_else(|| {
            anyhow::anyhow!("existing model entry is not an object; cannot merge results")
        })?;
        let existing_benchmarks = existing_object
            .entry("benchmarks".to_string())
            .or_insert_with(|| serde_json::json!({}));
        match incoming_benchmarks {
            serde_json::Value::Object(incoming) => {
                if let Some(existing) = existing_benchmarks.as_object_mut() {
                    for (bench_name, value) in incoming {
                        existing.insert(bench_name, value);
                    }
                } else {
                    *existing_benchmarks = serde_json::Value::Object(incoming);
                }
            }
            other => *existing_benchmarks = other,
        }
    }
    Ok(())
}

/// Render reports from one converted `ReportInput`, then reuse that input for
/// comparisons. `raw_results` is persistence-only (the renderers do not read
/// it), so clear it after the main JSON write. This prevents every comparison
/// from cloning the complete raw result document.
fn generate_reports_from_input(
    mut input: ReportInput,
    output_dir: &Path,
    comparisons: &[config::Comparison],
    mut results_document: serde_json::Value,
    results_path: &str,
) -> Result<()> {
    fs::create_dir_all(output_dir)?;
    let context = ReportContext { input: &input };
    let html = HtmlReportGenerator.generate(&context)?;
    fs::write(output_dir.join("benchmark_report.html"), html)?;
    println!("HTML report: benchmark_report.html");

    let markdown = MarkdownReportGenerator.generate(&context)?;
    fs::write(output_dir.join("benchmark_report.md"), markdown)?;
    println!("Markdown report: benchmark_report.md");

    let raw_results = std::mem::replace(&mut input.raw_results, serde_json::Value::Null);
    merge_raw_results_into_document(&mut results_document, raw_results)?;
    write_json_atomic(results_path, &results_document)?;
    println!("Raw results: results.json");

    // The main report and results.json have already consumed the full raw
    // payload. `raw_results` is now Null; comparison renderers only need the
    // converted tests.
    for (idx, comparison) in comparisons.iter().enumerate() {
        if comparison.models.is_empty() {
            continue;
        }
        let filename = utils::comparison_filename(&comparison.title, idx);
        report::generate_comparison_report(&input, output_dir, &filename, comparison)?;
    }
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
    let mut all_models_results = deserialize_models_results(&results_json)?;
    report::rebase_minebench_artifact_paths(
        &mut all_models_results,
        Path::new(results_path),
        output_path,
    );

    let post_execute_results = crate::benchmarks::kld::saved_post_execute_results(&results_json);
    let input = report::build_report_input_with_output_dir(
        &all_models_results,
        &post_execute_results,
        Some(output_path),
    );
    drop(post_execute_results);
    drop(all_models_results);
    let raw_results_path = output_path.join("results.json");
    generate_reports_from_input(
        input,
        output_path,
        &comparisons,
        results_json,
        &raw_results_path.to_string_lossy(),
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

    let mut all_models_results = deserialize_models_results(&results_json)?;
    report::rebase_minebench_artifact_paths(
        &mut all_models_results,
        Path::new(results_path),
        output_path,
    );

    let post_execute_results = crate::benchmarks::kld::saved_post_execute_results(&results_json);

    // Build the report input once and reuse it for all comparison reports (P4.1).
    // Comparison renderers do not consume raw_results; clearing the full payload
    // avoids cloning it again inside every comparison filter.
    let mut input = report::build_report_input_with_output_dir(
        &all_models_results,
        &post_execute_results,
        Some(output_path),
    );
    drop(post_execute_results);
    drop(all_models_results);
    input.raw_results = serde_json::Value::Null;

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

    // The benchmark registry contains stateful singletons. Serialize the
    // end-to-end run tests that re-arm them.
    static RUN_BENCHMARKS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn response_summary_truncation_is_utf8_safe() {
        let prefix = "a".repeat(46);
        let response = format!("{}é{}", prefix, "b".repeat(10));
        let snippet = truncate_response_for_summary(&response);
        assert!(snippet.starts_with(&format!("{prefix}é")));
        assert!(snippet.ends_with("..."));
        assert_eq!(snippet.chars().count(), 50);

        let short = "short é response";
        assert_eq!(truncate_response_for_summary(short), short);
    }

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
        let st = load_resume_state(Some(&json)).unwrap();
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
        let st = load_resume_state(None).unwrap();
        assert!(st.completed_benchmarks_per_model.is_empty());
        assert!(st.failed_benchmarks_per_model.is_empty());
        assert!(st.all_models_results.is_empty());
    }

    fn resume_test_model(command: &str, display_name: &str) -> config::Model {
        config::Model {
            model_name: "api-model".into(),
            display_name: display_name.into(),
            cmd: command.into(),
            proxy: "http://127.0.0.1:8000/v1".into(),
            cmd_stop: None,
            set_params: None,
            rate_limit_ms: None,
        }
    }

    fn resume_test_config(command: &str) -> config::Config {
        config::Config {
            models: vec![resume_test_model(command, "resume-model")],
            benchmarks: vec!["mmlu_pro".into()],
            benchmark: HashMap::new(),
            docker: config::DockerConfig::default(),
            comparisons: Vec::new(),
            max_concurrency: 1,
            sample_percent: 100,
        }
    }

    fn resume_test_yaml(value: serde_json::Value) -> yaml_serde::Value {
        yaml_serde::from_value(yaml_serde::to_value(value).unwrap()).unwrap()
    }

    fn resume_test_result() -> BenchmarkResult {
        BenchmarkResult::from_task_results(vec![llm_benchmark_runner::shared::TaskResult::new(
            "task-0",
            true,
            1.0,
            vec![],
        )])
    }

    #[test]
    fn post_execute_restores_results_and_drops_default_empty_hook_output() {
        let mut all = HashMap::from([(
            "M".to_string(),
            HashMap::from([("reverse".to_string(), resume_test_result())]),
        )]);
        let expected_raw = all["M"]["reverse"].raw.clone();
        let (kld, post) = run_post_execute_with_saved(
            &["reverse".to_string()],
            &mut all,
            SavedRunResults::default(),
        );
        assert!(kld.is_empty());
        assert!(post.is_empty());
        assert_eq!(all["M"]["reverse"].raw, expected_raw);
    }

    #[test]
    fn run_post_execute_reuses_saved_kld_when_logprobs_are_stripped() {
        let saved = serde_json::json!({"kld_pairwise": {
            "A_vs_B": {"avg_kld": 0.125, "num_prompts": 7}
        }});
        let stripped = BenchmarkResult {
            scores: std::collections::BTreeMap::new(),
            breakdowns: std::collections::BTreeMap::new(),
            error_classification: std::collections::BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [{"passed": true}]}),
        };
        let all = HashMap::from([(
            "A".to_string(),
            HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), stripped)]),
        )]);
        let (pairwise, post) =
            run_post_execute(&[benchmarks::BENCHMARK_KLD.to_string()], &all, Some(&saved));
        assert_eq!(pairwise["A_vs_B"]["avg_kld"], 0.125);
        assert_eq!(pairwise["A_vs_B"]["num_prompts"], 7);
        assert!(post.contains_key(benchmarks::BENCHMARK_KLD));
    }

    #[test]
    fn run_post_execute_reuses_saved_kld_when_logprobs_are_empty() {
        let saved = serde_json::json!({"kld_pairwise": {
            "A_vs_B": {"avg_kld": 0.125, "num_prompts": 7}
        }});
        let empty = || {
            BenchmarkResult::from_task_results(vec![
                llm_benchmark_runner::shared::TaskResult::new("task-0", false, 0.0, vec![])
                    .with_metadata(Some(serde_json::json!({"logprobs": []}))),
            ])
        };
        let all = HashMap::from([
            (
                "A".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), empty())]),
            ),
            (
                "B".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), empty())]),
            ),
        ]);
        let (pairwise, post) =
            run_post_execute(&[benchmarks::BENCHMARK_KLD.to_string()], &all, Some(&saved));
        assert_eq!(pairwise["A_vs_B"]["avg_kld"], 0.125);
        assert_eq!(pairwise["A_vs_B"]["num_prompts"], 7);
        assert!(post.contains_key(benchmarks::BENCHMARK_KLD));
    }

    #[test]
    fn omitted_models_keep_saved_identity_in_results_view() {
        let mut state = ResumeState::empty();
        state.resume_identities.insert(
            "B".to_string(),
            serde_json::json!({"model": "old-b-fingerprint"}),
        );
        let mut identities = ResumeIdentitySet::default();
        preserve_omitted_resume_identities(&mut identities, &state);

        let all = HashMap::from([("B".to_string(), HashMap::new())]);
        let completed = HashMap::new();
        let failed = HashMap::new();
        let document = serde_json::to_value(ResultsView {
            all_models_results: &all,
            completed_per_model: &completed,
            failed_per_model: &failed,
            kld_pairwise: None,
            identities: Some(&identities),
        })
        .unwrap();
        assert_eq!(
            document["models"]["B"]["resume_identity"]["model"],
            "old-b-fingerprint"
        );
    }

    #[test]
    fn c_d_only_kld_resume_preserves_saved_two_prompt_pair() {
        let saved = serde_json::json!({"kld_pairwise": {
            "C_vs_D": {
                "models": ["C", "D"],
                "avg_kld": 0.125,
                "num_prompts": 2,
                "kld_values": [0.125, 0.25]
            }
        }});
        let fresh = || {
            let logprobs = serde_json::json!([
                {"position": 0, "token_index": 0, "token": "x", "logprob": -0.1},
                {"position": 1, "token_index": 1, "token": "x", "logprob": -0.2}
            ]);
            BenchmarkResult::from_task_results(vec![
                llm_benchmark_runner::shared::TaskResult::new("task-0", true, 1.0, vec![])
                    .with_metadata(Some(serde_json::json!({"logprobs": logprobs}))),
            ])
        };
        let mut all = HashMap::from([
            (
                "C".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), fresh())]),
            ),
            (
                "D".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), fresh())]),
            ),
        ]);

        let (pairwise, post) = run_post_execute_with_saved(
            &[benchmarks::BENCHMARK_KLD.to_string()],
            &mut all,
            saved_run_results(Some(&saved)),
        );

        assert_eq!(pairwise["C_vs_D"]["avg_kld"], 0.125);
        assert_eq!(pairwise["C_vs_D"]["num_prompts"], 2);
        assert_eq!(
            pairwise["C_vs_D"]["kld_values"],
            serde_json::json!([0.125, 0.25])
        );
        assert_eq!(
            post[benchmarks::BENCHMARK_KLD].raw["pairwise"]["C_vs_D"]["num_prompts"],
            2
        );
    }

    #[test]
    fn mixed_kld_resume_preserves_saved_pairs_and_adds_fresh_pairs() {
        let saved = serde_json::json!({"kld_pairwise": {
            "A_vs_B": {
                "models": ["A", "B"],
                "avg_kld": 0.125,
                "num_prompts": 1,
                "kld_values": [0.125]
            }
        }});
        let stripped = || {
            BenchmarkResult::from_task_results(vec![
                llm_benchmark_runner::shared::TaskResult::new("task-0", true, 1.0, vec![])
                    .with_metadata(Some(serde_json::json!({"prompt": "old"}))),
            ])
        };
        let fresh = || {
            let logprobs = serde_json::json!([
                {"position": 0, "token_index": 0, "token": "x", "logprob": -0.1},
                {"position": 1, "token_index": 1, "token": "x", "logprob": -0.2}
            ]);
            BenchmarkResult::from_task_results(vec![
                llm_benchmark_runner::shared::TaskResult::new("task-0", true, 1.0, vec![])
                    .with_metadata(Some(serde_json::json!({"logprobs": logprobs}))),
            ])
        };
        let all = HashMap::from([
            (
                "A".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), stripped())]),
            ),
            (
                "B".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), stripped())]),
            ),
            (
                "C".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), fresh())]),
            ),
            (
                "D".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), fresh())]),
            ),
        ]);

        let (pairwise, post) =
            run_post_execute(&[benchmarks::BENCHMARK_KLD.to_string()], &all, Some(&saved));

        assert_eq!(pairwise["A_vs_B"]["avg_kld"], 0.125);
        assert_eq!(pairwise["A_vs_B"]["num_prompts"], 1);
        assert!(
            pairwise.contains_key("C_vs_D"),
            "the complete fresh pair must be retained: {pairwise:#?}"
        );
        assert_eq!(pairwise["C_vs_D"]["avg_kld"], 0.0);
        assert!(
            post.contains_key(benchmarks::BENCHMARK_KLD),
            "the merged aggregate must be used by reports"
        );
    }

    #[test]
    fn mixed_kld_resume_uses_global_task_coverage() {
        let fresh = |task_id: &str| {
            BenchmarkResult::from_task_results(vec![
                llm_benchmark_runner::shared::TaskResult::new(task_id, true, 1.0, vec![])
                    .with_metadata(Some(serde_json::json!({"logprobs": [
                        {"position": 0, "token": "x", "logprob": -0.1}
                    ]}))),
            ])
        };
        let saved = serde_json::json!({"kld_pairwise": {
            "A_vs_B": {
                "models": ["A", "B"],
                "avg_kld": 0.125,
                "num_prompts": 1,
                "kld_values": [0.125]
            }
        }});
        let all = HashMap::from([
            (
                "A".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), fresh("task-0"))]),
            ),
            (
                "B".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), fresh("task-0"))]),
            ),
            (
                "D".to_string(),
                HashMap::from([(benchmarks::BENCHMARK_KLD.to_string(), fresh("task-1"))]),
            ),
        ]);
        let (pairwise, _) =
            run_post_execute(&[benchmarks::BENCHMARK_KLD.to_string()], &all, Some(&saved));
        assert_eq!(pairwise["A_vs_B"]["avg_kld"], 0.125);
        assert_eq!(pairwise["A_vs_B"]["num_prompts"], 1);
    }

    #[test]
    fn minebench_run_id_does_not_change_resume_identity() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().to_string_lossy().to_string();
        let mut config = resume_test_config("server-a");
        config.benchmarks = vec!["minebench".to_string()];
        let first_config =
            with_minebench_run_config(config.benchmark.clone(), &output, "artifact-run-one");
        let second_config =
            with_minebench_run_config(config.benchmark.clone(), &output, "artifact-run-two");
        let first_run_id = first_config
            .get("minebench")
            .and_then(|value| config::extract_string(value, "run_id"));
        let second_run_id = second_config
            .get("minebench")
            .and_then(|value| config::extract_string(value, "run_id"));
        assert_ne!(first_run_id, second_run_id);

        let first = ResumeIdentitySet::new_with_benchmark_config(
            &config,
            &config.benchmarks,
            &output,
            &first_config,
        );
        let second = ResumeIdentitySet::new_with_benchmark_config(
            &config,
            &config.benchmarks,
            &output,
            &second_config,
        );
        let model_name = &config.models[0].display_name;
        assert_eq!(
            first.per_model.get(model_name).unwrap()["benchmarks"]["minebench"],
            second.per_model.get(model_name).unwrap()["benchmarks"]["minebench"],
            "artifact-only run IDs must not invalidate a resumable checkpoint"
        );

        let explicit_first_config = with_explicit_minebench_run_config(
            config.benchmark.clone(),
            &output,
            "explicit-run-one",
        );
        let explicit_second_config = with_explicit_minebench_run_config(
            config.benchmark.clone(),
            &output,
            "explicit-run-two",
        );
        let explicit_first = ResumeIdentitySet::new_with_benchmark_config(
            &config,
            &config.benchmarks,
            &output,
            &explicit_first_config,
        );
        let explicit_second = ResumeIdentitySet::new_with_benchmark_config(
            &config,
            &config.benchmarks,
            &output,
            &explicit_second_config,
        );
        assert_ne!(
            explicit_first.per_model.get(model_name).unwrap()["benchmarks"]["minebench"],
            explicit_second.per_model.get(model_name).unwrap()["benchmarks"]["minebench"],
            "explicit run IDs must retain their resume scope"
        );
    }

    #[test]
    fn blank_minebench_run_ids_are_treated_as_generated() {
        let blank = resume_test_yaml(serde_json::json!({
            "run_id": "  ",
            "run_name": ""
        }));
        assert_eq!(configured_minebench_run_id(&blank), None);
        let explicit = resume_test_yaml(serde_json::json!({
            "run_id": "  explicit-run  "
        }));
        assert_eq!(
            configured_minebench_run_id(&explicit).as_deref(),
            Some("explicit-run")
        );
    }

    fn write_identity_resume(config: &config::Config, output_dir: &Path) -> serde_json::Value {
        let model_name = config.models[0].display_name.clone();
        let all = HashMap::from([(
            model_name.clone(),
            HashMap::from([("mmlu_pro".to_string(), resume_test_result())]),
        )]);
        let completed = HashMap::from([(model_name, vec!["mmlu_pro".to_string()])]);
        let failed = HashMap::new();
        let kld = serde_json::Map::new();
        let path = output_dir.join("results.json");
        let path_string = path.to_str().unwrap();
        save_final_results(&all, &completed, &failed, &kld, path_string).unwrap();
        let output_string = output_dir.to_string_lossy().to_string();
        attach_resume_identity(path_string, config, &config.benchmarks, &output_string).unwrap();
        serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
    }

    #[test]
    fn deep_swe_output_config_is_internal_and_opt_in() {
        let selected = vec!["deep_swe".to_string()];
        let configured =
            with_deep_swe_output_config(HashMap::new(), "/tmp/deep-swe-out", &selected);
        assert_eq!(
            config::extract_string(&configured["deep_swe"], "_output_dir"),
            Some("/tmp/deep-swe-out".to_string())
        );
        let unselected = with_deep_swe_output_config(HashMap::new(), "/tmp/deep-swe-out", &[]);
        assert!(!unselected.contains_key("deep_swe"));
    }

    #[test]
    fn duplicate_model_display_names_are_rejected() {
        let models = vec![
            resume_test_model("server-a", "same-display"),
            resume_test_model("server-b", "same-display"),
        ];
        let error = validate_model_display_names(&models).unwrap_err();
        assert!(error.to_string().contains("same-display"));
    }

    #[test]
    fn malformed_nested_result_json_is_an_error() {
        let mut result = serde_json::to_value(resume_test_result()).unwrap();
        result.as_object_mut().unwrap().remove("scores");
        let json = serde_json::json!({
            "models": {
                "M": {
                    "benchmarks": { "mmlu_pro": result }
                }
            }
        });
        let error = load_resume_state(Some(&json)).unwrap_err();
        assert!(error.to_string().contains("mmlu_pro"));
        assert!(deserialize_models_results(&json).is_err());
        let owned_error = load_resume_state_owned(Some(json.clone())).unwrap_err();
        assert!(owned_error.to_string().contains("mmlu_pro"));
    }

    #[test]
    fn resume_completed_ids_are_validated_and_deduplicated() {
        let result = serde_json::to_value(resume_test_result()).unwrap();
        let disabled_result = result.clone();
        let json = serde_json::json!({
            "models": {
                "M": {
                    "benchmarks": { "mmlu_pro": result, "disabled_bench": disabled_result },
                    "benchmarks_completed": ["mmlu_pro", "not_registered", "mmlu_pro"],
                    "benchmarks_failed": ["also_not_registered"]
                }
            }
        });
        let state = load_resume_state(Some(&json)).unwrap();
        let owned_state = load_resume_state_owned(Some(json.clone())).unwrap();
        assert_eq!(
            owned_state.completed_benchmarks_per_model.get("M"),
            state.completed_benchmarks_per_model.get("M")
        );
        assert_eq!(
            state.completed_benchmarks_per_model.get("M").unwrap(),
            &vec!["mmlu_pro".to_string()]
        );
        assert!(
            state
                .failed_benchmarks_per_model
                .get("M")
                .unwrap()
                .is_empty()
        );
        assert!(
            state
                .all_models_results
                .get("M")
                .unwrap()
                .contains_key("disabled_bench")
        );
        let report_results = deserialize_models_results(&json).unwrap();
        assert!(
            report_results
                .get("M")
                .unwrap()
                .contains_key("disabled_bench")
        );

        let mut malformed = json.clone();
        malformed["models"]["M"]["benchmarks_completed"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!(42));
        assert!(load_resume_state(Some(&malformed)).is_err());
        assert!(load_resume_state_owned(Some(malformed)).is_err());
    }

    #[test]
    fn resume_identity_invalidates_changed_model_command() {
        let temp = tempfile::tempdir().unwrap();
        let config = resume_test_config("server-a");
        let mut saved = write_identity_resume(&config, temp.path());
        let changed = resume_test_config("server-b");
        let output = temp.path().to_string_lossy().to_string();
        let original = saved.clone();
        invalidate_resume_for_run(&mut saved, &changed, &changed.benchmarks, &output).unwrap();
        assert!(saved["models"].get("resume-model").is_none());

        let identities = ResumeIdentitySet::new(&changed, &changed.benchmarks, &output);
        let mut state = load_resume_state_owned(Some(original)).unwrap();
        invalidate_resume_state_for_run(&mut state, &changed, &changed.benchmarks, &identities)
            .unwrap();
        assert!(!state.all_models_results.contains_key("resume-model"));
    }

    #[test]
    fn resume_identity_invalidates_changed_benchmark_config_and_output() {
        let temp = tempfile::tempdir().unwrap();
        let config = resume_test_config("server-a");
        let output = temp.path().to_string_lossy().to_string();

        let mut changed_config = resume_test_config("server-a");
        changed_config.benchmark.insert(
            "mmlu_pro".into(),
            resume_test_yaml(serde_json::json!({"num_samples": 1})),
        );
        let mut saved = write_identity_resume(&config, temp.path());
        let original = saved.clone();
        invalidate_resume_for_run(
            &mut saved,
            &changed_config,
            &changed_config.benchmarks,
            &output,
        )
        .unwrap();
        let identities =
            ResumeIdentitySet::new(&changed_config, &changed_config.benchmarks, &output);
        let mut state = load_resume_state_owned(Some(original)).unwrap();
        invalidate_resume_state_for_run(
            &mut state,
            &changed_config,
            &changed_config.benchmarks,
            &identities,
        )
        .unwrap();
        assert!(!state.all_models_results["resume-model"].contains_key("mmlu_pro"));
        assert!(
            saved["models"]["resume-model"]["benchmarks"]
                .get("mmlu_pro")
                .is_none()
        );
        assert!(
            saved["models"]["resume-model"]["benchmarks_completed"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        let mut saved = write_identity_resume(&config, temp.path());
        let other_output = temp.path().join("other-output");
        let other_output_string = other_output.to_string_lossy().to_string();
        invalidate_resume_for_run(
            &mut saved,
            &config,
            &config.benchmarks,
            &other_output_string,
        )
        .unwrap();
        assert!(
            saved["models"]["resume-model"]["benchmarks"]
                .get("mmlu_pro")
                .is_none()
        );
    }

    #[test]
    fn legacy_terminal_bench_resume_is_reexecuted_without_revision_identity() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().to_string_lossy().to_string();
        let mut config = resume_test_config("server-a");
        config.benchmarks = vec!["terminal_bench".to_string()];
        let model_name = config.models[0].display_name.clone();
        let legacy = serde_json::json!({
            "models": {
                (model_name.clone()): {
                    "benchmarks_completed": ["terminal_bench"],
                    "benchmarks_failed": [],
                    "benchmarks": {"terminal_bench": resume_test_result()}
                }
            }
        });
        let mut state = load_resume_state_owned(Some(legacy)).unwrap();
        let identities = ResumeIdentitySet::new(&config, &config.benchmarks, &output);
        invalidate_resume_state_for_run(&mut state, &config, &config.benchmarks, &identities)
            .unwrap();
        assert!(!state.all_models_results[&model_name].contains_key("terminal_bench"));
        assert!(
            !state.completed_benchmarks_per_model[&model_name]
                .contains(&"terminal_bench".to_string())
        );
    }

    #[test]
    fn quick_identity_differs_from_full_profile() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().to_string_lossy().to_string();
        let full = resume_test_config("server-a");
        let mut quick = resume_test_config("server-a");
        quick.sample_percent = 10;

        let full_identities = ResumeIdentitySet::new(&full, &full.benchmarks, &output);
        let quick_identities = ResumeIdentitySet::new(&quick, &quick.benchmarks, &output);
        let full_identity = &full_identities.per_model["resume-model"]["benchmarks"]["mmlu_pro"];
        let quick_identity = &quick_identities.per_model["resume-model"]["benchmarks"]["mmlu_pro"];
        assert_ne!(full_identity, quick_identity);
    }

    #[test]
    fn legacy_full_results_are_invalidated_for_quick_runs() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().to_string_lossy().to_string();
        let mut config = resume_test_config("server-a");
        config.sample_percent = 10;
        let model_name = config.models[0].display_name.clone();
        let legacy = serde_json::json!({
            "models": {
                (model_name.clone()): {
                    "benchmarks_completed": ["mmlu_pro"],
                    "benchmarks_failed": [],
                    "benchmarks": {"mmlu_pro": resume_test_result()}
                }
            }
        });

        let mut json_state = legacy.clone();
        invalidate_resume_for_run(&mut json_state, &config, &config.benchmarks, &output).unwrap();
        assert!(
            json_state["models"]["resume-model"]["benchmarks"]
                .get("mmlu_pro")
                .is_none()
        );
        assert!(
            json_state["models"]["resume-model"]["benchmarks_completed"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        let mut state = load_resume_state_owned(Some(legacy)).unwrap();
        let identities = ResumeIdentitySet::new(&config, &config.benchmarks, &output);
        invalidate_resume_state_for_run(&mut state, &config, &config.benchmarks, &identities)
            .unwrap();
        assert!(!state.all_models_results[&model_name].contains_key("mmlu_pro"));
        assert!(
            !state.completed_benchmarks_per_model[&model_name].contains(&"mmlu_pro".to_string())
        );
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
            "results dir must not grant group/other bits, mode={mode:o}"
        );
        assert_eq!(
            mode & 0o700,
            0o700,
            "results dir must remain usable by owner"
        );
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

    #[test]
    fn save_results_creates_missing_output_parent() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("nested/output/results.json");
        let all = HashMap::from([(
            "M".to_string(),
            HashMap::from([("mmlu_pro".to_string(), resume_test_result())]),
        )]);
        let completed = HashMap::from([("M".to_string(), vec!["mmlu_pro".to_string()])]);
        let failed = HashMap::new();
        save_results(&all, &completed, &failed, path.to_str().unwrap()).unwrap();
        let saved: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
        assert!(saved["models"]["M"]["benchmarks"]["mmlu_pro"].is_object());
    }

    // Round-trip: a file written by the final save (models + kld_pairwise) must
    // still be resumable — completed benchmarks are recognized on reload.
    #[test]
    fn final_save_roundtrip_preserves_completed() {
        // The model must appear in all_models_results for its entry (and thus its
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
        let st = load_resume_state(Some(&reloaded)).unwrap();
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
    fn raw_report_merge_preserves_resume_identity_and_kld() {
        let mut document = serde_json::json!({
            "models": {"M": {
                "benchmarks_completed": ["mmlu_pro"],
                "benchmarks_failed": [],
                "resume_identity": {"model": "fingerprint"}
            }},
            "kld_pairwise": {"A-vs-B": {"avg_kld": 0.25}}
        });
        let raw = serde_json::json!({
            "models": {"M": {"benchmarks": {"mmlu_pro": {"raw": {"new": true}}}}}
        });
        merge_raw_results_into_document(&mut document, raw).unwrap();
        assert_eq!(
            document["models"]["M"]["benchmarks_completed"],
            serde_json::json!(["mmlu_pro"])
        );
        assert_eq!(
            document["models"]["M"]["resume_identity"]["model"],
            "fingerprint"
        );
        assert_eq!(document["kld_pairwise"]["A-vs-B"]["avg_kld"], 0.25);
        assert_eq!(
            document["models"]["M"]["benchmarks"]["mmlu_pro"]["raw"]["new"],
            true
        );
    }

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
        let on_disk: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&results_path).unwrap()).unwrap();

        assert!(
            on_disk
                .get("models")
                .is_some_and(serde_json::Value::is_object),
            "results.json must still contain a 'models' object"
        );

        let model = &on_disk["models"]["M"];
        assert!(
            model
                .get("benchmarks")
                .is_some_and(serde_json::Value::is_object),
            "the model must still have its 'benchmarks'"
        );
        assert!(
            model["benchmarks"].get("mmlu_pro").is_some(),
            "the benchmark result must be preserved"
        );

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
        assert_eq!(
            completed_after,
            vec!["mmlu_pro".to_string()],
            "benchmarks_completed must survive report generation"
        );
        assert_eq!(
            failed_after,
            vec!["gpqa".to_string()],
            "benchmarks_failed must survive report generation"
        );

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
            secs.checked_sub(std::time::Duration::from_secs(1)).unwrap(),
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
            secs.checked_sub(std::time::Duration::from_secs(1)).unwrap(),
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
            std::time::Duration::from_mins(2),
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
        let st = load_resume_state(Some(&reloaded)).unwrap();
        assert_eq!(
            st.completed_benchmarks_per_model.get("Medium"),
            Some(&vec!["carwash".to_string()]),
            "carwash must be recognized as completed after an interrupted run"
        );
        assert!(
            st.failed_benchmarks_per_model
                .get("Medium")
                .unwrap()
                .is_empty()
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
    fn mock_http_run_persists_identity_and_resumes_without_reexecution() {
        let _run_lock = RUN_BENCHMARKS_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("output");
        let mut server = mockito::Server::new();
        let health = server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"data":[{"id":"mock"}]}"#)
            .expect(2)
            .create();
        let chat = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                serde_json::json!({
                    "choices": [{"message": {"role": "assistant", "content": "ba"}}]
                })
                .to_string(),
            )
            .expect(1)
            .create();
        let config_path = temp.path().join("models.yaml");
        fs::write(
            &config_path,
            format!(
                "models:\n  - model_name: mock\n    display_name: Mock\n    cmd: \"true\"\n    cmd_stop: \"exit 1\"\n    proxy: \"{}\"\nbenchmarks: [reverse]\nbenchmark:\n  reverse:\n    words: [\"ab\"]\ndocker:\n  enabled: false\nmax_concurrency: 1\ncomparisons:\n  - title: \"Mock only\"\n    models: [\"Mock\"]\n",
                server.url()
            ),
        )
        .unwrap();
        let config = config_path.to_string_lossy().to_string();
        let output = output.to_string_lossy().to_string();

        run_benchmarks(&config, true, false, Some(&output)).unwrap();
        let results_path = Path::new(&output).join("results.json");
        let saved: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&results_path).unwrap()).unwrap();
        let model = &saved["models"]["Mock"];
        assert!(model["benchmarks"]["reverse"].is_object());
        assert_eq!(
            model["benchmarks_completed"],
            serde_json::json!(["reverse"])
        );
        assert!(model["resume_identity"]["model"].is_string());
        assert!(Path::new(&output).join("benchmark_report.html").exists());
        assert!(Path::new(&output).join("benchmark_report.md").exists());
        assert!(
            Path::new(&output)
                .join("comparison-mock-only.html")
                .exists()
        );

        // A second run loads the temporary checkpoint document, skips the
        // completed model, and must not issue another model HTTP request.
        run_benchmarks(&config, false, false, Some(&output)).unwrap();
        chat.assert();
        health.assert();
    }

    #[test]
    fn model_startup_failure_is_recorded_and_next_model_runs() {
        let _run_lock = RUN_BENCHMARKS_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("output");
        let mut server = mockito::Server::new();
        let health = server
            .mock("GET", "/models")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"data":[{"id":"mock"}]}"#)
            .expect(2)
            .create();
        let chat = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                serde_json::json!({
                    "choices": [{"message": {"role": "assistant", "content": "ba"}}]
                })
                .to_string(),
            )
            .expect(1)
            .create();
        let config_path = temp.path().join("models.yaml");
        fs::write(
            &config_path,
            format!(
                "models:\n  - model_name: mock\n    display_name: Broken\n    cmd: \"command-that-does-not-exist-llm-benchmark\"\n    cmd_stop: \"exit 1\"\n    proxy: \"http://127.0.0.1:1\"\n  - model_name: mock\n    display_name: Working\n    cmd: \"true\"\n    cmd_stop: \"exit 1\"\n    proxy: \"{}\"\nbenchmarks: [reverse]\nbenchmark:\n  reverse:\n    words: [\"ab\"]\ndocker:\n  enabled: false\n",
                server.url()
            ),
        )
        .unwrap();
        let config = config_path.to_string_lossy().to_string();
        let output = output.to_string_lossy().to_string();

        run_benchmarks(&config, true, false, Some(&output)).unwrap();

        let saved: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(Path::new(&output).join("results.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            saved["models"]["Broken"]["benchmarks_failed"],
            serde_json::json!(["reverse"])
        );
        assert!(
            saved["models"]["Broken"]["benchmarks"]["reverse"]["raw"]["error"]
                .as_str()
                .is_some_and(|message| message.contains("startup failed"))
        );
        assert_eq!(
            saved["models"]["Working"]["benchmarks_completed"],
            serde_json::json!(["reverse"])
        );
        health.assert();
        chat.assert();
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

        // Both the current and future models still need "mmlu_pro" → 2 × 5s.
        let mut completed = HashMap::new();
        let make_model = |name: &str| config::Model {
            model_name: name.into(),
            display_name: name.into(),
            cmd: String::new(),
            proxy: String::new(),
            cmd_stop: None,
            set_params: None,
            rate_limit_ms: None,
        };
        let models = vec![make_model("M1"), make_model("M2")];
        let est = t.estimate_remaining(0, &models, &["mmlu_pro".to_string()], &completed);
        // Average of 4s and 6s = 5s per incomplete model.
        assert_eq!(est, std::time::Duration::from_secs(10));

        // Once the current model is complete, only the future model remains.
        completed.insert("M1".to_string(), vec!["mmlu_pro".to_string()]);
        let est = t.estimate_remaining(0, &models, &["mmlu_pro".to_string()], &completed);
        assert_eq!(est, std::time::Duration::from_secs(5));
    }
}
