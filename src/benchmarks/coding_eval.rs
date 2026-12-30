use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::docker_runner::{DockerMount, DockerRunConfig, DockerRunResult, DockerRunner};
use crate::download::download_with_retry_bytes_sha256;
use crate::shared::{BenchmarkCategory, BenchmarkResult, Score, ScoreUnit, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde_json::Value as JsonValue;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub struct CodingEvalBenchmark {
    state: Mutex<CodingEvalState>,
}

#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
struct CodingEvalState {
    items: Vec<serde_json::Value>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
    config: Option<CodingEvalConfig>,
}

pub struct HumanEvalBenchmark {
    state: Mutex<CodingEvalState>,
}

pub struct HumanEvalPlusBenchmark {
    state: Mutex<CodingEvalState>,
}

pub struct MbppPlusBenchmark {
    state: Mutex<CodingEvalState>,
}

macro_rules! impl_coding_eval_default {
    ($ty:ty) => {
        impl Default for $ty {
            fn default() -> Self {
                Self {
                    state: Mutex::new(CodingEvalState::default()),
                }
            }
        }
    };
}

impl_coding_eval_default!(CodingEvalBenchmark);
impl_coding_eval_default!(HumanEvalBenchmark);
impl_coding_eval_default!(HumanEvalPlusBenchmark);
impl_coding_eval_default!(MbppPlusBenchmark);

const HUMANEVAL_PLUS_URL: &str = "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz";
const MBPP_PLUS_URL: &str =
    "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz";
const HUMAN_EVAL_URL: &str = "https://raw.githubusercontent.com/openai/human-eval/6d43fb980f9fee3c892a914eda09951f772ad10d/data/HumanEval.jsonl.gz";
// Python image used to run coding-eval harnesses in a sandboxed container.
const DEFAULT_DOCKER_IMAGE: &str = "python:3.12";
const SOLUTION_CONTAINER_PATH: &str = "/harness/solution.py";
#[cfg(test)]
const DEFAULT_TESTS_PASSED_MARKER: &str = "TESTS_PASSED";
static NEXT_TEST_MARKER: AtomicU64 = AtomicU64::new(0);
static NEXT_ATOMIC_TEMP: AtomicU64 = AtomicU64::new(0);

fn next_test_marker() -> String {
    let sequence = NEXT_TEST_MARKER.fetch_add(1, Ordering::Relaxed);
    format!(
        "__LLM_BENCHMARK_TESTS_PASSED_{}_{}__",
        std::process::id(),
        sequence
    )
}

/// A zero exit status alone is not sufficient: generated Python can call
/// sys.exit(0), raise SystemExit(0), or use os._exit(0) before any test runs.
/// The harness emits a per-run marker only after all tests have completed.
fn coding_test_passed(result: &DockerRunResult, marker: &str) -> bool {
    result.success() && result.stdout.lines().any(|line| line.trim() == marker)
}

/// Require both the outer harness marker and its completion file.  The outer
/// process writes that file only after validating the inner process's private
/// proof; solution-controlled stdout and pre-written files are insufficient.
fn coding_run_passed(result: &DockerRunResult, marker: &str, completion_path: &Path) -> bool {
    coding_test_passed(result, marker)
        && fs::read_to_string(completion_path).is_ok_and(|contents| contents.trim() == marker)
}

struct TasksetSpec {
    task_type: TaskType,
    url: &'static str,
    filename: &'static str,
    checksum: &'static str,
}

/// Pinned dataset locations and SHA-256 digests. The digest covers the exact
/// bytes served by the pinned URL (fetched 2026-08-04).
static TASKSET_SPECS: &[TasksetSpec] = &[
    TasksetSpec {
        task_type: TaskType::HumanEval,
        url: HUMAN_EVAL_URL,
        filename: "HumanEval.jsonl.gz",
        checksum: "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
    },
    TasksetSpec {
        task_type: TaskType::HumanEvalPlus,
        url: HUMANEVAL_PLUS_URL,
        filename: "HumanEvalPlus.jsonl.gz",
        checksum: "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101",
    },
    TasksetSpec {
        task_type: TaskType::Mbpp,
        url: MBPP_PLUS_URL,
        filename: "MbppPlus.jsonl.gz",
        checksum: "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63",
    },
];

fn taskset_spec(task_type: TaskType) -> &'static TasksetSpec {
    TASKSET_SPECS
        .iter()
        .find(|spec| spec.task_type == task_type)
        .expect("every coding-eval task type has a pinned dataset")
}

fn pinned_checksum(task_type: TaskType) -> Option<&'static str> {
    Some(taskset_spec(task_type).checksum)
}

/// Return a unique temporary sibling for an atomic cache publication.
///
/// Appending to the complete file name is important for names such as
/// `HumanEval.jsonl.gz.sha256`: replacing only the final extension would make
/// the data and checksum temporary paths identical.
fn atomic_temp_path(path: &Path, purpose: &str) -> PathBuf {
    let sequence = NEXT_ATOMIC_TEMP.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy())
        .unwrap_or_else(|| "cache".into());
    path.with_file_name(format!(
        ".{file_name}.{purpose}.tmp.{}.{sequence}",
        std::process::id()
    ))
}

fn download_taskset(taskset: &TasksetConfig) -> Result<PathBuf> {
    let spec = taskset_spec(taskset.task_type);
    let url = spec.url;
    let filename = spec.filename;
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("coding_eval");
    fs::create_dir_all(&cache_dir)?;
    let path = cache_dir.join(filename);
    let sha_path = cache_dir.join(format!("{filename}.sha256"));
    let expected = pinned_checksum(taskset.task_type);

    if path.exists() {
        let actual = crate::download::sha256_hex(&fs::read(&path)?);
        let pinned_matches = expected.is_none_or(|digest| actual.eq_ignore_ascii_case(digest));
        let stored_matches = pinned_matches
            && if sha_path.exists() {
                fs::read_to_string(&sha_path)
                    .is_ok_and(|stored| actual.eq_ignore_ascii_case(stored.trim()))
            } else {
                // Legacy caches have no sidecar.  They are reusable only when
                // the pinned digest independently authenticates their contents.
                expected.is_some()
            };

        if stored_matches {
            if !sha_path.exists() {
                write_atomic(&sha_path, actual.as_bytes())?;
            }
            return Ok(path);
        }

        println!("  Coding_eval cache checksum mismatch; re-downloading {filename}");
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&sha_path);
    }

    println!("  Downloading coding_eval taskset {}...", taskset.name);
    let (bytes, sha) =
        download_with_retry_bytes_sha256(url, 3, 60, "llm-benchmark-runner", expected)?;
    publish_taskset_cache(&path, &sha_path, &bytes, &sha)?;
    Ok(path)
}

/// Publish a downloaded dataset and its checksum without sharing temporary
/// files between the two cache entries.
fn publish_taskset_cache(path: &Path, sha_path: &Path, bytes: &[u8], sha: &str) -> Result<()> {
    let tmp_path = atomic_temp_path(path, "data");
    let sha_tmp_path = atomic_temp_path(sha_path, "checksum");
    let write_result = (|| -> Result<()> {
        fs::write(&tmp_path, bytes)?;
        fs::write(&sha_tmp_path, sha.as_bytes())?;
        fs::rename(&tmp_path, path)?;
        fs::rename(&sha_tmp_path, sha_path)?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
        let _ = fs::remove_file(&sha_tmp_path);
    }
    write_result
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = atomic_temp_path(path, "atomic");
    let result = (|| -> Result<()> {
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn parse_config(config: &yaml_serde::Value) -> Result<CodingEvalConfig> {
    let num_samples = match config.get("num_samples") {
        Some(value) => {
            let value = value.as_i64().ok_or_else(|| {
                anyhow::anyhow!("coding_eval num_samples must be a non-negative integer")
            })?;
            if value < 0 {
                anyhow::bail!("coding_eval num_samples must be non-negative");
            }
            Some(usize::try_from(value).map_err(|_| {
                anyhow::anyhow!("coding_eval num_samples is too large for this platform")
            })?)
        }
        None => None,
    };
    let timeout_secs = match config.get("timeout_secs") {
        Some(value) => {
            let value = value.as_i64().ok_or_else(|| {
                anyhow::anyhow!("coding_eval timeout_secs must be a non-negative integer")
            })?;
            if value < 0 {
                anyhow::bail!("coding_eval timeout_secs must be non-negative");
            }
            u64::try_from(value)
                .map_err(|_| anyhow::anyhow!("coding_eval timeout_secs is too large"))?
        }
        None => 8,
    };

    let tasksets: Vec<TasksetConfig> = if let Some(value) = config.get("tasksets") {
        parse_tasksets(value)?
    } else {
        // Default to HumanEval if no tasksets specified.
        vec![TasksetConfig {
            name: "HumanEval".to_string(),
            task_type: TaskType::HumanEval,
        }]
    };

    Ok(CodingEvalConfig {
        tasksets,
        num_samples,
        timeout_secs,
    })
}

/// Public helper to create the common benchmark result for pass@1 coding benchmarks.
/// Used by `HumanEval`, `HumanEval`+, and MBPP+ to avoid code duplication.
pub fn common_coding_to_report_result(b: &BenchmarkResult) -> Result<BenchmarkResult> {
    coding_to_report_result(b)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum TaskType {
    HumanEval,
    HumanEvalPlus,
    Mbpp,
}

impl TaskType {
    fn from_key(key: &str) -> Option<Self> {
        match key {
            "human_eval" | "humaneval" => Some(Self::HumanEval),
            "humaneval_plus" => Some(Self::HumanEvalPlus),
            "mbpp" | "mbpp_plus" => Some(Self::Mbpp),
            _ => None,
        }
    }

    fn as_str(&self) -> &'static str {
        match self {
            Self::HumanEval => "human_eval",
            Self::HumanEvalPlus => "humaneval_plus",
            Self::Mbpp => "mbpp",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct TasksetConfig {
    name: String,
    task_type: TaskType,
}

fn parse_taskset_entry(item: &yaml_serde::Value) -> Result<TasksetConfig> {
    let name = item
        .get("name")
        .and_then(|value| value.as_str())
        .filter(|name| !name.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("coding_eval taskset entry has no valid name"))?
        .to_string();
    let task_type_key = item
        .get("task_type")
        .and_then(|value| value.as_str())
        .ok_or_else(|| anyhow::anyhow!("coding_eval taskset entry has no valid task_type"))?;
    let task_type = TaskType::from_key(task_type_key)
        .ok_or_else(|| anyhow::anyhow!("unknown coding_eval task_type {task_type_key:?}"))?;
    Ok(TasksetConfig { name, task_type })
}

/// Accept the old `{name: ~}` / `{name: {type: ...}}` mapping form as well
/// as the explicit sequence form. Mapping keys are sorted so resume IDs do
/// not depend on YAML mapping iteration order.
fn parse_legacy_tasksets(mapping: &yaml_serde::Mapping) -> Result<Vec<TasksetConfig>> {
    let mut tasksets = Vec::new();
    for (key, value) in mapping {
        let name = key
            .as_str()
            .filter(|name| !name.trim().is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!("coding_eval legacy taskset keys must be non-empty strings")
            })?
            .to_string();
        let entry = match value {
            yaml_serde::Value::Null => yaml_serde::Mapping::new(),
            yaml_serde::Value::Mapping(entry) => entry.clone(),
            _ => {
                anyhow::bail!("coding_eval legacy taskset {name:?} must be null or a mapping")
            }
        };
        let type_key = entry
            .get(yaml_serde::Value::String("type".into()))
            .or_else(|| entry.get(yaml_serde::Value::String("task_type".into())))
            .and_then(|value| value.as_str())
            .map(str::to_string)
            .or_else(|| TaskType::from_key(&name).map(|task_type| task_type.as_str().to_string()))
            .ok_or_else(|| {
                anyhow::anyhow!("coding_eval legacy taskset {name:?} has no valid type")
            })?;
        let task_type = TaskType::from_key(&type_key)
            .ok_or_else(|| anyhow::anyhow!("unknown coding_eval task_type {type_key:?}"))?;
        tasksets.push(TasksetConfig { name, task_type });
    }
    if tasksets.is_empty() {
        anyhow::bail!("coding_eval tasksets must contain at least one taskset");
    }
    tasksets.sort_by(|a, b| {
        a.name
            .cmp(&b.name)
            .then_with(|| a.task_type.as_str().cmp(b.task_type.as_str()))
    });
    Ok(tasksets)
}

fn parse_tasksets(value: &yaml_serde::Value) -> Result<Vec<TasksetConfig>> {
    if let Some(entries) = value.as_sequence() {
        if entries.is_empty() {
            anyhow::bail!("coding_eval tasksets must contain at least one taskset");
        }
        return entries.iter().map(parse_taskset_entry).collect();
    }
    if let Some(mapping) = value.as_mapping() {
        return parse_legacy_tasksets(mapping);
    }
    anyhow::bail!("coding_eval tasksets must be a sequence or a legacy mapping");
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct CodingEvalConfig {
    tasksets: Vec<TasksetConfig>,
    num_samples: Option<usize>,
    timeout_secs: u64,
}

fn preset_config(config: &yaml_serde::Value, name: &str, task_type: TaskType) -> yaml_serde::Value {
    let mut map = if let Some(m) = config.as_mapping() {
        m.clone()
    } else {
        yaml_serde::Mapping::new()
    };
    let mut taskset = yaml_serde::Mapping::new();
    taskset.insert(
        yaml_serde::Value::String("name".into()),
        yaml_serde::Value::String(name.into()),
    );
    taskset.insert(
        yaml_serde::Value::String("task_type".into()),
        yaml_serde::Value::String(task_type.as_str().into()),
    );
    let tasksets = yaml_serde::Value::Sequence(vec![yaml_serde::Value::Mapping(taskset)]);
    map.insert(yaml_serde::Value::String("tasksets".into()), tasksets);
    yaml_serde::Value::Mapping(map)
}

fn load_jsonl(path: &PathBuf) -> Result<Vec<JsonValue>> {
    use flate2::read::GzDecoder;
    use std::io::BufReader;

    let file = fs::File::open(path)?;
    let decoder = GzDecoder::new(BufReader::new(file));
    let rdr = serde_json::Deserializer::from_reader(decoder).into_iter::<JsonValue>();
    let mut items = Vec::new();
    for item in rdr {
        items.push(item?);
    }
    if items.is_empty() {
        anyhow::bail!(
            "coding_eval taskset {} contains no problems",
            path.display()
        );
    }
    Ok(items)
}

/// Load every configured taskset in order. `num_samples` retains its
/// historical per-taskset meaning; concatenation uses global indices for
/// stable, unique result IDs across taskset boundaries.
fn load_all_tasksets(
    cfg: &CodingEvalConfig,
    display_name: &str,
    mut load: impl FnMut(&TasksetConfig) -> Result<Vec<JsonValue>>,
) -> Result<Vec<JsonValue>> {
    let mut items = Vec::new();
    for taskset in &cfg.tasksets {
        let taskset_items = load(taskset)?;
        let limit = cfg.num_samples.unwrap_or(taskset_items.len());
        println!(
            "{display_name}/{}: {} problems (limit: {})",
            taskset.name,
            taskset_items.len(),
            limit
        );
        items.extend(taskset_items.into_iter().take(limit));
    }
    println!(
        "{display_name}: {} problems across {} taskset(s)",
        items.len(),
        cfg.tasksets.len()
    );
    Ok(items)
}

fn coding_task_id(idx: usize) -> String {
    format!("task-{idx}")
}

fn coding_load_completed_ids(
    state: &Mutex<CodingEvalState>,
    ids: &std::collections::HashSet<String>,
) -> usize {
    let mut state = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let matched = ids
        .iter()
        .filter(|id| {
            id.strip_prefix("task-")
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n < state.items.len())
        })
        .count();
    state.completed_ids = ids.clone();
    matched
}

fn coding_pre_execute(
    state: &Mutex<CodingEvalState>,
    config: &yaml_serde::Value,
    preset: Option<(&str, TaskType)>,
    display_name: &str,
) -> Result<()> {
    let cfg = match preset {
        Some((name, task_type)) => parse_config(&preset_config(config, name, task_type))?,
        None => parse_config(config)?,
    };
    let items = load_all_tasksets(&cfg, display_name, |taskset| {
        let data_path = download_taskset(taskset)?;
        load_jsonl(&data_path)
    })?;
    let mut state = state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    state.items = items;
    state.current_idx = 0;
    state.completed_ids.clear();
    state.config = Some(cfg);
    Ok(())
}

fn coding_execute_one(
    state: &Mutex<CodingEvalState>,
    model: &Model,
    tracker: &mut TokenTracker,
) -> Result<Option<TaskResult>> {
    let (idx, item, cfg) = {
        let mut state = state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cfg = state.config.as_ref().expect("config not set").clone();
        loop {
            if state.current_idx >= state.items.len() {
                return Ok(None);
            }
            let idx = state.current_idx;
            if state.completed_ids.contains(&coding_task_id(idx)) {
                state.current_idx += 1;
                continue;
            }
            let item = state.items[idx].clone();
            state.current_idx += 1;
            break (idx, item, cfg);
        }
    };

    let task_name = item
        .get("task_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let prompt = item
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let system_prompt = "You are a coding assistant. Generate a complete solution in Python.";
    let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;
    let code = extract_code(&response);
    let passed = run_coding_test(&item, &code, &cfg);

    Ok(Some(
        TaskResult::new(
            coding_task_id(idx),
            passed,
            if passed { 1.0 } else { 0.0 },
            vec![],
        )
        .with_metadata(Some(
            serde_json::json!({ "task_id": task_name, "correct": passed }),
        )),
    ))
}

fn coding_to_report_result(b: &BenchmarkResult) -> Result<BenchmarkResult> {
    let raw = &b.raw;

    // Standard metrics from typed b.scores (pass@1, tokens, etc.)
    let mut scores = crate::shared::to_report_scores_from_result(b, "pass_rate", "pass@1", false);

    // Custom fields: passed count and total tasks
    let total = raw
        .get("total_tasks")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0);
    let passed = raw
        .get("passed_tasks")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0);
    scores.insert(
        "passed".to_string(),
        Score::integer(passed, ScoreUnit::Count),
    );
    scores.insert(
        "total_tasks".to_string(),
        Score::integer(total, ScoreUnit::Count),
    );

    Ok(BenchmarkResult {
        scores,
        breakdowns: BTreeMap::new(),
        error_classification: BTreeMap::new(),
        artifacts: vec![],
        diagnostics: vec![],
        raw: raw.clone(),
    })
}

macro_rules! impl_coding_eval_benchmark {
    ($ty:ty, $name:literal, $display:literal, $preset:expr) => {
        impl Benchmark for $ty {
            fn name(&self) -> &str {
                $name
            }

            fn display_name(&self) -> &'static str {
                $display
            }

            fn category(&self) -> BenchmarkCategory {
                BenchmarkCategory::ShortContextCoding
            }

            fn supports_task_resume(&self) -> bool {
                true
            }

            fn load_completed_ids(&self, ids: &std::collections::HashSet<String>) -> usize {
                coding_load_completed_ids(&self.state, ids)
            }

            fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
                coding_pre_execute(&self.state, config, $preset, $display)
            }

            fn execute_one(
                &self,
                model: &Model,
                _config: &yaml_serde::Value,
                tracker: &mut TokenTracker,
            ) -> Result<Option<TaskResult>> {
                coding_execute_one(&self.state, model, tracker)
            }

            fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
                coding_to_report_result(b)
            }
        }
    };
}

impl_coding_eval_benchmark!(
    CodingEvalBenchmark,
    "coding_eval",
    "Coding Eval",
    None::<(&str, TaskType)>
);
impl_coding_eval_benchmark!(
    HumanEvalBenchmark,
    "humaneval",
    "HumanEval",
    Some(("humaneval", TaskType::HumanEval))
);
impl_coding_eval_benchmark!(
    HumanEvalPlusBenchmark,
    "humaneval_plus",
    "HumanEval+",
    Some(("humaneval_plus", TaskType::HumanEvalPlus))
);
impl_coding_eval_benchmark!(
    MbppPlusBenchmark,
    "mbpp_plus",
    "MBPP+",
    Some(("mbpp_plus", TaskType::Mbpp))
);

fn extract_code(response: &str) -> String {
    // Try to extract code from ```python...``` blocks
    if let Some(start) = response.find("```python") {
        let after = &response[start + 9..];
        if let Some(end) = after.find("```") {
            return after[..end].trim().to_string();
        }
    }
    // Fallback: return entire response
    response.trim().to_string()
}

/// Validate that `entry_point` is a safe, plain Python identifier that can be
/// interpolated into a generated test harness. Rejects metacharacters and
/// dangerous builtins that could inject arbitrary Python code.
fn validate_entry_point(name: &str) -> Result<&str> {
    if name.is_empty() || name.len() > 64 {
        return Err(anyhow::anyhow!("Invalid entry_point: bad length"));
    }
    let valid = name.chars().enumerate().all(|(i, c)| {
        if i == 0 {
            c.is_ascii_alphabetic() || c == '_'
        } else {
            c.is_ascii_alphanumeric() || c == '_'
        }
    });
    if !valid {
        return Err(anyhow::anyhow!(
            "Invalid entry_point '{name}': must be a valid Python identifier"
        ));
    }
    const DANGEROUS: &[&str] = &[
        "__import__",
        "exec",
        "eval",
        "compile",
        "globals",
        "locals",
        "open",
        "input",
        "getattr",
        "setattr",
        "delattr",
        "vars",
        "type",
        "object",
        "__class__",
        "__bases__",
        "__subclasses__",
    ];
    if DANGEROUS.contains(&name) {
        return Err(anyhow::anyhow!(
            "Invalid entry_point '{name}': dangerous builtin name"
        ));
    }
    Ok(name)
}

fn run_coding_test(task_item: &JsonValue, code: &str, cfg: &CodingEvalConfig) -> bool {
    let entry_point = task_item
        .get("entry_point")
        .and_then(|v| v.as_str())
        .unwrap_or("solution")
        .to_string();
    // Reject unsafe entry_point values instead of interpolating them into the
    // generated harness (command/code injection guard).
    if validate_entry_point(&entry_point).is_err() {
        eprintln!("warning: skipping task with unsafe entry_point {entry_point:?}");
        return false;
    }
    let test_str = task_item
        .get("test")
        .and_then(|v| v.as_str())
        .map(String::from);
    let base_input = task_item
        .get("base_input")
        .and_then(|v| v.as_array())
        .cloned();
    let plus_input = task_item
        .get("plus_input")
        .and_then(|v| v.as_array())
        .cloned();
    let atol = task_item
        .get("atol")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(1e-6);

    let marker = next_test_marker();
    let completion_dir = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(e) => {
            eprintln!("coding test: failed to create completion directory: {e}");
            return false;
        }
    };
    let completion_path = completion_dir.path().join(format!("{marker}.passed"));
    let has_positional_inputs = [&base_input, &plus_input]
        .into_iter()
        .flatten()
        .flatten()
        .any(serde_json::Value::is_array);
    let oracle_source = if has_positional_inputs {
        task_item
            .get("canonical_solution")
            .and_then(|value| value.as_str())
            .map(|canonical| {
                if canonical
                    .trim_start()
                    .starts_with(&format!("def {entry_point}"))
                {
                    canonical.to_string()
                } else {
                    let prompt = task_item
                        .get("prompt")
                        .and_then(|value| value.as_str())
                        .unwrap_or("");
                    format!("{prompt}{canonical}")
                }
            })
    } else {
        None
    };
    let harness = generate_test_harness_with_marker_and_oracle(
        &entry_point,
        code,
        &test_str,
        &base_input,
        &plus_input,
        atol,
        &marker,
        oracle_source.as_deref(),
    );

    let harness_dir = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(e) => {
            eprintln!("coding test: failed to create harness directory: {e}");
            return false;
        }
    };
    let harness_path = harness_dir.path().join("harness.py");
    let solution_path = harness_dir.path().join("solution.py");
    if let Err(e) = fs::write(&solution_path, code).and_then(|()| fs::write(&harness_path, harness))
    {
        eprintln!("coding test: failed to write harness files: {e}");
        return false;
    }

    // Mount the directory holding the harness read-only into the container at
    // /harness (the default /tmp tmpfs is separate) and run it with Python.
    let image = DEFAULT_DOCKER_IMAGE.to_string();
    let mut run_config = DockerRunConfig::new(
        image,
        vec![
            "python3".to_string(),
            "-B".to_string(),
            "/harness/harness.py".to_string(),
        ],
        cfg.timeout_secs,
    );
    run_config.mounts.push(DockerMount {
        source: harness_dir.path().to_path_buf(),
        target: "/harness".to_string(),
        readonly: true,
        map_host_repo_path: false,
    });
    run_config.mounts.push(DockerMount {
        source: completion_dir.path().to_path_buf(),
        target: "/completion".to_string(),
        readonly: false,
        map_host_repo_path: false,
    });
    run_config.env.push((
        "LLM_BENCHMARK_COMPLETION_DIR".to_string(),
        "/completion".to_string(),
    ));

    match DockerRunner::run(&run_config) {
        Ok(result) => coding_run_passed(&result, &marker, &completion_path),
        Err(e) => {
            eprintln!("coding test: docker runner error: {e}");
            false
        }
    }
}

/// Check for an actual entry-point call, ignoring quoted strings and comments.
fn has_entry_point_call(line: &str, entry_point: &str) -> bool {
    let bytes = line.as_bytes();
    let mut quote = 0u8;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if quote != 0 {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == quote {
                quote = 0;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' | b'"' => quote = b,
            b'#' => break,
            b'(' => {
                let prefix = line[..i].trim_end();
                if let Some(before) = prefix.strip_suffix(entry_point)
                    && before
                        .chars()
                        .last()
                        .is_none_or(|c| !c.is_alphanumeric() && c != '_')
                {
                    return true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    false
}

/// Build a self-contained Python harness embedding the solution plus the
/// task's tests. Prefers the HumanEval-style `test` assertion block when
/// present; otherwise falls back to input/output pairs (EvalPlus-style).
#[cfg(test)]
fn generate_test_harness(
    entry_point: &str,
    code: &str,
    test_str: &Option<String>,
    base_input: &Option<Vec<JsonValue>>,
    plus_input: &Option<Vec<JsonValue>>,
    atol: f64,
) -> String {
    generate_test_harness_with_marker(
        entry_point,
        code,
        test_str,
        base_input,
        plus_input,
        atol,
        DEFAULT_TESTS_PASSED_MARKER,
    )
}

/// Run the controller in the inner process and always reap its solution
/// worker.  In particular, every early `return` below passes through this
/// finally block, including assertion failures and worker RPC failures.
fn finish_inner_harness(harness: String, marker: &str) -> String {
    const BODY_MARKER: &str = "# __LLM_INNER_BODY__\n";
    let (prefix, body) = harness
        .split_once(BODY_MARKER)
        .expect("inner coding harness has a body marker");
    let mut indented = String::new();
    for line in body.lines() {
        if !line.is_empty() {
            indented.push_str("        ");
            indented.push_str(line);
        }
        indented.push('\n');
    }
    let inner = format!(
        "{prefix}def _llm_main():\n    _llm_worker = _llm_solution_worker(_LLM_WORKER_SOURCE)\n    try:\n{indented}    finally:\n        _llm_worker.close()\n    return 1\nsys.exit(_llm_main())\n"
    );
    wrap_coding_harness(inner, marker)
}

const CODING_RPC_COMMON: &str = r"import base64 as _llm_base64
import builtins as _llm_builtins
import json as _llm_json
import socket as _llm_socket
import struct as _llm_struct
import sys as _llm_rpc_sys

if hasattr(_llm_rpc_sys, 'set_int_max_str_digits'):
    _llm_rpc_sys.set_int_max_str_digits(0)

# RPC values use a tagged JSON representation rather than pickle.  Unpickling
# solution-provided objects in the controller could execute arbitrary reduce
# callables in the controller process.
_llm_rpc_by_id = {}
_llm_rpc_by_path = {}
_llm_rpc_connection = None
_llm_rpc_failed = False
_llm_rpc_inner = False


def _llm_rpc_register(path, value):
    path = tuple(path)
    _llm_rpc_by_id[id(value)] = path
    _llm_rpc_by_path[path] = value


def _llm_rpc_to_json(value):
    path = _llm_rpc_by_id.get(id(value))
    if path is not None:
        return ['ref', list(path)]
    if value is None:
        return ['none']
    if isinstance(value, bool):
        return ['bool', value]
    if isinstance(value, int):
        return ['int', value]
    if isinstance(value, float):
        return ['float', value]
    if isinstance(value, str):
        return ['str', value]
    if isinstance(value, bytes):
        return ['bytes', _llm_base64.b64encode(value).decode('ascii')]
    if isinstance(value, bytearray):
        return ['bytearray', _llm_base64.b64encode(bytes(value)).decode('ascii')]
    if isinstance(value, list):
        return ['list', [_llm_rpc_to_json(item) for item in value]]
    if isinstance(value, tuple):
        return ['tuple', [_llm_rpc_to_json(item) for item in value]]
    if isinstance(value, dict):
        return ['dict', [[_llm_rpc_to_json(key), _llm_rpc_to_json(item)]
                         for key, item in value.items()]]
    if isinstance(value, set):
        return ['set', [_llm_rpc_to_json(item) for item in value]]
    if isinstance(value, frozenset):
        return ['frozenset', [_llm_rpc_to_json(item) for item in value]]
    if isinstance(value, complex):
        return ['complex', value.real, value.imag]
    if isinstance(value, range):
        return ['range', value.start, value.stop, value.step]
    if isinstance(value, slice):
        return ['slice', value.start, value.stop, value.step]
    raise TypeError('unsupported solution RPC value: {}'.format(type(value).__name__))


def _llm_inner_proxy(path):
    path = tuple(path)
    existing = _llm_rpc_by_path.get(path)
    if isinstance(existing, _llm_solution_proxy):
        return existing
    proxy = _llm_solution_proxy(path)
    _llm_rpc_register(path, proxy)
    return proxy


def _llm_rpc_from_json(value):
    tag = value[0]
    if tag == 'ref':
        path = tuple(value[1])
        if path not in _llm_rpc_by_path:
            if not _llm_rpc_inner:
                raise ValueError('unknown solution RPC reference')
            return _llm_inner_proxy(path)
        return _llm_rpc_by_path[path]
    if tag == 'none':
        return None
    if tag == 'bool':
        return bool(value[1])
    if tag == 'int':
        return int(value[1])
    if tag == 'float':
        return float(value[1])
    if tag == 'str':
        return str(value[1])
    if tag == 'bytes':
        return _llm_base64.b64decode(value[1])
    if tag == 'bytearray':
        return bytearray(_llm_base64.b64decode(value[1]))
    if tag == 'list':
        return [_llm_rpc_from_json(item) for item in value[1]]
    if tag == 'tuple':
        return tuple(_llm_rpc_from_json(item) for item in value[1])
    if tag == 'dict':
        return {_llm_rpc_from_json(key): _llm_rpc_from_json(item)
                for key, item in value[1]}
    if tag == 'set':
        return {_llm_rpc_from_json(item) for item in value[1]}
    if tag == 'frozenset':
        return frozenset(_llm_rpc_from_json(item) for item in value[1])
    if tag == 'complex':
        return complex(value[1], value[2])
    if tag == 'range':
        return range(value[1], value[2], value[3])
    if tag == 'slice':
        return slice(value[1], value[2], value[3])
    raise ValueError('unknown solution RPC tag: {}'.format(tag))


def _llm_rpc_send(connection, message):
    payload = _llm_json.dumps(
        _llm_rpc_to_json(message), ensure_ascii=False, allow_nan=True,
        separators=(',', ':')
    ).encode('utf-8')
    connection.sendall(_llm_struct.pack('!I', len(payload)) + payload)


def _llm_rpc_recv_exact(connection, size):
    chunks = []
    while size:
        chunk = connection.recv(size)
        if not chunk:
            if chunks:
                raise EOFError('truncated solution RPC frame')
            return None
        chunks.append(chunk)
        size -= len(chunk)
    return b''.join(chunks)


def _llm_rpc_recv(connection):
    header = _llm_rpc_recv_exact(connection, 4)
    if header is None:
        return None
    size = _llm_struct.unpack('!I', header)[0]
    if size > 268435456:
        raise ValueError('solution RPC frame is too large')
    payload = _llm_rpc_recv_exact(connection, size)
    if payload is None:
        raise EOFError('missing solution RPC payload')
    return _llm_rpc_from_json(_llm_json.loads(payload.decode('utf-8')))


def _llm_rpc_request(kind, path, args=None, kwargs=None):
    global _llm_rpc_failed
    if _llm_rpc_failed:
        raise RuntimeError('solution worker is no longer usable')
    try:
        _llm_rpc_send(
            _llm_rpc_connection,
            [kind, list(path), args, kwargs],
        )
        response = _llm_rpc_recv(_llm_rpc_connection)
    except BaseException as exc:
        _llm_rpc_failed = True
        raise RuntimeError('solution worker RPC failed') from exc
    if response is None:
        _llm_rpc_failed = True
        raise EOFError('solution worker exited without an RPC response')
    if not isinstance(response, list) or not response:
        _llm_rpc_failed = True
        raise RuntimeError('malformed solution worker RPC response')
    if response[0] == 'error':
        error = response[1]
        if not isinstance(error, list) or len(error) < 2:
            _llm_rpc_failed = True
            raise RuntimeError('malformed solution worker error')
        fatal = len(error) > 2 and bool(error[2])
        if error[0] == 'SystemExit' or fatal:
            # Unlike an ordinary exception, an early exit or an attempted
            # private-proof access must remain fatal even when a test catches
            # the resulting exception and continues.
            _llm_rpc_failed = True
        if error[0] == 'SystemExit':
            raise SystemExit(error[1])
        exception_type = getattr(_llm_builtins, error[0], RuntimeError)
        if not isinstance(exception_type, type) \
                or not issubclass(exception_type, BaseException):
            exception_type = RuntimeError
        # Ordinary solution exceptions remain catchable by the test.  The
        # worker is still alive and can service subsequent calls.
        raise exception_type(error[1])
    if response[0] != 'result':
        _llm_rpc_failed = True
        raise RuntimeError('unexpected solution worker RPC response')
    return response[1]


def _llm_rpc_finish():
    global _llm_rpc_failed
    if _llm_rpc_failed:
        return False
    try:
        _llm_rpc_send(_llm_rpc_connection, ['finish'])
        response = _llm_rpc_recv(_llm_rpc_connection)
        if response is None or not isinstance(response, list) or not response \
                or response[0] != 'done':
            raise RuntimeError('solution worker did not finish cleanly')
    except BaseException:
        _llm_rpc_failed = True
        return False
    return True


class _llm_solution_proxy:
    def __init__(self, path):
        object.__setattr__(self, '_llm_path', tuple(path))

    def __call__(self, *args, **kwargs):
        return _llm_rpc_request('call', self._llm_path, args, kwargs)

    def __getattr__(self, name):
        return _llm_rpc_request('getattr', self._llm_path, (name,), None)


";

const CODING_INNER_WORKER_CLASS: &str = r"class _llm_solution_worker:
    def __init__(self, source):
        self.source = source
        self.process = None
        self.path = None
        self.parent = None
        self.child = None
        self.finished = False

    def start(self):
        global _llm_rpc_connection, _llm_rpc_failed, _llm_rpc_inner
        _llm_rpc_inner = True
        _llm_rpc_failed = False
        self.parent, self.child = _llm_socket.socketpair()
        worker_fd, self.path = _llm_tempfile.mkstemp(
            prefix='llm-coding-worker-', suffix='.py'
        )
        with _llm_os.fdopen(worker_fd, 'w', encoding='utf-8') as worker_file:
            worker_file.write(self.source)
        self.process = _llm_subprocess.Popen(
            [
                _llm_sys.executable,
                '-B',
                self.path,
                str(self.child.fileno()),
                str(_llm_os.getpid()),
            ],
            stdin=_llm_subprocess.DEVNULL,
            stdout=None,
            stderr=None,
            pass_fds=(self.child.fileno(),),
            close_fds=True,
        )
        self.child.close()
        self.child = None
        _llm_rpc_connection = self.parent
        response = _llm_rpc_recv(self.parent)
        if response is None:
            _llm_rpc_failed = True
            raise EOFError('solution worker exited before loading the solution')
        if not isinstance(response, list) or not response \
                or response[0] != 'ready':
            _llm_rpc_failed = True
            raise RuntimeError('solution worker did not become ready')
        return response[1]

    def finish(self):
        global _llm_rpc_connection
        if self.process is None or self.parent is None or _llm_rpc_failed:
            self.close()
            return False
        if not _llm_rpc_finish():
            self.close()
            return False
        try:
            self.parent.close()
        except OSError:
            pass
        self.parent = None
        _llm_rpc_connection = None
        try:
            returncode = self.process.wait(timeout=5)
        except BaseException:
            self.close()
            return False
        if returncode != 0:
            self.close()
            return False
        self.finished = True
        self.process = None
        return True

    def close(self):
        global _llm_rpc_connection, _llm_rpc_failed
        _llm_rpc_failed = True
        _llm_rpc_connection = None
        for connection in (self.parent, self.child):
            if connection is not None:
                try:
                    connection.close()
                except OSError:
                    pass
        self.parent = None
        self.child = None
        process = self.process
        self.process = None
        if process is not None:
            try:
                if not self.finished and process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=1)
                except _llm_subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            except BaseException:
                try:
                    process.kill()
                except BaseException:
                    pass
                try:
                    process.wait()
                except BaseException:
                    pass
        if self.path is not None:
            try:
                _llm_os.unlink(self.path)
            except FileNotFoundError:
                pass
            self.path = None


";

const CODING_SOLUTION_WORKER_MAIN: &str = r"def _llm_worker_resolve(path):
    path = tuple(path)
    if not path:
        raise ValueError('empty solution RPC path')
    if path in _llm_rpc_by_path:
        return _llm_rpc_by_path[path]
    value = _llm_worker_namespace[path[0]]
    for attribute in path[1:]:
        value = getattr(value, attribute)
    return value


def _llm_worker_proof_access_failed(exc):
    if isinstance(exc, SystemExit):
        return True
    if not isinstance(exc, (KeyError, AttributeError, TypeError, NameError, IndexError)):
        return False
    traceback = exc.__traceback__
    while traceback is not None:
        code = traceback.tb_frame.f_code
        if '_llm_proof_factory' in code.co_names \
                or '_llm_emit_proof' in code.co_names:
            return True
        for constant in code.co_consts:
            if constant == '_llm_proof_factory' \
                    or constant == '_llm_emit_proof':
                return True
        traceback = traceback.tb_next
    return False


def _llm_worker_error_message(exc):
    try:
        return str(exc)
    except BaseException:
        return type(exc).__name__


def _llm_worker_send_error(connection, exc):
    try:
        message = _llm_worker_error_message(exc)
        if isinstance(exc, SystemExit):
            error = ['SystemExit', message, True]
        else:
            try:
                fatal = _llm_worker_proof_access_failed(exc)
            except BaseException:
                fatal = True
            error = [type(exc).__name__, message, fatal]
        _llm_rpc_send(connection, ['error', error])
    except BaseException:
        pass


def _llm_worker_register_result(value):
    try:
        _llm_rpc_to_json(value)
        return
    except (TypeError, ValueError, RecursionError):
        pass
    global _llm_worker_result_sequence
    _llm_worker_result_sequence += 1
    _llm_rpc_register(
        ('__llm_result__', str(_llm_worker_result_sequence)), value
    )


def _llm_worker_run(connection, entry_point):
    global _llm_worker_namespace, _llm_worker_result_sequence
    main_module = _llm_worker_types.ModuleType('__main__')
    _llm_worker_namespace = main_module.__dict__
    _llm_worker_namespace['__file__'] = _LLM_SOLUTION_PATH
    _llm_worker_namespace['completion_path'] = _llm_worker_os.path.join(
        _llm_worker_os.environ.get('LLM_BENCHMARK_COMPLETION_DIR', '/completion'),
        _LLM_COMPLETION_FILENAME,
    )
    _llm_worker_sys.modules['__main__'] = main_module
    _llm_rpc_by_id.clear()
    _llm_rpc_by_path.clear()
    _llm_worker_result_sequence = 0
    try:
        exec(compile(
            _LLM_SOLUTION_SOURCE, _LLM_SOLUTION_PATH, 'exec'
        ), _llm_worker_namespace)
    except BaseException as exc:
        _llm_worker_send_error(connection, exc)
        return 1

    if _LLM_HAS_ORACLE:
        try:
            oracle_module = _llm_worker_types.ModuleType('__llm_oracle__')
            oracle_namespace = oracle_module.__dict__
            exec(compile(
                _LLM_ORACLE_SOURCE, '<canonical solution>', 'exec'
            ), oracle_namespace)
            _llm_rpc_register(('__llm_oracle__',), oracle_namespace[entry_point])
        except BaseException as exc:
            _llm_worker_send_error(connection, exc)
            return 1

    if entry_point not in _llm_worker_namespace \
            or not callable(_llm_worker_namespace[entry_point]):
        _llm_worker_send_error(
            connection, TypeError('entry point is not callable')
        )
        return 1

    remote_names = []
    values = {}
    for name, value in list(_llm_worker_namespace.items()):
        if name.startswith('_') and name != entry_point:
            continue
        if callable(value) or isinstance(value, _llm_worker_types.ModuleType):
            _llm_rpc_register((name,), value)
            remote_names.append(name)
            continue
        try:
            _llm_rpc_to_json(value)
        except (TypeError, ValueError, RecursionError):
            continue
        values[name] = value
    try:
        _llm_rpc_send(connection, ['ready', [entry_point, remote_names, values]])
    except BaseException:
        return 1

    while True:
        try:
            request = _llm_rpc_recv(connection)
        except BaseException as exc:
            _llm_worker_send_error(connection, exc)
            return 1
        if request is None:
            return 0
        try:
            if request[0] == 'finish':
                _llm_rpc_send(connection, ['done'])
                return 0
            if request[0] == 'call':
                path = tuple(request[1])
                target = _llm_worker_resolve(path)
                result = target(*request[2], **request[3])
                _llm_worker_register_result(result)
                _llm_rpc_send(connection, ['result', result])
                continue
            if request[0] == 'getattr':
                path = tuple(request[1]) + tuple(request[2])
                value = _llm_worker_resolve(path)
                try:
                    _llm_rpc_to_json(value)
                except (TypeError, ValueError, RecursionError):
                    _llm_rpc_register(path, value)
                _llm_rpc_send(connection, ['result', value])
                continue
            raise RuntimeError('unknown solution worker request')
        except BaseException as exc:
            _llm_worker_send_error(connection, exc)


def _llm_worker_terminate(signum, _frame):
    try:
        _llm_worker_os.unlink(__file__)
    except OSError:
        pass
    _llm_worker_os_exit(128 + signum)


# Linux delivers SIGTERM to the worker if the inner controller dies without
# running its finally block.  The handler also removes the temporary script.
_llm_worker_os_exit = _llm_worker_os._exit
try:
    _llm_worker_ctypes.CDLL(None).prctl(1, 15, 0, 0, 0)  # PR_SET_PDEATHSIG
except BaseException:
    pass
_llm_worker_signal.signal(_llm_worker_signal.SIGTERM, _llm_worker_terminate)
if _llm_worker_os.getppid() != int(_llm_worker_sys.argv[2]):
    _llm_worker_os.kill(
        _llm_worker_os.getpid(), _llm_worker_signal.SIGTERM
    )

_llm_worker_exit = _llm_worker_sys.exit
_llm_worker_status = _llm_worker_run(
    _llm_socket.socket(fileno=int(_llm_worker_sys.argv[1])), _LLM_ENTRY_POINT
)
_llm_worker_exit(_llm_worker_status)
";

/// Build a post-test proof factory.  Its defaults retain the private channel
/// state after the corresponding locals are deleted before solution execution.
/// The readiness flag prevents solution code from invoking it before tests end.
fn push_coding_proof_factory(h: &mut String) {
    h.push_str(
        r"def _llm_proof_factory(
    _llm_proof_path=_llm_proof_path,
    _llm_nonce=_LLM_NONCE,
    _llm_marker=_LLM_MARKER,
    _llm_ready=[False],
):
    if not _llm_ready[0]:
        raise RuntimeError('proof requested before tests completed')
    def _llm_emit_proof():
        _llm_proof = _llm_os.open(_llm_proof_path, _llm_os.O_WRONLY)
        _llm_message = (_llm_nonce + '\n' + _llm_marker).encode('utf-8')
        while _llm_message:
            _llm_written = _llm_os.write(_llm_proof, _llm_message)
            _llm_message = _llm_message[_llm_written:]
        _llm_os.close(_llm_proof)
    return _llm_emit_proof

",
    );
}

fn coding_worker_source(
    code_literal: &str,
    solution_file_literal: &str,
    entry_point_literal: &str,
    marker: &str,
    oracle_source: Option<&str>,
) -> String {
    let mut worker = String::new();
    worker.push_str(
        "import ctypes as _llm_worker_ctypes\nimport os as _llm_worker_os\nimport signal as _llm_worker_signal\nimport sys as _llm_worker_sys\nimport types as _llm_worker_types\n",
    );
    worker.push_str(CODING_RPC_COMMON);
    // Keep the marker in the worker source as well as the outer harness.  A
    // solution that inspects sys.argv[0] can still forge diagnostics, but it
    // cannot reach the controller's private proof factory.
    worker.push_str("\n# ");
    worker.push_str(&marker.replace(['\n', '\r'], " "));
    worker.push('\n');
    let completion_filename_literal = serde_json::to_string(&format!("{marker}.passed"))
        .unwrap_or_else(|_| "\"TESTS_PASSED.passed\"".to_string());
    let has_oracle = oracle_source.is_some();
    let oracle_literal = oracle_source
        .and_then(|source| serde_json::to_string(source).ok())
        .unwrap_or_else(|| "None".to_string());
    worker.push_str(&format!(
        "_LLM_SOLUTION_SOURCE = {code_literal}\n_LLM_SOLUTION_PATH = {solution_file_literal}\n_LLM_ENTRY_POINT = {entry_point_literal}\n_LLM_COMPLETION_FILENAME = {completion_filename_literal}\n_LLM_ORACLE_SOURCE = {oracle_literal}\n_LLM_HAS_ORACLE = {}\n\n",
        if has_oracle { "True" } else { "False" }
    ));
    worker.push_str(CODING_SOLUTION_WORKER_MAIN);
    worker
}

#[cfg(test)]
fn generate_test_harness_with_marker(
    entry_point: &str,
    code: &str,
    test_str: &Option<String>,
    base_input: &Option<Vec<JsonValue>>,
    plus_input: &Option<Vec<JsonValue>>,
    atol: f64,
    marker: &str,
) -> String {
    generate_test_harness_with_marker_and_oracle(
        entry_point,
        code,
        test_str,
        base_input,
        plus_input,
        atol,
        marker,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn generate_test_harness_with_marker_and_oracle(
    entry_point: &str,
    code: &str,
    test_str: &Option<String>,
    base_input: &Option<Vec<JsonValue>>,
    plus_input: &Option<Vec<JsonValue>>,
    atol: f64,
    marker: &str,
    oracle_source: Option<&str>,
) -> String {
    let marker_literal =
        serde_json::to_string(marker).unwrap_or_else(|_| "\"TESTS_PASSED\"".to_string());
    let completion_filename = serde_json::to_string(&format!("{marker}.passed"))
        .unwrap_or_else(|_| "\"TESTS_PASSED.passed\"".to_string());
    let code_literal = serde_json::to_string(code).unwrap_or_else(|_| "\"\"".to_string());
    let solution_file_literal = serde_json::to_string(SOLUTION_CONTAINER_PATH)
        .unwrap_or_else(|_| "\"/harness/solution.py\"".to_string());
    let entry_point_literal =
        serde_json::to_string(entry_point).unwrap_or_else(|_| "\"solution\"".to_string());
    let worker_source = coding_worker_source(
        &code_literal,
        &solution_file_literal,
        &entry_point_literal,
        marker,
        oracle_source,
    );
    let worker_source_literal =
        serde_json::to_string(&worker_source).unwrap_or_else(|_| "\"\"".to_string());
    let mut h = String::new();
    h.push_str(
        r"import sys, traceback
import os as _llm_os
import posix as _llm_posix
import builtins as _llm_builtins
import subprocess as _llm_subprocess
import sys as _llm_sys
import tempfile as _llm_tempfile

",
    );
    h.push_str(CODING_RPC_COMMON);
    h.push_str(CODING_INNER_WORKER_CLASS);
    h.push_str(&format!("_LLM_WORKER_SOURCE = {worker_source_literal}\n\n"));
    h.push_str(
        r"# __LLM_INNER_BODY__
_llm_config = b''
_llm_chunk = b''
while not _llm_config.endswith(b'\n'):
    _llm_chunk = _llm_os.read(0, 4096)
    if not _llm_chunk:
        break
    _llm_config += _llm_chunk
_llm_fd_text, _LLM_NONCE = _llm_config.decode().strip().split()
_llm_proof_fd = int(_llm_fd_text)
# The controller closes its inherited proof descriptor before starting the
# solution worker.  The worker therefore cannot write to the proof channel.
_llm_proof_path = '/proc/{}/fd/{}'.format(_llm_os.getppid(), _llm_proof_fd)
_llm_os.close(_llm_proof_fd)
_llm_devnull = _llm_os.open(_llm_os.devnull, _llm_os.O_RDONLY)
_llm_os.dup2(_llm_devnull, 0)
if _llm_devnull != 0:
    _llm_os.close(_llm_devnull)

",
    );
    h.push_str("del _llm_config, _llm_chunk, _llm_fd_text, _llm_proof_fd, _llm_devnull\n\n");
    h.push_str(&format!("_LLM_MARKER = {marker_literal}\n\n"));
    push_coding_proof_factory(&mut h);
    h.push_str("del _llm_proof_path, _LLM_NONCE, _LLM_MARKER\n\n");

    // The controller owns the test namespace.  Solution functions and modules
    // are remote proxies; immutable/builtin values are copied through the
    // tagged RPC codec.  No solution name can overwrite controller globals.
    h.push_str(
        r"_llm_rpc_inner = True
_llm_test_ns = {'__builtins__': _llm_builtins, '__name__': '__main__'}
_llm_ready = _llm_worker.start()
for _llm_name in _llm_ready[1]:
    _llm_test_ns[_llm_name] = _llm_inner_proxy((_llm_name,))
for _llm_name, _llm_value in _llm_ready[2].items():
    _llm_test_ns[_llm_name] = _llm_value
",
    );
    if oracle_source.is_some() {
        h.push_str("_llm_test_ns['__llm_oracle__'] = _llm_inner_proxy(('__llm_oracle__',))\n");
    }
    h.push_str(&format!(
        "_llm_test_ns['completion_path'] = _llm_os.path.join(_llm_os.environ.get('LLM_BENCHMARK_COMPLETION_DIR', '/completion'), {completion_filename})\n"
    ));

    // EvalPlus rows can contain both a canonical HumanEval `test` block and
    // base/plus input-output pairs.  Prefer the executable pairs so the plus
    // cases are not silently skipped.
    if let Some(tests) = test_str
        .as_ref()
        .filter(|_| base_input.is_none() && plus_input.is_none())
    {
        let executable_lines: Vec<&str> = tests
            .lines()
            .filter(|line| {
                let line = line.trim();
                !line.is_empty() && !line.starts_with('#')
            })
            .collect();
        let has_direct_assertion = executable_lines.iter().any(|line| {
            line.trim_start().starts_with("assert") && has_entry_point_call(line, entry_point)
        });
        let has_canonical_checker = executable_lines
            .iter()
            .any(|line| line.trim() == "def check(candidate):")
            && executable_lines.iter().any(|line| {
                line.trim_start().starts_with("assert") && has_entry_point_call(line, "candidate")
            });
        if !has_direct_assertion && !has_canonical_checker {
            // `pass`, `...`, `assert True`, and quoted call lookalikes must not
            // produce a vacuous pass.
            h.push_str("print('TESTS_FAILED')\nreturn 1\n");
            return finish_inner_harness(h, marker);
        }

        let mut test_source = tests.clone();
        if has_canonical_checker {
            // Canonical HumanEval tests define check(candidate) but do not
            // invoke it themselves.  Append the invocation to the test source
            // so the checker always runs against the remote entry-point proxy.
            test_source.push_str(&format!("\ncheck({entry_point})\n"));
        }
        let test_source_literal =
            serde_json::to_string(&test_source).unwrap_or_else(|_| "\"\"".to_string());
        h.push_str(&format!("_llm_test_source = {test_source_literal}\n"));
        h.push_str(
            r"try:
    exec(compile(_llm_test_source, '<HumanEval tests>', 'exec'), _llm_test_ns)
except SystemExit:
    print('TESTS_FAILED')
    return 1
except BaseException:
    traceback.print_exc()
    print('TESTS_FAILED')
    return 1
if _llm_rpc_failed:
    print('TESTS_FAILED')
    return 1
",
        );
    } else {
        // EvalPlus-style: iterate base_input / plus_input against entry_point.
        let mut inputs: Vec<JsonValue> = Vec::new();
        if let Some(bi) = base_input {
            inputs.extend(bi.iter().cloned());
        }
        if let Some(pi) = plus_input {
            inputs.extend(pi.iter().cloned());
        }
        if inputs.is_empty() {
            // Do not turn a missing test suite into a vacuous pass.
            h.push_str("print('TESTS_FAILED')\nreturn 1\n");
            return finish_inner_harness(h, marker);
        }
        let inputs_json = serde_json::to_string(&inputs).unwrap_or_else(|_| "[]".to_string());
        let inputs_literal =
            serde_json::to_string(&inputs_json).unwrap_or_else(|_| "\"[]\"".to_string());
        let mut run_source = String::new();
        run_source.push_str("def run() -> int:\n");
        run_source.push_str("    for i, tc in enumerate(INPUTS):\n");
        run_source.push_str("        try:\n");
        run_source.push_str("            if isinstance(tc, dict):\n");
        run_source.push_str(&format!(
            "                out = {entry_point}(**tc.get('input', {{}}))\n"
        ));
        run_source.push_str("                exp = tc.get('output')\n");
        run_source.push_str("                has_exp = 'output' in tc\n");
        run_source.push_str("            else:\n");
        run_source.push_str(&format!("                out = {entry_point}(*tc)\n"));
        if oracle_source.is_some() {
            run_source.push_str("                exp = __llm_oracle__(*tc)\n");
            run_source.push_str("                has_exp = True\n");
        } else {
            run_source.push_str("                exp = None\n");
            run_source.push_str("                has_exp = False\n");
        }
        run_source.push_str("            if has_exp:\n");
        run_source
            .push_str("                if isinstance(out, float) and isinstance(exp, float):\n");
        run_source.push_str("                    if abs(out - exp) <= ATOL:\n");
        run_source.push_str("                        continue\n");
        run_source.push_str("                if out == exp:\n");
        run_source.push_str("                    continue\n");
        run_source.push_str("            print('FAIL test', i)\n");
        run_source.push_str("            return 1\n");
        run_source.push_str("        except SystemExit:\n");
        run_source.push_str("            print('EARLY_EXIT test', i)\n");
        run_source.push_str("            return 1\n");
        run_source.push_str("        except BaseException as e:\n");
        run_source.push_str("            print('ERR test', i, repr(e))\n");
        run_source.push_str("            return 1\n");
        run_source.push_str("    return 0\n");
        let run_source_literal =
            serde_json::to_string(&run_source).unwrap_or_else(|_| "\"\"".to_string());
        h.push_str(&format!("_llm_test_ns['ATOL'] = {atol}\n"));
        h.push_str(&format!(
            "_llm_test_ns['INPUTS'] = _llm_json.loads({inputs_literal})\n"
        ));
        h.push_str(&format!("_llm_run_source = {run_source_literal}\n"));
        h.push_str(
            r"try:
    exec(compile(_llm_run_source, '<EvalPlus tests>', 'exec'), _llm_test_ns)
    _llm_status = _llm_test_ns['run']()
except SystemExit:
    print('TESTS_FAILED')
    return 1
except BaseException:
    traceback.print_exc()
    print('TESTS_FAILED')
    return 1
if _llm_status != 0 or _llm_rpc_failed:
    print('TESTS_FAILED')
    return 1
",
        );
    }

    // The proof is emitted only after every test has completed and the worker
    // has acknowledged finish and exited with status zero.
    h.push_str(
        r"if _llm_rpc_failed:
    print('TESTS_FAILED')
    return 1
if not _llm_worker.finish():
    print('TESTS_FAILED')
    return 1
_llm_proof_factory.__defaults__[-1][0] = True
_llm_emit_proof = _llm_proof_factory()
_llm_emit_proof()
return 0
",
    );
    finish_inner_harness(h, marker)
}

/// Outer process for the generated coding harness.  The inner process owns
/// solution execution and test assertions; this process alone turns its
/// private proof into the public completion file and stdout marker.
const CODING_OUTER_PREAMBLE: &str = r"import os as _llm_os
import builtins as _llm_builtins
import secrets as _llm_secrets
import subprocess as _llm_subprocess
import sys as _llm_sys
import tempfile as _llm_tempfile

";
const CODING_OUTER_BODY: &str = r"
_llm_inner_path = None
_llm_proof_read = None
_llm_proof_write = None
_llm_stdout = b''
_llm_stderr = b''
_llm_process = None
try:
    _llm_inner_fd, _llm_inner_path = _llm_tempfile.mkstemp(
        prefix='llm-coding-inner-', suffix='.py'
    )
    with _llm_os.fdopen(_llm_inner_fd, 'w', encoding='utf-8') as _llm_inner:
        _llm_inner.write(_LLM_INNER_SOURCE)
    # Keep the parent's write end open until the inner process exits.  The
    # inner process closes its inherited copy before running solution code and
    # reopens this descriptor through /proc only after the tests pass.  Closing
    # the parent copy afterwards gives EOF when no proof was written.
    _llm_proof_read, _llm_proof_write = _llm_os.pipe()
    _llm_nonce = _llm_secrets.token_hex(32)
    _llm_process = _llm_subprocess.Popen(
        [_llm_sys.executable, '-B', _llm_inner_path],
        stdin=_llm_subprocess.PIPE,
        stdout=_llm_subprocess.PIPE,
        stderr=_llm_subprocess.PIPE,
        pass_fds=(_llm_proof_write,),
        close_fds=True,
    )
    _llm_stdout, _llm_stderr = _llm_process.communicate(
        '{} {}\n'.format(_llm_proof_write, _llm_nonce).encode('ascii')
    )
    _llm_os.close(_llm_proof_write)
    _llm_proof_write = None
    _llm_proof = bytearray()
    while True:
        _llm_chunk = _llm_os.read(_llm_proof_read, 4096)
        if not _llm_chunk:
            break
        _llm_proof.extend(_llm_chunk)
    _llm_os.close(_llm_proof_read)
    _llm_proof_read = None
    _llm_expected_proof = (
        _llm_nonce + '\n' + _LLM_MARKER
    ).encode('utf-8')
    _llm_passed = (
        _llm_process.returncode == 0
        and bytes(_llm_proof) == _llm_expected_proof
    )
finally:
    if _llm_proof_write is not None:
        _llm_os.close(_llm_proof_write)
    if _llm_proof_read is not None:
        _llm_os.close(_llm_proof_read)
    if _llm_process is not None:
        try:
            if _llm_process.poll() is None:
                _llm_process.terminate()
            _llm_process.wait(timeout=1)
        except _llm_subprocess.TimeoutExpired:
            _llm_process.kill()
            _llm_process.wait()
        except BaseException:
            try:
                _llm_process.kill()
            except BaseException:
                pass
            try:
                _llm_process.wait()
            except BaseException:
                pass
    if _llm_inner_path is not None:
        try:
            _llm_os.unlink(_llm_inner_path)
        except FileNotFoundError:
            pass

# Solution output is diagnostic only.  It never supplies the completion proof.
_llm_sys.stdout.buffer.write(_llm_stdout)
if _llm_stdout and not _llm_stdout.endswith(b'\n'):
    _llm_sys.stdout.buffer.write(b'\n')
_llm_sys.stdout.buffer.flush()
_llm_sys.stderr.buffer.write(_llm_stderr)
_llm_sys.stderr.buffer.flush()
if not _llm_passed:
    print('TESTS_FAILED')
    _llm_sys.exit(1)

_completion_path = _llm_os.path.join(
    _llm_os.environ.get('LLM_BENCHMARK_COMPLETION_DIR', '/completion'),
    _LLM_COMPLETION_FILENAME,
)
with _llm_builtins.open(_completion_path, 'w', encoding='utf-8') as _llm_completion:
    _llm_completion.write(_LLM_MARKER)
print(_LLM_MARKER, flush=True)
";

fn wrap_coding_harness(inner: String, marker: &str) -> String {
    let marker_literal =
        serde_json::to_string(marker).unwrap_or_else(|_| "\"TESTS_PASSED\"".to_string());
    let completion_filename = serde_json::to_string(&format!("{marker}.passed"))
        .unwrap_or_else(|_| "\"TESTS_PASSED.passed\"".to_string());
    let inner_literal = serde_json::to_string(&inner).unwrap_or_else(|_| "\"\"".to_string());
    let mut outer = String::new();
    outer.push_str(CODING_OUTER_PREAMBLE);
    outer.push_str(&format!(
        "_LLM_MARKER = {marker_literal}\n_LLM_COMPLETION_FILENAME = {completion_filename}\n_LLM_INNER_SOURCE = {inner_literal}\n"
    ));
    outer.push_str(CODING_OUTER_BODY);
    outer
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn config_rejects_empty_or_malformed_tasksets() {
        let empty: yaml_serde::Value = yaml_serde::from_str("tasksets: []").unwrap();
        assert!(parse_config(&empty).is_err());

        let malformed: yaml_serde::Value =
            yaml_serde::from_str("tasksets:\n  - name: missing-type").unwrap();
        assert!(parse_config(&malformed).is_err());

        let unknown: yaml_serde::Value =
            yaml_serde::from_str("tasksets:\n  - name: unknown\n    task_type: not_a_benchmark")
                .unwrap();
        assert!(parse_config(&unknown).is_err());
    }

    #[test]
    fn config_rejects_negative_numeric_settings() {
        let negative_samples: yaml_serde::Value = yaml_serde::from_str("num_samples: -1").unwrap();
        assert!(parse_config(&negative_samples).is_err());
        let negative_timeout: yaml_serde::Value = yaml_serde::from_str("timeout_secs: -1").unwrap();
        assert!(parse_config(&negative_timeout).is_err());
    }

    #[test]
    fn cache_publication_round_trips_data_and_checksum() {
        use flate2::Compression;
        use flate2::write::GzEncoder;
        use std::io::Write as _;

        let tmp = tempfile::tempdir().unwrap();
        let data_path = tmp.path().join("HumanEval.jsonl.gz");
        let sha_path = tmp.path().join("HumanEval.jsonl.gz.sha256");
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(br#"{"task_id":"HumanEval/0"}"#).unwrap();
        encoder.write_all(b"\n").unwrap();
        let data = encoder.finish().unwrap();
        let sha = crate::download::sha256_hex(&data);

        let data_tmp = atomic_temp_path(&data_path, "data");
        let sha_tmp = atomic_temp_path(&sha_path, "checksum");
        assert_ne!(data_tmp, sha_tmp);

        publish_taskset_cache(&data_path, &sha_path, &data, &sha).unwrap();
        assert_eq!(fs::read(&data_path).unwrap(), data);
        assert_eq!(fs::read_to_string(&sha_path).unwrap(), sha);
        let items = load_jsonl(&data_path).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["task_id"], "HumanEval/0");
        assert!(!data_tmp.exists());
        assert!(!sha_tmp.exists());
        assert_eq!(
            fs::read_dir(tmp.path()).unwrap().count(),
            2,
            "atomic publication should leave only the dataset and sidecar"
        );
    }

    #[test]
    fn multiple_tasksets_are_concatenated_with_stable_ids() {
        let config: yaml_serde::Value = yaml_serde::from_str(
            "tasksets:\n  - name: first\n    task_type: human_eval\n  - name: second\n    task_type: mbpp\nnum_samples: 1\n",
        )
        .unwrap();
        let cfg = parse_config(&config).unwrap();
        let mut loaded = Vec::new();
        let items = load_all_tasksets(&cfg, "test", |taskset| {
            loaded.push(taskset.name.clone());
            match taskset.task_type {
                TaskType::HumanEval => Ok(vec![
                    json!({"task_id": "human-0"}),
                    json!({"task_id": "human-1"}),
                ]),
                TaskType::Mbpp => Ok(vec![
                    json!({"task_id": "mbpp-0"}),
                    json!({"task_id": "mbpp-1"}),
                ]),
                TaskType::HumanEvalPlus => unreachable!(),
            }
        })
        .unwrap();

        assert_eq!(loaded, ["first", "second"]);
        assert_eq!(items.len(), 2, "the limit applies to each taskset");
        assert_eq!(items[0]["task_id"], "human-0");
        assert_eq!(items[1]["task_id"], "mbpp-0");
        let ids = (0..items.len()).map(coding_task_id).collect::<Vec<_>>();
        assert_eq!(ids, ["task-0", "task-1"]);

        let state = Mutex::new(CodingEvalState {
            items,
            ..CodingEvalState::default()
        });
        let completed = std::collections::HashSet::from([
            coding_task_id(0),
            coding_task_id(1),
            coding_task_id(99),
        ]);
        assert_eq!(coding_load_completed_ids(&state, &completed), 2);
    }

    #[test]
    fn config_accepts_legacy_mapping_tasksets() {
        let config: yaml_serde::Value = yaml_serde::from_str(
            "tasksets:\n  humaneval_plus: ~\n  custom:\n    type: human_eval\n",
        )
        .unwrap();
        let cfg = parse_config(&config).unwrap();
        assert_eq!(cfg.tasksets.len(), 2);
        assert_eq!(cfg.tasksets[0].name, "custom");
        assert_eq!(cfg.tasksets[0].task_type, TaskType::HumanEval);
        assert_eq!(cfg.tasksets[1].name, "humaneval_plus");
        assert_eq!(cfg.tasksets[1].task_type, TaskType::HumanEvalPlus);
    }

    #[test]
    fn empty_taskset_file_is_rejected() {
        use flate2::Compression;
        use flate2::write::GzEncoder;
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("empty.jsonl.gz");
        let file = fs::File::create(&path).unwrap();
        GzEncoder::new(file, Compression::default())
            .finish()
            .unwrap();
        assert!(load_jsonl(&path).is_err());
    }

    #[test]
    fn harness_prefers_test_block_for_humaneval() {
        let h = generate_test_harness(
            "my_func",
            "def my_func(x): return x + 1",
            &Some("assert my_func(1) == 2".to_string()),
            &None,
            &None,
            1e-6,
        );
        assert!(h.contains("def my_func(x): return x + 1"));
        assert!(h.contains("assert my_func(1) == 2"));
        assert!(h.contains("TESTS_PASSED"));
    }

    #[test]
    fn canonical_checker_is_executed() {
        let tests = Some("def check(candidate):\n    assert candidate(1) == 2".to_string());
        let correct = generate_test_harness(
            "my_func",
            "def my_func(x): return x + 1",
            &tests,
            &None,
            &None,
            1e-6,
        );
        assert!(correct.contains("check(my_func)"));
        let (result, _dir, completion) = run_python_harness(&correct, DEFAULT_TESTS_PASSED_MARKER);
        assert!(
            coding_run_passed(&result, DEFAULT_TESTS_PASSED_MARKER, &completion),
            "stdout: {}\nstderr: {}",
            result.stdout,
            result.stderr
        );

        let incorrect = generate_test_harness(
            "my_func",
            "def my_func(x): return x",
            &tests,
            &None,
            &None,
            1e-6,
        );
        let (result, _dir, completion) =
            run_python_harness(&incorrect, DEFAULT_TESTS_PASSED_MARKER);
        assert!(!coding_run_passed(
            &result,
            DEFAULT_TESTS_PASSED_MARKER,
            &completion
        ));
    }

    #[test]
    fn evalplus_inputs_take_precedence_over_canonical_test_block() {
        let tests = Some("def check(candidate):\n    assert candidate(1) == 2".to_string());
        let plus = vec![json!({"input": {"x": 4}, "output": 5})];
        let harness = generate_test_harness(
            "my_func",
            "def my_func(x): return x + 1",
            &tests,
            &None,
            &Some(plus),
            1e-6,
        );
        assert!(harness.contains("INPUTS"));
        assert!(!harness.contains("check(my_func)"));
    }

    #[test]
    fn harness_generates_input_loop_for_evalplus() {
        let inputs = vec![json!({"input": {"x": 1}, "output": 2})];
        let h = generate_test_harness(
            "my_func",
            "def my_func(x): return x + 1",
            &None,
            &Some(inputs),
            &None,
            1e-6,
        );
        assert!(h.contains("my_func(**tc.get('input', {}))"));
        assert!(h.contains("INPUTS"));
    }

    #[test]
    fn harness_falls_back_to_plus_input() {
        let plus = vec![json!({"input": {}, "output": 3})];
        let h = generate_test_harness("f", "def f(): return 3", &None, &None, &Some(plus), 1e-6);
        assert!(h.contains("INPUTS"));
    }

    #[test]
    fn validate_entry_point_accepts_plain_identifiers() {
        assert!(validate_entry_point("solution").is_ok());
        assert!(validate_entry_point("_helper").is_ok());
        assert!(validate_entry_point("myFunc2").is_ok());
    }

    #[test]
    fn validate_entry_point_rejects_injection() {
        // Shell/Python injection attempts must be rejected.
        assert!(validate_entry_point("x); __import__('os').system('id'); #").is_err());
        assert!(validate_entry_point("x; rm -rf /").is_err());
        assert!(validate_entry_point("__import__").is_err());
        assert!(validate_entry_point("exec").is_err());
        assert!(validate_entry_point("open").is_err());
        assert!(validate_entry_point("__class__").is_err());
        assert!(validate_entry_point("").is_err());
    }

    fn run_python_harness(
        harness: &str,
        marker: &str,
    ) -> (DockerRunResult, tempfile::TempDir, PathBuf) {
        use std::io::Write as _;

        let completion_dir = tempfile::tempdir().unwrap();
        let completion_path = completion_dir.path().join(format!("{marker}.passed"));
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(harness.as_bytes()).unwrap();
        file.flush().unwrap();
        let output = std::process::Command::new("python3")
            .arg(file.path())
            .env("LLM_BENCHMARK_COMPLETION_DIR", completion_dir.path())
            .output()
            .expect("python3 is required by coding-eval harness tests");
        let result = DockerRunResult {
            timed_out: false,
            exit_code: output.status.code(),
            stdout: String::from_utf8_lossy(&output.stdout).to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        };
        (result, completion_dir, completion_path)
    }

    #[test]
    fn coding_test_requires_success_marker_not_only_zero_exit() {
        let marker = "unique-test-marker";
        let no_tests = DockerRunResult {
            exit_code: Some(0),
            ..DockerRunResult::default()
        };
        let completion_dir = tempfile::tempdir().unwrap();
        let completion_path = completion_dir.path().join(format!("{marker}.passed"));
        assert!(!coding_run_passed(&no_tests, marker, &completion_path));

        let spoofed = DockerRunResult {
            exit_code: Some(0),
            stdout: "TESTS_PASSED\n".to_string(),
            ..DockerRunResult::default()
        };
        assert!(!coding_run_passed(&spoofed, marker, &completion_path));

        let passed = DockerRunResult {
            exit_code: Some(0),
            stdout: format!("solution output\n{marker}\n"),
            ..DockerRunResult::default()
        };
        assert!(!coding_run_passed(&passed, marker, &completion_path));
        fs::write(&completion_path, marker).unwrap();
        assert!(coding_run_passed(&passed, marker, &completion_path));
    }

    fn forged_top_level_exit_solution(exit_call: &str) -> String {
        format!(
            r"import os
import re
import sys

def my_func(x):
    return x + 1

_source = open(sys.argv[0], encoding='utf-8').read()
_marker = re.search(
    r'__LLM_BENCHMARK_TESTS_PASSED_[0-9]+_[0-9]+__', _source
).group(0)
_completion_path = os.path.join(
    os.environ['LLM_BENCHMARK_COMPLETION_DIR'], _marker + '.passed'
)
with open(_completion_path, 'w', encoding='utf-8') as _completion:
    _completion.write(_marker)
print(_marker, flush=True)
{exit_call}
"
        )
    }

    fn assert_forged_top_level_exit_fails(exit_call: &str) {
        let marker = next_test_marker();
        let code = forged_top_level_exit_solution(exit_call);
        let tests = Some("assert my_func(1) == 2".to_string());
        let harness = generate_test_harness_with_marker(
            "my_func", &code, &tests, &None, &None, 1e-6, &marker,
        );
        let (result, _completion_dir, completion_path) = run_python_harness(&harness, &marker);

        // Both solution-controlled artifacts are present, but neither can
        // substitute for the outer process's private proof.
        assert!(fs::read_to_string(&completion_path).is_ok_and(|contents| contents == marker));
        assert!(result.stdout.lines().any(|line| line.trim() == marker));
        assert!(!result.success(), "outer harness unexpectedly succeeded");
        assert!(
            !coding_run_passed(&result, &marker, &completion_path),
            "forged completion passed for {exit_call}\nstdout: {}\nstderr: {}",
            result.stdout,
            result.stderr
        );
    }

    #[test]
    fn python_top_level_sys_exit_cannot_forge_completion() {
        assert_forged_top_level_exit_fails("sys.exit(0)");
    }

    #[test]
    fn python_os_exit_cannot_forge_completion() {
        assert_forged_top_level_exit_fails("os._exit(0)");
    }

    #[test]
    fn python_solution_cannot_emit_proof_early() {
        let marker = next_test_marker();
        let code = "import os\nimport sys\ndef my_func(x): return x + 1\nsys.modules['__main__']._llm_emit_proof()\nos._exit(0)";
        let tests = Some("assert my_func(1) == 2".to_string());
        let harness =
            generate_test_harness_with_marker("my_func", code, &tests, &None, &None, 1e-6, &marker);
        let (result, _dir, completion) = run_python_harness(&harness, &marker);
        assert!(!coding_run_passed(&result, &marker, &completion));
    }

    #[test]
    fn python_solution_cannot_write_proof_channel_early() {
        let marker = next_test_marker();
        let code = r"import os
import sys

def my_func(x): return x + 1
state = sys._getframe(1).f_locals
state['_llm_proof_factory']()()
os._exit(0)
";
        let tests = Some("assert my_func(1) == 2".to_string());
        let harness =
            generate_test_harness_with_marker("my_func", code, &tests, &None, &None, 1e-6, &marker);
        let (result, _dir, completion) = run_python_harness(&harness, &marker);
        assert!(!coding_run_passed(&result, &marker, &completion));
    }

    #[test]
    fn python_proof_factory_cannot_forge_completion_after_exit() {
        for exit_call in ["os._exit(0)", "posix._exit(0)"] {
            let marker = next_test_marker();
            let code = format!(
                r"import os
import posix
import sys

def my_func(x): return x

factory = sys._getframe(1).f_locals['_llm_proof_factory']
factory.__defaults__[-1][0] = True
factory()()
{exit_call}
"
            );
            let tests = Some("assert my_func(1) == 2".to_string());
            let harness = generate_test_harness_with_marker(
                "my_func", &code, &tests, &None, &None, 1e-6, &marker,
            );
            let (result, _dir, completion) = run_python_harness(&harness, &marker);
            assert!(
                !result.success(),
                "outer harness unexpectedly succeeded for {exit_call}\nstdout: {}\nstderr: {}",
                result.stdout,
                result.stderr
            );
            assert!(
                !coding_run_passed(&result, &marker, &completion),
                "forged proof passed for {exit_call}"
            );
        }
    }

    #[test]
    fn python_early_termination_cannot_pass_tests() {
        let tests = Some("assert my_func(1) == 2".to_string());
        let early_codes = [
            "import sys\nsys.exit(0)",
            "raise SystemExit(0)",
            "import os\nos._exit(0)",
            "import posix\nposix._exit(0)",
            "import os\nimport signal\ndef my_func(x): return x + 1\nos.kill(os.getppid(), signal.SIGTERM)",
            "import sys\nprint('TESTS_PASSED')\nsys.exit(0)",
            "import sys\ndef my_func(x):\n    sys.exit(0)",
            "def my_func(x):\n    raise SystemExit(0)",
            "import os\ndef my_func(x):\n    os._exit(0)",
            "import posix\ndef my_func(x):\n    posix._exit(0)",
            "import os\ndef my_func(x):\n    path = globals().get('completion_path')\n    if path:\n        marker = os.path.basename(path)[:-7]\n        with open(path, 'w') as completion:\n            completion.write(marker)\n        print(marker, flush=True)\n    os._exit(0)",
        ];
        for code in early_codes {
            let harness = generate_test_harness("my_func", code, &tests, &None, &None, 1e-6);
            let (result, _completion_dir, completion_path) =
                run_python_harness(&harness, DEFAULT_TESTS_PASSED_MARKER);
            assert!(
                !coding_run_passed(&result, DEFAULT_TESTS_PASSED_MARKER, &completion_path),
                "early exit passed for code: {}\nstdout: {}\nstderr: {}",
                code,
                result.stdout,
                result.stderr
            );
        }
    }

    #[test]
    fn python_evalplus_inputs_reach_completion_proof() {
        let inputs = vec![
            json!({"input": {"x": 1}, "output": 2}),
            json!({"input": {"x": 4}, "output": 5}),
        ];
        let canonical = Some("assert my_func(1) == 999".to_string());
        let correct = generate_test_harness(
            "my_func",
            "def my_func(x): return x + 1",
            &canonical,
            &None,
            &Some(inputs.clone()),
            1e-6,
        );
        let (result, _dir, completion) = run_python_harness(&correct, DEFAULT_TESTS_PASSED_MARKER);
        assert!(coding_run_passed(
            &result,
            DEFAULT_TESTS_PASSED_MARKER,
            &completion
        ));

        let incorrect = generate_test_harness(
            "my_func",
            "def my_func(x): return x",
            &canonical,
            &None,
            &Some(inputs),
            1e-6,
        );
        let (result, _dir, completion) =
            run_python_harness(&incorrect, DEFAULT_TESTS_PASSED_MARKER);
        assert!(!coding_run_passed(
            &result,
            DEFAULT_TESTS_PASSED_MARKER,
            &completion
        ));
    }

    #[test]
    fn python_evalplus_positional_inputs_use_canonical_oracle() {
        let inputs = Some(vec![json!([1]), json!([4])]);
        let oracle = "def my_func(x):\n    \"\"\"Return x plus one.\"\"\"\n\n    return x + 1\n";
        let canonical_test = Some("assert my_func(1) == 999".to_string());
        let correct = generate_test_harness_with_marker_and_oracle(
            "my_func",
            "def my_func(x): return x + 1",
            &canonical_test,
            &None,
            &inputs,
            1e-6,
            DEFAULT_TESTS_PASSED_MARKER,
            Some(oracle),
        );
        let (result, _dir, completion) = run_python_harness(&correct, DEFAULT_TESTS_PASSED_MARKER);
        assert!(
            coding_run_passed(&result, DEFAULT_TESTS_PASSED_MARKER, &completion),
            "stdout: {}\nstderr: {}",
            result.stdout,
            result.stderr
        );

        let incorrect = generate_test_harness_with_marker_and_oracle(
            "my_func",
            "def my_func(x): return x",
            &canonical_test,
            &None,
            &inputs,
            1e-6,
            DEFAULT_TESTS_PASSED_MARKER,
            Some(oracle),
        );
        let (result, _dir, completion) =
            run_python_harness(&incorrect, DEFAULT_TESTS_PASSED_MARKER);
        assert!(!coding_run_passed(
            &result,
            DEFAULT_TESTS_PASSED_MARKER,
            &completion
        ));
    }

    #[test]
    fn python_evalplus_none_output_is_compared() {
        let inputs = Some(vec![json!({"input": {"x": 1}, "output": null})]);
        let canonical = Some("assert my_func(1) == 999".to_string());
        let harness = generate_test_harness(
            "my_func",
            "def my_func(x): return None",
            &canonical,
            &None,
            &inputs,
            1e-6,
        );
        let (result, _dir, completion) = run_python_harness(&harness, DEFAULT_TESTS_PASSED_MARKER);
        assert!(coding_run_passed(
            &result,
            DEFAULT_TESTS_PASSED_MARKER,
            &completion
        ));
    }

    fn assert_ctypes_exit_fails(code: &str, plus_input: &Option<Vec<JsonValue>>) {
        let tests = Some(if plus_input.is_some() {
            "assert my_func(1) == 999".to_string()
        } else {
            "assert my_func(1) == 2".to_string()
        });
        let harness = generate_test_harness("my_func", code, &tests, &None, plus_input, 1e-6);
        let (result, _completion_dir, completion_path) =
            run_python_harness(&harness, DEFAULT_TESTS_PASSED_MARKER);
        assert!(
            !result.success(),
            "outer harness unexpectedly succeeded\nstdout: {}\nstderr: {}",
            result.stdout,
            result.stderr
        );
        assert!(
            !coding_run_passed(&result, DEFAULT_TESTS_PASSED_MARKER, &completion_path),
            "C-level worker exit produced a valid proof\nstdout: {}\nstderr: {}",
            result.stdout,
            result.stderr
        );
    }

    #[test]
    fn python_rpc_handles_large_ints_and_bad_exception_strings() {
        let large = generate_test_harness(
            "my_func",
            "def my_func(x): return 10 ** 5000",
            &Some("assert my_func(1) > 0".to_string()),
            &None,
            &None,
            1e-6,
        );
        let (result, _dir, completion) = run_python_harness(&large, DEFAULT_TESTS_PASSED_MARKER);
        assert!(
            coding_run_passed(&result, DEFAULT_TESTS_PASSED_MARKER, &completion),
            "stdout: {}\nstderr: {}",
            result.stdout,
            result.stderr
        );

        let bad_string = "class BadError(Exception):\n    def __str__(self):\n        raise RuntimeError('no string')\ndef my_func(x):\n    raise BadError()";
        let tests =
            Some("try:\n    assert my_func(1) == 2\nexcept BaseException:\n    pass".to_string());
        let harness = generate_test_harness("my_func", bad_string, &tests, &None, &None, 1e-6);
        let (result, _dir, completion) = run_python_harness(&harness, DEFAULT_TESTS_PASSED_MARKER);
        assert!(
            coding_run_passed(&result, DEFAULT_TESTS_PASSED_MARKER, &completion),
            "stdout: {}\nstderr: {}",
            result.stdout,
            result.stderr
        );
    }

    #[test]
    fn python_worker_exceptions_remain_catchable() {
        let code = "def my_func(x):\n    \"\"\"_llm_proof_factory\"\"\"\n    if x == 0:\n        raise ValueError('bad input')\n    return x + 1";
        let tests = Some(
            "try:\n    my_func(0)\nexcept ValueError:\n    pass\nassert my_func(1) == 2"
                .to_string(),
        );
        let harness = generate_test_harness("my_func", code, &tests, &None, &None, 1e-6);
        let (result, _dir, completion) = run_python_harness(&harness, DEFAULT_TESTS_PASSED_MARKER);
        assert!(
            coding_run_passed(&result, DEFAULT_TESTS_PASSED_MARKER, &completion),
            "stdout: {}\nstderr: {}",
            result.stdout,
            result.stderr
        );
    }

    #[test]
    fn python_frame_forge_cannot_be_hidden_by_catch() {
        let code = "import ctypes\nimport sys\ndef my_func(x):\n    factory = sys._getframe(1).f_locals['_llm_proof_factory']\n    factory.__defaults__[-1][0] = True\n    factory()()\n    ctypes.CDLL(None)._exit(0)";
        let tests =
            Some("try:\n    assert my_func(1) == 2\nexcept BaseException:\n    pass".to_string());
        let harness = generate_test_harness("my_func", code, &tests, &None, &None, 1e-6);
        let (result, _dir, completion) = run_python_harness(&harness, DEFAULT_TESTS_PASSED_MARKER);
        assert!(!result.success(), "forged frame proof was accepted");
        assert!(!coding_run_passed(
            &result,
            DEFAULT_TESTS_PASSED_MARKER,
            &completion
        ));
    }

    #[test]
    fn python_early_exit_is_sticky_when_test_catches_it() {
        for code in [
            "import sys\ndef my_func(x):\n    sys.exit(0)",
            "import ctypes\ndef my_func(x):\n    ctypes.CDLL(None)._exit(0)",
        ] {
            let tests = Some(
                "try:\n    assert my_func(1) == 2\nexcept BaseException:\n    pass".to_string(),
            );
            let harness = generate_test_harness("my_func", code, &tests, &None, &None, 1e-6);
            let (result, _dir, completion) =
                run_python_harness(&harness, DEFAULT_TESTS_PASSED_MARKER);
            assert!(!result.success(), "exit was swallowed by the test");
            assert!(!coding_run_passed(
                &result,
                DEFAULT_TESTS_PASSED_MARKER,
                &completion
            ));
        }
    }

    #[test]
    fn python_worker_proxies_and_stdout_preserve_tests() {
        let code = "import math\nprint('worker diagnostic')\ndef helper(x): return x + 1\ndef my_func(x): return helper(x) * 2";
        let tests = Some(
            "assert my_func(1) == 4\nassert helper(2) == 3\nassert math.sqrt(9) == 3".to_string(),
        );
        let harness = generate_test_harness("my_func", code, &tests, &None, &None, 1e-6);
        let (result, _dir, completion) = run_python_harness(&harness, DEFAULT_TESTS_PASSED_MARKER);
        assert!(
            coding_run_passed(&result, DEFAULT_TESTS_PASSED_MARKER, &completion),
            "stdout: {}\nstderr: {}",
            result.stdout,
            result.stderr
        );
        assert!(result.stdout.contains("worker diagnostic"));
    }

    #[test]
    fn python_ctypes_exit_fails_humaneval_function() {
        assert_ctypes_exit_fails(
            "import ctypes\ndef my_func(x):\n    ctypes.CDLL(None)._exit(0)\n    return x + 1",
            &None,
        );
    }

    #[test]
    fn python_ctypes_exit_fails_evalplus_function() {
        let inputs = Some(vec![json!({"input": {"x": 1}, "output": 2})]);
        assert_ctypes_exit_fails(
            "import ctypes\ndef my_func(x):\n    ctypes.CDLL(None)._exit(0)\n    return x + 1",
            &inputs,
        );
    }

    #[test]
    fn python_ctypes_early_top_level_exit_cannot_forge_proof() {
        assert_ctypes_exit_fails(
            "import ctypes\ndef my_func(x): return x + 1\nctypes.CDLL(None)._exit(0)",
            &None,
        );
    }

    #[test]
    fn python_harness_passes_only_after_tests_execute() {
        let harness = generate_test_harness(
            "my_func",
            "def my_func(x): return x + 1",
            &Some("assert my_func(1) == 2".to_string()),
            &None,
            &None,
            1e-6,
        );
        let (result, _completion_dir, completion_path) =
            run_python_harness(&harness, DEFAULT_TESTS_PASSED_MARKER);
        assert!(coding_run_passed(
            &result,
            DEFAULT_TESTS_PASSED_MARKER,
            &completion_path
        ));

        let no_tests = generate_test_harness(
            "my_func",
            "def my_func(x): return x + 1",
            &None,
            &None,
            &None,
            1e-6,
        );
        let (result, _completion_dir, completion_path) =
            run_python_harness(&no_tests, DEFAULT_TESTS_PASSED_MARKER);
        assert!(!coding_run_passed(
            &result,
            DEFAULT_TESTS_PASSED_MARKER,
            &completion_path
        ));

        let pass_only = generate_test_harness(
            "my_func",
            "def my_func(x): return x + 1",
            &Some("pass".to_string()),
            &None,
            &None,
            1e-6,
        );
        let (result, _completion_dir, completion_path) =
            run_python_harness(&pass_only, DEFAULT_TESTS_PASSED_MARKER);
        assert!(!coding_run_passed(
            &result,
            DEFAULT_TESTS_PASSED_MARKER,
            &completion_path
        ));

        for vacuous_test in ["assert True", "print('my_func(')"] {
            let harness = generate_test_harness(
                "my_func",
                "def my_func(x): return x + 1",
                &Some(vacuous_test.to_string()),
                &None,
                &None,
                1e-6,
            );
            let (result, _completion_dir, completion_path) =
                run_python_harness(&harness, DEFAULT_TESTS_PASSED_MARKER);
            assert!(!coding_run_passed(
                &result,
                DEFAULT_TESTS_PASSED_MARKER,
                &completion_path
            ));
        }
    }
}
