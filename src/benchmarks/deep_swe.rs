//! Opt-in DeepSWE execution through Pier and the host-side little-coder adapter.
//!
//! DeepSWE tasks are Harbor task directories. Pier owns the agent and verifier
//! containers; this module deliberately does not reuse the SWE-Bench Docker
//! pipeline. The runner claims one task at a time and Pier produces a fresh,
//! durable job directory for every invocation.

use crate::benchmarks::Benchmark;
use crate::config::{self, Model};
use crate::shared::{BenchmarkCategory, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::{Context, Result, bail};
use serde_json::{Value as JsonValue, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

pub const DEEP_SWE_REGISTRY_NAME: &str = "deep_swe";
pub const DEEP_SWE_REPOSITORY: &str = "https://github.com/datacurve-ai/deep-swe.git";
/// Final DeepSWE V1.1 snapshot (README-only child of the V1.1 implementation
/// commit 8cae5984d5dd0ee37445beff0e928dc10c331116). Upstream has no v1.1 tag.
pub const DEEP_SWE_DEFAULT_REVISION: &str = "3cda4081fed96103a6395de39c85e9b20275e307";
pub const PIER_VERSION: &str = "0.3.1";
pub const PIER_COMMIT: &str = "df89f994623a0a6a57229103b6fe910766693c30";
/// The upstream tag is `1.0.0` (there is no `v1.0.0` tag on this fork).
pub const LITTLE_CODER_TAG: &str = "1.0.0";
pub const LITTLE_CODER_REVISION: &str = "7b271d6c6cb83dac6bf221260f966364c0ced04f";
/// The package version and dependency constraints at the pinned commit differ
/// from the planning document's stale labels.
pub const LITTLE_CODER_PACKAGE_VERSION: &str = "1.8.1";
pub const LITTLE_CODER_PI_REQUIREMENT: &str = "^0.85.1";
pub const LITTLE_CODER_NODE_REQUIREMENT: &str = ">=22.19.0";
pub const DEFAULT_ADAPTER_PATH: &str = "scripts/pier_little_coder.py";
pub const DEFAULT_TASK_ID: &str = "ytt-jsonpath-query-api";

static NEXT_DEEP_SWE_RUN: AtomicU64 = AtomicU64::new(0);
static ACTIVE_PIER_PID: AtomicU32 = AtomicU32::new(0);
static ACTIVE_PIER_DOCKER_BEFORE: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// Interrupt the active Pier process group when the runner receives Ctrl-C.
/// Pier and its Docker CLI children do not inherit the model server's group.
/// The signal path exits immediately, so remove the active job's new containers
/// here as well as in the normal per-task cleanup path.
pub fn interrupt_active_pier() {
    let pid = ACTIVE_PIER_PID.load(Ordering::Acquire);
    if pid != 0 {
        #[cfg(unix)]
        unsafe {
            libc::kill(-(pid as i32), libc::SIGTERM);
            libc::killpg(pid as i32, libc::SIGTERM);
        }
        #[cfg(not(unix))]
        {
            let _ = pid;
        }
    }
    let before = ACTIVE_PIER_DOCKER_BEFORE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    if let Some(before) = before
        && let Err(error) = cleanup_new_docker_containers(&before)
    {
        eprintln!("DeepSWE interrupt Docker cleanup warning: {error:#}");
    }
}

struct ActivePierDockerReset;
impl Drop for ActivePierDockerReset {
    fn drop(&mut self) {
        *ACTIVE_PIER_DOCKER_BEFORE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

pub struct DeepSweBenchmark {
    state: Mutex<DeepSweState>,
}

struct DeepSweState {
    tasks: Vec<DeepSweTask>,
    current_idx: usize,
    config: Option<DeepSweConfig>,
    run_id: String,
}

impl Default for DeepSweBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(DeepSweState {
                tasks: Vec::new(),
                current_idx: 0,
                config: None,
                run_id: String::new(),
            }),
        }
    }
}

#[derive(Clone, Debug)]
struct DeepSweConfig {
    dataset_revision: String,
    dataset_path: Option<PathBuf>,
    adapter_path: PathBuf,
    adapter_path_display: String,
    adapter_import: String,
    task_ids: Option<Vec<String>>,
    output_dir: PathBuf,
    run_id: Option<String>,
    pier_bin: String,
    skip_docker_preflight: bool,
    skip_pier_version_check: bool,
    timeout_override: Option<u64>,
    docker_enabled: bool,
}

#[derive(Clone, Debug)]
struct DeepSweTask {
    task_id: String,
    path: PathBuf,
    category: String,
    repository_url: String,
    repo: String,
    language: String,
    base_commit_hash: String,
    agent_timeout_secs: u64,
    verifier_timeout_secs: u64,
}

impl Benchmark for DeepSweBenchmark {
    fn name(&self) -> &str {
        DEEP_SWE_REGISTRY_NAME
    }

    fn display_name(&self) -> &'static str {
        "DeepSWE (little-coder via Pier)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::LongContextCoding
    }

    fn pre_execute(&self, config_value: &yaml_serde::Value) -> Result<()> {
        // Clear stale state before doing any I/O. If loading fails, a later
        // caller can never accidentally reuse the previous model's cursor.
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.tasks.clear();
            state.current_idx = 0;
            state.config = None;
            state.run_id.clear();
        }

        let cfg = parse_config(config_value)?;
        let dataset_root = match &cfg.dataset_path {
            Some(path) => path.clone(),
            None => ensure_dataset_checkout(&cfg.dataset_revision)?,
        };
        // A cloned DeepSWE repository keeps Harbor tasks in `tasks/`; an
        // explicitly supplied `_dataset_path` may already point at that dir.
        let nested_tasks = dataset_root.join("tasks");
        let tasks_root = if nested_tasks.is_dir() {
            nested_tasks
        } else {
            dataset_root
        };
        let tasks = load_tasks(&tasks_root, cfg.task_ids.as_deref())?;
        let run_id = cfg.run_id.clone().unwrap_or_else(new_run_id);
        println!(
            "DeepSWE: {} pinned tasks at {} (Pier {}, little-coder {})",
            tasks.len(),
            cfg.dataset_revision,
            PIER_VERSION,
            LITTLE_CODER_TAG
        );

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.tasks = tasks;
        state.current_idx = 0;
        state.run_id = run_id;
        state.config = Some(cfg);
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (idx, task, cfg, run_id) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.current_idx >= state.tasks.len() {
                return Ok(None);
            }
            let idx = state.current_idx;
            let task = state.tasks[idx].clone();
            let cfg = state
                .config
                .clone()
                .context("DeepSWE execute_one called before pre_execute")?;
            let run_id = state.run_id.clone();
            state.current_idx += 1;
            (idx, task, cfg, run_id)
        };

        // Pier runs outside the state mutex. Only the cursor is shared.
        execute_task(idx, &task, &cfg, &run_id, model, tracker).map(Some)
    }

    fn progress(&self) -> Option<(usize, usize)> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some((state.current_idx.min(state.tasks.len()), state.tasks.len()))
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.tasks.len())
    }

    fn max_parallel(&self) -> usize {
        1
    }
}

fn yaml_get<'a>(value: &'a yaml_serde::Value, key: &str) -> Option<&'a yaml_serde::Value> {
    match value {
        yaml_serde::Value::Mapping(map) => map.get(yaml_serde::Value::String(key.to_string())),
        _ => None,
    }
}

fn parse_string_list(value: &yaml_serde::Value) -> Result<Vec<String>> {
    let values = match value {
        yaml_serde::Value::Sequence(values) => values
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(str::to_string)
                    .context("DeepSWE task_ids must contain non-empty strings")
            })
            .collect::<Result<Vec<_>>>()?,
        yaml_serde::Value::String(value) => value
            .split(',')
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
            .collect(),
        _ => bail!("DeepSWE task_ids must be a sequence or comma-separated string"),
    };
    if values.is_empty() {
        bail!("DeepSWE task_ids must not be empty");
    }
    Ok(values)
}

fn absolute_from_cwd(path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        return path;
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(path)
}

fn resolve_adapter_path(setting: &str) -> PathBuf {
    let relative = PathBuf::from(setting);
    if relative.is_absolute() {
        return relative;
    }
    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(&relative);
    let packaged_path = Path::new("/app").join(&relative);
    let current_path = std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(&relative);
    [manifest_path, packaged_path, current_path]
        .into_iter()
        .find(|path| path.is_file())
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join(relative))
}

fn parse_config(config_value: &yaml_serde::Value) -> Result<DeepSweConfig> {
    let dataset_revision = config::extract_string(config_value, "dataset_revision")
        .unwrap_or_else(|| DEEP_SWE_DEFAULT_REVISION.to_string());
    validate_full_revision(&dataset_revision, "dataset_revision")?;

    let adapter_setting = config::extract_string(config_value, "adapter_path")
        .unwrap_or_else(|| DEFAULT_ADAPTER_PATH.to_string());
    if adapter_setting.trim().is_empty() || adapter_setting.contains("..") {
        bail!("DeepSWE adapter_path must be a safe file path");
    }
    let adapter_path = resolve_adapter_path(&adapter_setting);
    if !adapter_path.is_file() {
        bail!(
            "DeepSWE adapter '{}' does not exist or is not a file",
            adapter_path.display()
        );
    }
    let adapter_path = fs::canonicalize(&adapter_path)
        .with_context(|| format!("cannot resolve adapter '{}'", adapter_path.display()))?;
    let adapter_import = adapter_import_path(&adapter_setting)?;

    let task_ids = match yaml_get(config_value, "task_ids") {
        Some(value) => Some(parse_string_list(value)?),
        // Keep the opt-in rollout to the pinned smoke task unless the operator
        // explicitly requests a broader set.
        None => Some(vec![DEFAULT_TASK_ID.to_string()]),
    };
    let output_dir = config::extract_string(config_value, "_output_dir")
        .or_else(|| config::extract_string(config_value, "output_dir"))
        .map(PathBuf::from)
        .map(absolute_from_cwd)
        .unwrap_or_else(|| absolute_from_cwd(PathBuf::from("benchmark_results/deep_swe")));
    let run_id = ["run_id", "run_name"]
        .into_iter()
        .find_map(|key| config::extract_string(config_value, key))
        .filter(|value| !value.trim().is_empty());
    let dataset_path = ["_dataset_path", "dataset_path"]
        .into_iter()
        .find_map(|key| config::extract_string(config_value, key))
        .map(PathBuf::from)
        .map(absolute_from_cwd);
    if let Some(path) = &dataset_path
        && !path.is_dir()
    {
        bail!(
            "DeepSWE dataset_path '{}' is not a directory",
            path.display()
        );
    }
    let pier_bin = ["_pier_bin", "pier_bin"]
        .into_iter()
        .find_map(|key| config::extract_string(config_value, key))
        .or_else(|| std::env::var("PIER_BIN").ok())
        .unwrap_or_else(|| "pier".to_string());
    if pier_bin.trim().is_empty() {
        bail!("DeepSWE Pier executable must not be empty");
    }
    let timeout_override = ["_timeout_secs"]
        .into_iter()
        .find_map(|key| config::extract_u64(config_value, key));
    let docker_enabled = config::try_extract_docker_config(config_value)?.enabled;

    Ok(DeepSweConfig {
        dataset_revision,
        dataset_path,
        adapter_path,
        adapter_path_display: adapter_setting,
        adapter_import,
        task_ids,
        output_dir,
        run_id,
        pier_bin,
        skip_docker_preflight: config::extract_bool(config_value, "_skip_docker_preflight")
            .unwrap_or(false),
        skip_pier_version_check: config::extract_bool(config_value, "_skip_pier_version_check")
            .unwrap_or(false),
        timeout_override,
        docker_enabled,
    })
}

fn adapter_import_path(setting: &str) -> Result<String> {
    let normalized = setting.replace('\\', "/");
    let without_extension = normalized.strip_suffix(".py").unwrap_or(&normalized);
    if without_extension.starts_with("scripts/")
        && !without_extension.contains("..")
        && without_extension
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '_' | '-'))
    {
        return Ok(format!(
            "{}:LittleCoderAgent",
            without_extension.replace('/', ".")
        ));
    }
    let stem = Path::new(setting)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| {
            !stem.is_empty() && stem.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
        .context("DeepSWE adapter_path must have a valid Python module name")?;
    Ok(format!("{stem}:LittleCoderAgent"))
}

fn validate_full_revision(value: &str, label: &str) -> Result<()> {
    if value.len() != 40 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        bail!("{label} must be an exact 40-character hexadecimal commit");
    }
    Ok(())
}

fn validate_commit_prefix(value: &str, label: &str) -> Result<()> {
    // A few pinned DeepSWE tasks use abbreviated Git hashes (including a
    // 39-character prefix). Keep those values intact for Pier's verifier and
    // resolve them in the task container before producing the final diff.
    if !(7..=40).contains(&value.len()) || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        bail!("{label} must be a hexadecimal Git commit prefix of 7-40 characters");
    }
    Ok(())
}

fn new_run_id() -> String {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    let sequence = NEXT_DEEP_SWE_RUN.fetch_add(1, Ordering::Relaxed);
    format!("run-{}-{timestamp}-{sequence}", std::process::id())
}

fn safe_component(value: &str) -> String {
    let component: String = value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if component.is_empty() || component == "." || component == ".." {
        "unknown".to_string()
    } else {
        component
    }
}

fn runner_task_id(idx: usize) -> String {
    format!("task-{idx}")
}

fn ensure_dataset_checkout(revision: &str) -> Result<PathBuf> {
    validate_full_revision(revision, "dataset_revision")?;
    let cache_root = std::env::var("DEEP_SWE_CACHE_DIR")
        .ok()
        .map(PathBuf::from)
        .map(absolute_from_cwd)
        .unwrap_or_else(|| absolute_from_cwd(PathBuf::from("output/deep_swe_checkouts")));
    let checkout = cache_root.join(revision);
    if checkout.exists() && !checkout.join(".git").exists() {
        bail!(
            "DeepSWE cache path '{}' exists but is not a Git checkout",
            checkout.display()
        );
    }
    if !checkout.exists() {
        fs::create_dir_all(cache_root)?;
        run_git(
            None,
            &[
                "clone".to_string(),
                "--quiet".to_string(),
                "--no-checkout".to_string(),
                DEEP_SWE_REPOSITORY.to_string(),
                checkout.to_string_lossy().to_string(),
            ],
        )?;
    }
    run_git(
        Some(&checkout),
        &[
            "fetch".to_string(),
            "--depth".to_string(),
            "1".to_string(),
            "origin".to_string(),
            revision.to_string(),
        ],
    )?;
    run_git(
        Some(&checkout),
        &[
            "checkout".to_string(),
            "--detach".to_string(),
            revision.to_string(),
        ],
    )?;
    let actual = run_git(
        Some(&checkout),
        &["rev-parse".to_string(), "HEAD".to_string()],
    )?;
    if actual.trim() != revision {
        bail!(
            "DeepSWE checkout resolved to '{}' instead of pinned '{}'",
            actual.trim(),
            revision
        );
    }
    Ok(checkout)
}

fn run_git(directory: Option<&Path>, args: &[String]) -> Result<String> {
    let mut command = Command::new("git");
    if let Some(directory) = directory {
        command.current_dir(directory);
    }
    let output = command
        .args(args)
        .output()
        .with_context(|| format!("failed to execute git {}", args.join(" ")))?;
    if !output.status.success() {
        bail!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

fn load_tasks(root: &Path, requested: Option<&[String]>) -> Result<Vec<DeepSweTask>> {
    if !root.is_dir() {
        bail!(
            "DeepSWE dataset root '{}' is not a directory",
            root.display()
        );
    }
    let mut directories = fs::read_dir(root)
        .with_context(|| format!("cannot read DeepSWE dataset '{}'", root.display()))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    directories.sort();
    let mut tasks = Vec::new();
    let mut ids = HashSet::new();
    for directory in directories {
        if !directory.is_dir() || !directory.join("task.toml").is_file() {
            continue;
        }
        let task = parse_task(&directory)?;
        if !ids.insert(task.task_id.clone()) {
            bail!("duplicate DeepSWE task_id '{}'", task.task_id);
        }
        tasks.push(task);
    }
    if tasks.is_empty() {
        bail!("no DeepSWE tasks found under '{}'", root.display());
    }
    tasks.sort_by(|left, right| left.task_id.cmp(&right.task_id));

    if let Some(requested) = requested {
        let available: HashSet<&str> = tasks.iter().map(|task| task.task_id.as_str()).collect();
        let mut selected = HashSet::new();
        for task_id in requested {
            if !available.contains(task_id.as_str()) {
                bail!("unknown DeepSWE task_id '{task_id}'");
            }
            if !selected.insert(task_id) {
                bail!("duplicate DeepSWE task_ids entry '{task_id}'");
            }
        }
        tasks.retain(|task| selected.contains(&task.task_id));
    }
    if tasks.is_empty() {
        bail!("DeepSWE task selection is empty");
    }
    Ok(tasks)
}

fn parse_task(directory: &Path) -> Result<DeepSweTask> {
    let toml_path = directory.join("task.toml");
    let content = fs::read_to_string(&toml_path)
        .with_context(|| format!("cannot read '{}'", toml_path.display()))?;
    let value: toml::Value = toml::from_str(&content)
        .with_context(|| format!("invalid TOML in '{}'", toml_path.display()))?;
    let metadata = value
        .get("metadata")
        .and_then(toml::Value::as_table)
        .with_context(|| format!("missing singular [metadata] in '{}'", toml_path.display()))?;
    let task_id = required_metadata_string(metadata, "task_id", &toml_path)?;
    validate_task_id(&task_id, &toml_path)?;
    let category = required_metadata_string(metadata, "category", &toml_path)?;
    let language = required_metadata_string(metadata, "language", &toml_path)?;
    let base_commit_hash = required_metadata_string(metadata, "base_commit_hash", &toml_path)?;
    validate_commit_prefix(&base_commit_hash, "metadata.base_commit_hash")?;
    let repository_url = metadata
        .get("repository_url")
        .and_then(toml::Value::as_str)
        .or_else(|| metadata.get("repo").and_then(toml::Value::as_str))
        .filter(|value| !value.trim().is_empty())
        .with_context(|| {
            format!(
                "missing metadata.repository_url (or metadata.repo) in '{}'",
                toml_path.display()
            )
        })?
        .to_string();

    let instruction = directory.join("instruction.md");
    if !instruction.is_file() {
        bail!("missing DeepSWE instruction '{}'", instruction.display());
    }
    let environment = directory.join("environment");
    if !environment.is_dir() {
        bail!("missing DeepSWE environment '{}'", environment.display());
    }
    let tests = directory.join("tests");
    if !tests.is_dir() || !tests.join("test.sh").is_file() {
        bail!(
            "missing DeepSWE verifier tests/test.sh under '{}'",
            tests.display()
        );
    }

    Ok(DeepSweTask {
        task_id,
        path: directory.to_path_buf(),
        category,
        repo: normalize_repo(&repository_url),
        repository_url,
        language,
        base_commit_hash,
        agent_timeout_secs: task_timeout(&value, "agent", 3600),
        verifier_timeout_secs: task_timeout(&value, "verifier", 1800),
    })
}

fn required_metadata_string(
    metadata: &toml::map::Map<String, toml::Value>,
    key: &str,
    path: &Path,
) -> Result<String> {
    metadata
        .get(key)
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .with_context(|| format!("missing metadata.{key} in '{}'", path.display()))
}

fn validate_task_id(task_id: &str, path: &Path) -> Result<()> {
    if task_id == "."
        || task_id == ".."
        || !task_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        bail!("unsafe DeepSWE task_id '{task_id}' in '{}'", path.display());
    }
    Ok(())
}

fn task_timeout(value: &toml::Value, section: &str, default: u64) -> u64 {
    let timeout = value
        .get(section)
        .and_then(toml::Value::as_table)
        .and_then(|table| table.get("timeout_sec"));
    timeout
        .and_then(toml::Value::as_float)
        .filter(|timeout| timeout.is_finite() && *timeout > 0.0)
        .map(|timeout| timeout.ceil() as u64)
        .or_else(|| {
            timeout
                .and_then(toml::Value::as_integer)
                .filter(|timeout| *timeout > 0)
                .map(|timeout| timeout as u64)
        })
        .unwrap_or(default)
}

fn normalize_repo(repository_url: &str) -> String {
    let trimmed = repository_url.trim().trim_end_matches('/');
    let without_git = trimmed.strip_suffix(".git").unwrap_or(trimmed);
    let without_scheme = without_git.split("://").nth(1).unwrap_or(without_git);
    // SCP-style Git URLs use `git@host:owner/repo` rather than `host/owner/repo`.
    let without_scheme = without_scheme
        .rsplit_once(':')
        .filter(|(host, _)| host.contains('@') || host.contains("github.com"))
        .map(|(_, path)| path)
        .unwrap_or(without_scheme);
    let components: Vec<&str> = without_scheme
        .split('/')
        .filter(|component| !component.is_empty())
        .collect();
    if components.len() >= 2 {
        format!(
            "{}/{}",
            components[components.len() - 2],
            components[components.len() - 1]
        )
    } else {
        without_git.to_string()
    }
}

#[derive(Default, Clone, Debug)]
struct PierUsage {
    input_tokens: u64,
    cache_tokens: u64,
    output_tokens: u64,
    thinking_tokens: u64,
    peak_context_tokens: u64,
    tool_calls_total: u64,
    tool_calls_valid: u64,
    tool_calls_invalid: u64,
}

#[derive(Debug)]
struct RewardEvaluation {
    value: Option<f64>,
    raw: JsonValue,
    apply_failed: bool,
    error: Option<String>,
}

#[derive(Debug)]
struct PierJobOutput {
    result_path: PathBuf,
    trial_dir: PathBuf,
    trajectory_path: Option<PathBuf>,
    artifact_manifest_path: Option<PathBuf>,
    model_patch_path: Option<PathBuf>,
    model_patch_nonempty: bool,
    reward: RewardEvaluation,
    usage: PierUsage,
    errors: Vec<String>,
}

fn execute_task(
    idx: usize,
    task: &DeepSweTask,
    cfg: &DeepSweConfig,
    run_id: &str,
    model: &Model,
    tracker: &mut TokenTracker,
) -> Result<TaskResult> {
    if !cfg.docker_enabled {
        bail!("DeepSWE requires Docker; docker.enabled must be true");
    }
    if !cfg.skip_pier_version_check {
        verify_pier(&cfg.pier_bin)?;
    }
    if !cfg.skip_docker_preflight {
        docker_preflight()?;
    }

    let model_component = safe_component(if model.model_name.is_empty() {
        &model.display_name
    } else {
        &model.model_name
    });
    let jobs_dir = cfg
        .output_dir
        .join("pier-jobs")
        .join(safe_component(run_id))
        .join(model_component);
    fs::create_dir_all(&jobs_dir)?;
    // Even a caller-supplied run_id must not collide with a job from an earlier
    // process. new_run_id includes both a timestamp and a process-local sequence.
    let job_name = format!("deep-swe-{}-{idx}-{}", safe_component(run_id), new_run_id());
    let job_dir = jobs_dir.join(&job_name);
    if job_dir.exists() {
        bail!(
            "refusing to reuse Pier job directory '{}'",
            job_dir.display()
        );
    }
    let log_dir = jobs_dir.join(format!(".{job_name}-runner-logs"));
    fs::create_dir_all(&log_dir)?;
    let paths = JobPaths {
        jobs_dir: jobs_dir.clone(),
        job_name: job_name.clone(),
        log_dir: log_dir.clone(),
    };

    let before_containers = if cfg.skip_docker_preflight {
        HashSet::new()
    } else {
        docker_container_ids()?
    };
    *ACTIVE_PIER_DOCKER_BEFORE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = if cfg.skip_docker_preflight {
        None
    } else {
        Some(before_containers.clone())
    };
    let _active_docker_reset = ActivePierDockerReset;
    let timeout = cfg.timeout_override.unwrap_or_else(|| {
        task.agent_timeout_secs
            .saturating_add(task.verifier_timeout_secs)
            .saturating_add(1800)
    });
    let run_result = run_pier(task, cfg, model, &jobs_dir, &job_name, &log_dir, timeout);
    let cleanup_result = if cfg.skip_docker_preflight {
        Ok(())
    } else {
        cleanup_new_docker_containers(&before_containers)
    };
    if let Err(error) = cleanup_result {
        eprintln!("DeepSWE Docker cleanup warning: {error:#}");
    }
    run_result?;

    let output = match parse_pier_job(&job_dir) {
        Ok(output) => output,
        Err(error) => {
            let metadata = base_metadata(idx, task, cfg, run_id, model, &paths)
                .with_metadata_error(format!("missing or malformed Pier outputs: {error:#}"));
            return Ok(TaskResult::new(
                runner_task_id(idx),
                false,
                0.0,
                vec![task.category.clone()],
            )
            .with_metadata(Some(metadata)));
        }
    };

    tracker.record_external_usage(output.usage.output_tokens, output.usage.thinking_tokens);
    tracker.record_external_tool_calls(
        output.usage.tool_calls_total,
        output.usage.tool_calls_valid,
        output.usage.tool_calls_invalid,
    );
    Ok(task_result_from_output(
        idx, task, cfg, run_id, model, &paths, output,
    ))
}

fn verify_pier(pier_bin: &str) -> Result<()> {
    let output = Command::new(pier_bin)
        .arg("--version")
        .output()
        .with_context(|| format!("failed to execute Pier '{pier_bin} --version'"))?;
    if !output.status.success() {
        bail!(
            "Pier version check failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let version = String::from_utf8_lossy(&output.stdout);
    if !version.contains(PIER_VERSION) {
        bail!(
            "DeepSWE requires Pier {} at commit {}, found '{}'",
            PIER_VERSION,
            PIER_COMMIT,
            version.trim()
        );
    }
    Ok(())
}

fn docker_preflight() -> Result<()> {
    let status = Command::new("docker")
        .arg("info")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .context("Docker is required for DeepSWE but the docker CLI was not found")?;
    if !status.success() {
        bail!("Docker preflight failed: 'docker info' was unsuccessful");
    }
    Ok(())
}

fn docker_container_ids() -> Result<HashSet<String>> {
    let output = Command::new("docker")
        .args(["ps", "-aq", "--format", "{{.ID}}"])
        .output()
        .context("failed to list Docker containers before Pier execution")?;
    if !output.status.success() {
        bail!("failed to list Docker containers before Pier execution");
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect())
}

fn cleanup_new_docker_containers(before: &HashSet<String>) -> Result<()> {
    let after = docker_container_ids()?;
    let mut new_containers: Vec<String> = after.difference(before).cloned().collect();
    new_containers.sort();
    if new_containers.is_empty() {
        return Ok(());
    }
    let status = Command::new("docker")
        .arg("rm")
        .arg("-f")
        .args(new_containers)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .context("failed to remove containers created by Pier")?;
    if !status.success() {
        bail!("failed to remove containers created by Pier");
    }
    Ok(())
}

fn pier_model_name(model: &Model) -> String {
    let name = if model.model_name.is_empty() {
        model.display_name.as_str()
    } else {
        model.model_name.as_str()
    };
    if name.starts_with("llamacpp/") {
        name.to_string()
    } else {
        format!("llamacpp/{name}")
    }
}

fn pier_args(
    task: &DeepSweTask,
    cfg: &DeepSweConfig,
    model: &Model,
    jobs_dir: &Path,
    job_name: &str,
) -> Vec<std::ffi::OsString> {
    vec![
        "run".into(),
        "-p".into(),
        task.path.as_os_str().to_owned(),
        "--agent-import-path".into(),
        cfg.adapter_import.as_str().into(),
        "--model".into(),
        pier_model_name(model).into(),
        "--env".into(),
        "docker".into(),
        "-n".into(),
        "1".into(),
        "-k".into(),
        "1".into(),
        "-o".into(),
        jobs_dir.as_os_str().to_owned(),
        "--job-name".into(),
        job_name.into(),
    ]
}

fn pier_environment(
    task: &DeepSweTask,
    cfg: &DeepSweConfig,
    model: &Model,
) -> BTreeMap<String, String> {
    let original_model = if model.model_name.is_empty() {
        &model.display_name
    } else {
        &model.model_name
    };
    BTreeMap::from([
        ("DEEP_SWE_PROXY_URL".to_string(), model.proxy.clone()),
        ("DEEP_SWE_MODEL_NAME".to_string(), original_model.clone()),
        ("DEEP_SWE_TASK_ID".to_string(), task.task_id.clone()),
        (
            "DEEP_SWE_BASE_COMMIT".to_string(),
            task.base_commit_hash.clone(),
        ),
        (
            "DEEP_SWE_AGENT_TIMEOUT".to_string(),
            task.agent_timeout_secs.to_string(),
        ),
        ("DEEP_SWE_REPO".to_string(), "/app".to_string()),
        (
            "DEEP_SWE_ARTIFACTS_DIR".to_string(),
            "/logs/artifacts".to_string(),
        ),
        (
            "DEEP_SWE_ADAPTER_PATH".to_string(),
            cfg.adapter_path_display.clone(),
        ),
        ("OPENAI_BASE_URL".to_string(), model.proxy.clone()),
        ("LLAMACPP_BASE_URL".to_string(), model.proxy.clone()),
        (
            "OPENAI_API_KEY".to_string(),
            std::env::var("OPENAI_API_KEY").unwrap_or_else(|_| "noop".to_string()),
        ),
        (
            "LLAMACPP_API_KEY".to_string(),
            std::env::var("LLAMACPP_API_KEY").unwrap_or_else(|_| "noop".to_string()),
        ),
        ("LITTLE_CODER_BENCHMARK".to_string(), "deep_swe".to_string()),
        ("LITTLE_CODER_TB_MODE".to_string(), "0".to_string()),
        (
            "PIER_LITTLE_CODER_VERSION".to_string(),
            LITTLE_CODER_PACKAGE_VERSION.to_string(),
        ),
    ])
}

fn run_pier(
    task: &DeepSweTask,
    cfg: &DeepSweConfig,
    model: &Model,
    jobs_dir: &Path,
    job_name: &str,
    log_dir: &Path,
    timeout_secs: u64,
) -> Result<()> {
    let mut command = Command::new(&cfg.pier_bin);
    command
        .args(pier_args(task, cfg, model, jobs_dir, job_name))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .envs(pier_environment(task, cfg, model));
    if let Ok(root) = std::env::var("LITTLE_CODER_ROOT")
        && !root.trim().is_empty()
    {
        // The adapter changes its working directory to the manifest. Pass an
        // absolute host path so a relative installer override has one meaning.
        command.env("LITTLE_CODER_ROOT", absolute_from_cwd(PathBuf::from(root)));
    }
    let mut python_paths = vec![env!("CARGO_MANIFEST_DIR").to_string()];
    if let Some(parent) = cfg.adapter_path.parent() {
        python_paths.push(parent.to_string_lossy().to_string());
    }
    if let Ok(existing) = std::env::var("PYTHONPATH")
        && !existing.is_empty()
    {
        python_paths.push(existing);
    }
    command.env("PYTHONPATH", python_paths.join(":"));
    run_pier_process(&mut command, log_dir, Duration::from_secs(timeout_secs))
}

struct ActivePierReset;
impl Drop for ActivePierReset {
    fn drop(&mut self) {
        ACTIVE_PIER_PID.store(0, Ordering::Release);
    }
}

fn run_pier_process(command: &mut Command, log_dir: &Path, timeout: Duration) -> Result<()> {
    fs::create_dir_all(log_dir)?;
    let stdout = File::create(log_dir.join("pier.stdout.log"))?;
    let stderr = File::create(log_dir.join("pier.stderr.log"))?;
    command
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr));
    #[cfg(unix)]
    command.process_group(0);
    let mut child = command.spawn().with_context(|| {
        format!(
            "failed to spawn Pier '{}'",
            command.get_program().to_string_lossy()
        )
    })?;
    let pid = child.id();
    ACTIVE_PIER_PID.store(pid, Ordering::Release);
    let _reset = ActivePierReset;
    let status = wait_for_pier(&mut child, timeout)?;
    if !status.success() {
        bail!(
            "Pier exited with status {status}; logs are in '{}'",
            log_dir.display()
        );
    }
    Ok(())
}

fn wait_for_pier(child: &mut Child, timeout: Duration) -> Result<ExitStatus> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) => {}
            Err(error) => {
                kill_pier(child);
                return Err(error).context("failed while waiting for Pier");
            }
        }
        if Instant::now() >= deadline {
            kill_pier(child);
            bail!("Pier timed out after {} seconds", timeout.as_secs());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn kill_pier(child: &mut Child) {
    #[cfg(unix)]
    unsafe {
        let pid = child.id() as i32;
        libc::kill(-pid, libc::SIGKILL);
        libc::killpg(pid, libc::SIGKILL);
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn parse_pier_job(job_dir: &Path) -> Result<PierJobOutput> {
    let mut result_paths = collect_named(job_dir, "result.json")?;
    result_paths.retain(|path| path.parent() != Some(job_dir));
    result_paths.sort();
    result_paths.dedup();
    if result_paths.len() != 1 {
        bail!(
            "expected one per-trial result.json under '{}', found {}",
            job_dir.display(),
            result_paths.len()
        );
    }
    let result_path = result_paths.remove(0);
    let trial_dir = result_path
        .parent()
        .context("Pier result.json has no parent directory")?
        .to_path_buf();
    let result: JsonValue = serde_json::from_str(&fs::read_to_string(&result_path)?)
        .with_context(|| format!("malformed Pier result '{}'", result_path.display()))?;
    if !result.is_object() {
        bail!(
            "Pier result '{}' is not a JSON object",
            result_path.display()
        );
    }

    let mut errors = Vec::new();
    if let Some(exception) = result
        .get("exception_info")
        .filter(|value| !value.is_null())
    {
        errors.push(format!("Pier trial exception: {exception}"));
    }
    if let Some(error) = result
        .pointer("/agent_result/metadata/error")
        .and_then(JsonValue::as_str)
    {
        errors.push(format!("Pier agent error: {error}"));
    }
    let trajectory_path = find_named_under(&trial_dir, "trajectory.json")?;
    let artifact_manifest_path = find_named_under(&trial_dir.join("artifacts"), "manifest.json")?;
    match &artifact_manifest_path {
        Some(path) => {
            let manifest = fs::read_to_string(path)
                .with_context(|| format!("cannot read artifact manifest '{}'", path.display()))?;
            match serde_json::from_str::<JsonValue>(&manifest) {
                Ok(value) => {
                    let valid = match value {
                        JsonValue::Array(entries) => entries.iter().all(JsonValue::is_object),
                        JsonValue::Object(mut object) => object
                            .remove("entries")
                            .and_then(|entries| entries.as_array().cloned())
                            .is_some_and(|entries| entries.iter().all(JsonValue::is_object)),
                        _ => false,
                    };
                    if !valid {
                        errors.push(format!(
                            "malformed artifact manifest '{}': expected an entry array",
                            path.display()
                        ));
                    }
                }
                Err(error) => errors.push(format!(
                    "malformed artifact manifest '{}': {error}",
                    path.display()
                )),
            }
        }
        None => errors.push("missing artifact manifest".to_string()),
    }
    let model_patch_path = find_named_under(&trial_dir.join("artifacts"), "model.patch")?
        .or_else(|| find_named_under(&trial_dir, "model.patch").ok().flatten());
    let model_patch_nonempty = match &model_patch_path {
        Some(path) => fs::metadata(path)
            .map(|metadata| metadata.len() > 0)
            .unwrap_or(false),
        None => false,
    };
    if !model_patch_nonempty {
        errors.push("model.patch is missing or empty".to_string());
    }
    if trajectory_path.is_none() {
        errors.push("missing agent/trajectory.json".to_string());
    }

    let usage = parse_usage(&result, trajectory_path.as_deref(), &mut errors);
    let reward = parse_reward(&trial_dir, job_dir)?;
    if let Some(error) = &reward.error {
        errors.push(error.clone());
    }

    Ok(PierJobOutput {
        result_path,
        trial_dir,
        trajectory_path,
        artifact_manifest_path,
        model_patch_path,
        model_patch_nonempty,
        reward,
        usage,
        errors,
    })
}

fn collect_named(root: &Path, name: &str) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    if !root.exists() {
        return Ok(found);
    }
    let mut entries = fs::read_dir(root)
        .with_context(|| format!("cannot read Pier output directory '{}'", root.display()))?
        .collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            found.extend(collect_named(&path, name)?);
        } else if file_type.is_file() && entry.file_name() == name {
            found.push(path);
        }
    }
    Ok(found)
}

fn find_named_under(root: &Path, name: &str) -> Result<Option<PathBuf>> {
    let direct = root.join(name);
    if direct.is_file() {
        return Ok(Some(direct));
    }
    let mut found = collect_named(root, name)?;
    found.sort();
    if found.len() > 1 {
        bail!(
            "expected at most one '{}' under '{}', found {}",
            name,
            root.display(),
            found.len()
        );
    }
    Ok(found.into_iter().next())
}

fn parse_reward(trial_dir: &Path, job_dir: &Path) -> Result<RewardEvaluation> {
    let verifier_dir = trial_dir.join("verifier");
    let json_path = find_named_under(&verifier_dir, "reward.json")?
        .or(find_named_under(trial_dir, "reward.json")?);
    let text_path = find_named_under(&verifier_dir, "reward.txt")?
        .or(find_named_under(trial_dir, "reward.txt")?);
    if json_path.is_some() && text_path.is_some() {
        // Pier gives reward.txt precedence. Preserve an error sentinel (or a
        // malformed text reward) instead of hiding it behind a valid JSON
        // reward; ambiguous valid values still fail closed.
        let text_reward = parse_reward_text(
            text_path
                .as_deref()
                .expect("text reward path checked above"),
        )?;
        if text_reward.error.is_some() {
            return Ok(text_reward);
        }
        bail!(
            "both verifier/reward.json and verifier/reward.txt exist under '{}'",
            trial_dir.display()
        );
    }
    if json_path.is_none() && text_path.is_none() {
        // A job-level reward is not a substitute for the per-trial verifier
        // output, but accepting a unique one makes Pier 0.3.1 layouts tolerant
        // of a flattened artifact collector.
        let flattened = collect_named(job_dir, "reward.json")?;
        if flattened.len() == 1 {
            return parse_reward_json(&flattened[0]);
        }
        let flattened = collect_named(job_dir, "reward.txt")?;
        if flattened.len() == 1 {
            return parse_reward_text(&flattened[0]);
        }
        return Ok(RewardEvaluation {
            value: None,
            raw: JsonValue::Null,
            apply_failed: false,
            error: Some("missing verifier/reward.json and verifier/reward.txt".to_string()),
        });
    }
    if let Some(path) = json_path {
        return parse_reward_json(&path);
    }
    parse_reward_text(
        text_path
            .as_deref()
            .expect("text reward path checked above"),
    )
}

fn parse_reward_json(path: &Path) -> Result<RewardEvaluation> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("cannot read reward '{}'", path.display()))?;
    let raw: JsonValue = match serde_json::from_str(&content) {
        Ok(raw) => raw,
        Err(error) => {
            return Ok(RewardEvaluation {
                value: None,
                raw: JsonValue::String(content),
                apply_failed: false,
                error: Some(format!(
                    "malformed reward.json '{}': {error}",
                    path.display()
                )),
            });
        }
    };
    let reward_value = raw
        .get("reward")
        .or_else(|| raw.get("value"))
        .and_then(json_number);
    let apply_failed = raw.get("apply_failed").is_some_and(json_truthy);
    let mut error = None;
    if reward_value.is_none() {
        error = Some(format!(
            "reward.json '{}' has no numeric reward",
            path.display()
        ));
    }
    if apply_failed {
        error = Some("verifier apply_failed=1".to_string());
    }
    validate_reward_value(reward_value, &mut error);
    Ok(RewardEvaluation {
        value: reward_value,
        raw,
        apply_failed,
        error,
    })
}

fn parse_reward_text(path: &Path) -> Result<RewardEvaluation> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("cannot read reward '{}'", path.display()))?;
    let trimmed = content.trim();
    let value = trimmed.parse::<f64>().ok();
    let mut error = None;
    if value.is_none() {
        error = Some(format!(
            "malformed reward.txt '{}': '{trimmed}'",
            path.display()
        ));
    }
    validate_reward_value(value, &mut error);
    Ok(RewardEvaluation {
        value,
        raw: json!(trimmed),
        apply_failed: false,
        error,
    })
}

fn validate_reward_value(value: Option<f64>, error: &mut Option<String>) {
    match value {
        Some(-1.0) => {
            *error = Some("verifier reward sentinel -1".to_string());
        }
        Some(value) if !value.is_finite() || !(0.0..=1.0).contains(&value) => {
            *error = Some(format!("invalid binary reward value {value}"));
        }
        Some(value) if value != 0.0 && value != 1.0 => {
            *error = Some(format!("non-binary DeepSWE reward {value}"));
        }
        _ => {}
    }
}

fn json_number(value: &JsonValue) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|value| value.parse().ok()))
}

fn json_truthy(value: &JsonValue) -> bool {
    match value {
        JsonValue::Bool(value) => *value,
        JsonValue::Number(value) => value.as_f64().is_some_and(|value| value != 0.0),
        JsonValue::String(value) => {
            matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes")
        }
        _ => false,
    }
}

fn parse_usage(
    result: &JsonValue,
    trajectory_path: Option<&Path>,
    errors: &mut Vec<String>,
) -> PierUsage {
    let mut usage = PierUsage::default();
    let mut result_fields = 0;
    let mut result_tool_fields = 0;
    let mut result_input_includes_cache = false;
    if let Some(context) = result.get("agent_result").and_then(JsonValue::as_object) {
        // AgentContext.n_input_tokens includes cached input tokens, unlike
        // the raw input count in Pi usage events and ATIF final metrics.
        result_input_includes_cache = usage_number(context, &["n_input_tokens"]).is_some();
        result_fields |= usage_from_object(context, &mut usage);
        if let Some(metadata) = context.get("metadata").and_then(JsonValue::as_object) {
            result_fields |= usage_from_metadata(metadata, &mut usage);
            result_tool_fields |= usage_from_tool_metadata(metadata, &mut usage);
        }
    }
    let mut trajectory_usage = PierUsage::default();
    let mut trajectory_fields = 0;
    let mut trajectory_tool_fields = 0;
    if let Some(trajectory_path) = trajectory_path {
        match fs::read_to_string(trajectory_path)
            .map_err(|error| error.to_string())
            .and_then(|content| {
                serde_json::from_str::<JsonValue>(&content).map_err(|error| error.to_string())
            }) {
            Ok(trajectory) => {
                if let Some(metrics) = trajectory
                    .get("final_metrics")
                    .and_then(JsonValue::as_object)
                {
                    trajectory_fields |= usage_from_object(metrics, &mut trajectory_usage);
                    if let Some(extra) = metrics.get("extra").and_then(JsonValue::as_object) {
                        trajectory_fields |= usage_from_object(extra, &mut trajectory_usage);
                    }
                }
                if let Some(extra) = trajectory.get("extra").and_then(JsonValue::as_object) {
                    trajectory_tool_fields |=
                        usage_from_tool_metadata(extra, &mut trajectory_usage);
                }
            }
            Err(error) => errors.push(format!(
                "malformed trajectory '{}': {error}",
                trajectory_path.display()
            )),
        }
    }
    merge_missing_usage(&mut usage, &trajectory_usage, result_fields);
    merge_missing_tool_calls(
        &mut usage,
        &trajectory_usage,
        result_tool_fields,
        trajectory_tool_fields,
    );
    if result_input_includes_cache {
        usage.input_tokens = usage.input_tokens.saturating_sub(usage.cache_tokens);
    }
    if result_fields == 0 && trajectory_fields == 0 {
        errors.push("Pier result did not report agent token usage".to_string());
    }
    usage
}

fn usage_number(object: &serde_json::Map<String, JsonValue>, keys: &[&str]) -> Option<u64> {
    keys.iter().find_map(|key| {
        let value = object.get(*key)?;
        if let Some(value) = value.as_u64() {
            return Some(value);
        }
        let number = value
            .as_f64()
            .or_else(|| value.as_str().and_then(|value| value.parse().ok()))?;
        (number.is_finite() && number >= 0.0 && number.fract() == 0.0 && number <= u64::MAX as f64)
            .then_some(number as u64)
    })
}

const USAGE_INPUT: u8 = 1;
const USAGE_CACHE: u8 = 2;
const USAGE_OUTPUT: u8 = 4;
const USAGE_THINKING: u8 = 8;
const USAGE_PEAK: u8 = 16;

const TOOL_TOTAL: u8 = 1;
const TOOL_VALID: u8 = 2;
const TOOL_INVALID: u8 = 4;

fn usage_from_object(object: &serde_json::Map<String, JsonValue>, usage: &mut PierUsage) -> u8 {
    let mut found = 0;
    if let Some(value) = usage_number(object, &["n_input_tokens", "input_tokens", "prompt_tokens"])
    {
        usage.input_tokens = value;
        found |= USAGE_INPUT;
    }
    if let Some(value) = usage_number(
        object,
        &["n_cache_tokens", "cached_tokens", "total_cached_tokens"],
    ) {
        usage.cache_tokens = value;
        found |= USAGE_CACHE;
    }
    if found & USAGE_INPUT == 0
        && let Some(total_prompt) = usage_number(object, &["total_prompt_tokens"])
    {
        let cached = usage_number(
            object,
            &["n_cache_tokens", "cached_tokens", "total_cached_tokens"],
        )
        .unwrap_or(0);
        usage.input_tokens = total_prompt.saturating_sub(cached);
        found |= USAGE_INPUT;
    }
    if let Some(value) = usage_number(
        object,
        &[
            "n_output_tokens",
            "output_tokens",
            "completion_tokens",
            "total_completion_tokens",
        ],
    ) {
        usage.output_tokens = value;
        found |= USAGE_OUTPUT;
    }
    if let Some(value) = usage_number(
        object,
        &[
            "thinking_tokens",
            "reasoning_output_tokens",
            "reasoning_tokens",
        ],
    ) {
        usage.thinking_tokens = value;
        found |= USAGE_THINKING;
    }
    if let Some(value) = usage_number(object, &["peak_context_tokens", "peak_context"]) {
        usage.peak_context_tokens = usage.peak_context_tokens.max(value);
        found |= USAGE_PEAK;
    }
    found
}

fn merge_missing_usage(target: &mut PierUsage, fallback: &PierUsage, present: u8) {
    if present & USAGE_INPUT == 0 {
        target.input_tokens = fallback.input_tokens;
    }
    if present & USAGE_CACHE == 0 {
        target.cache_tokens = fallback.cache_tokens;
    }
    if present & USAGE_OUTPUT == 0 {
        target.output_tokens = fallback.output_tokens;
    }
    if present & USAGE_THINKING == 0 {
        target.thinking_tokens = fallback.thinking_tokens;
    }
    target.peak_context_tokens = target.peak_context_tokens.max(fallback.peak_context_tokens);
}

fn usage_from_metadata(object: &serde_json::Map<String, JsonValue>, usage: &mut PierUsage) -> u8 {
    let mut found = 0;
    if let Some(value) = usage_number(
        object,
        &[
            "thinking_tokens",
            "reasoning_output_tokens",
            "reasoning_tokens",
        ],
    ) {
        usage.thinking_tokens = value;
        found |= USAGE_THINKING;
    }
    if let Some(value) = usage_number(object, &["peak_context_tokens", "peak_context"]) {
        usage.peak_context_tokens = usage.peak_context_tokens.max(value);
        found |= USAGE_PEAK;
    }
    found
}

fn usage_from_tool_metadata(
    object: &serde_json::Map<String, JsonValue>,
    usage: &mut PierUsage,
) -> u8 {
    let mut found = 0;
    if let Some(value) = usage_number(object, &["n_tool_calls", "tool_calls_total"]) {
        usage.tool_calls_total = value;
        found |= TOOL_TOTAL;
    }
    if let Some(value) = usage_number(object, &["tool_calls_valid"]) {
        usage.tool_calls_valid = value;
        found |= TOOL_VALID;
    }
    if let Some(value) = usage_number(object, &["tool_calls_invalid"]) {
        usage.tool_calls_invalid = value;
        found |= TOOL_INVALID;
    }
    found
}

fn merge_missing_tool_calls(
    target: &mut PierUsage,
    fallback: &PierUsage,
    result_fields: u8,
    _trajectory_fields: u8,
) {
    // AgentContext is authoritative when it reports a counter. Fill only
    // absent counters from the trajectory, preserving explicit zero values.
    if result_fields & TOOL_TOTAL == 0 {
        target.tool_calls_total = fallback.tool_calls_total;
    }
    if result_fields & TOOL_VALID == 0 {
        target.tool_calls_valid = fallback.tool_calls_valid;
    }
    if result_fields & TOOL_INVALID == 0 {
        target.tool_calls_invalid = fallback.tool_calls_invalid;
    }
}

struct JobPaths {
    jobs_dir: PathBuf,
    job_name: String,
    log_dir: PathBuf,
}

fn base_metadata(
    idx: usize,
    task: &DeepSweTask,
    cfg: &DeepSweConfig,
    run_id: &str,
    model: &Model,
    paths: &JobPaths,
) -> JsonValue {
    json!({
        "task_index": idx,
        "deep_swe_task_id": task.task_id,
        "category": task.category,
        "repo": task.repo,
        "repository_url": task.repository_url,
        "language": task.language,
        "base_commit_hash": task.base_commit_hash,
        "dataset_revision": cfg.dataset_revision,
        "pier_version": PIER_VERSION,
        "pier_commit": PIER_COMMIT,
        "little_coder_tag": LITTLE_CODER_TAG,
        "little_coder_revision": LITTLE_CODER_REVISION,
        "little_coder_package_version": LITTLE_CODER_PACKAGE_VERSION,
        "adapter_path": cfg.adapter_path_display,
        "run_id": run_id,
        "model_name": if model.model_name.is_empty() { &model.display_name } else { &model.model_name },
        "model_proxy": model.proxy,
        "jobs_dir": paths.jobs_dir,
        "job_name": paths.job_name,
        "job_dir": paths.jobs_dir.join(&paths.job_name),
        "pier_stdout_log": paths.log_dir.join("pier.stdout.log"),
        "pier_stderr_log": paths.log_dir.join("pier.stderr.log"),
    })
}

trait MetadataError {
    fn with_metadata_error(self, error: String) -> Self;
}
impl MetadataError for JsonValue {
    fn with_metadata_error(mut self, error: String) -> Self {
        self["error"] = JsonValue::String(error);
        self
    }
}

fn task_result_from_output(
    idx: usize,
    task: &DeepSweTask,
    cfg: &DeepSweConfig,
    run_id: &str,
    model: &Model,
    paths: &JobPaths,
    output: PierJobOutput,
) -> TaskResult {
    let reward = output.reward;
    let mut errors = output.errors;
    if let Some(error) = reward.error
        && !errors.contains(&error)
    {
        errors.push(error);
    }
    let passed = reward.value == Some(1.0)
        && !reward.apply_failed
        && output.model_patch_nonempty
        && errors.is_empty();
    let mut metadata = base_metadata(idx, task, cfg, run_id, model, paths);
    metadata["result_path"] = json!(output.result_path);
    metadata["trial_dir"] = json!(output.trial_dir);
    metadata["trajectory_path"] = json!(output.trajectory_path);
    metadata["artifact_manifest_path"] = json!(output.artifact_manifest_path);
    metadata["model_patch_path"] = json!(output.model_patch_path);
    metadata["model_patch_nonempty"] = json!(output.model_patch_nonempty);
    metadata["reward"] = json!(reward.value);
    metadata["reward_raw"] = reward.raw.clone();
    metadata["apply_failed"] = json!(reward.apply_failed);
    metadata["f2p"] = reward.raw.get("f2p").cloned().unwrap_or(JsonValue::Null);
    metadata["p2p"] = reward.raw.get("p2p").cloned().unwrap_or(JsonValue::Null);
    metadata["partial"] = reward
        .raw
        .get("partial")
        .cloned()
        .unwrap_or(JsonValue::Null);
    metadata["f2p_total"] = reward
        .raw
        .get("f2p_total")
        .cloned()
        .unwrap_or(JsonValue::Null);
    metadata["f2p_passed"] = reward
        .raw
        .get("f2p_passed")
        .cloned()
        .unwrap_or(JsonValue::Null);
    metadata["p2p_total"] = reward
        .raw
        .get("p2p_total")
        .cloned()
        .unwrap_or(JsonValue::Null);
    metadata["p2p_passed"] = reward
        .raw
        .get("p2p_passed")
        .cloned()
        .unwrap_or(JsonValue::Null);
    metadata["usage"] = json!({
        "input_tokens": output.usage.input_tokens,
        "cache_tokens": output.usage.cache_tokens,
        "output_tokens": output.usage.output_tokens,
        "thinking_tokens": output.usage.thinking_tokens,
        "peak_context_tokens": output.usage.peak_context_tokens,
        "tool_calls_total": output.usage.tool_calls_total,
        "tool_calls_valid": output.usage.tool_calls_valid,
        "tool_calls_invalid": output.usage.tool_calls_invalid,
    });
    if !errors.is_empty() {
        metadata["error"] = json!(errors.join("; "));
    }
    TaskResult::new(
        runner_task_id(idx),
        passed,
        if passed { 1.0 } else { 0.0 },
        vec![task.category.clone()],
    )
    .with_metadata(Some(metadata))
}

/// Tool revisions and adapter contents are part of checkpoint identity. The
/// dataset revision itself is added by `runner::dataset_scope` because it is
/// configurable per run.
pub fn tool_checkpoint_identity(config_value: &yaml_serde::Value) -> JsonValue {
    let adapter_setting = config::extract_string(config_value, "adapter_path")
        .unwrap_or_else(|| DEFAULT_ADAPTER_PATH.to_string());
    let adapter_path = resolve_adapter_path(&adapter_setting);
    let little_coder_root = std::env::var("LITTLE_CODER_ROOT")
        .ok()
        .map(PathBuf::from)
        .or_else(|| {
            dirs::home_dir().map(|home| {
                home.join(".cache/llm-benchmark-runner/little-coder")
                    .join(LITTLE_CODER_REVISION)
            })
        });
    let lockfile_hash = little_coder_root
        .map(|root| hash_file(&root.join("package-lock.json")))
        .unwrap_or_else(|| "missing".to_string());
    json!({
        "pier_version": PIER_VERSION,
        "pier_commit": PIER_COMMIT,
        "little_coder_tag": LITTLE_CODER_TAG,
        "little_coder_revision": LITTLE_CODER_REVISION,
        "little_coder_package_version": LITTLE_CODER_PACKAGE_VERSION,
        "little_coder_pi_requirement": LITTLE_CODER_PI_REQUIREMENT,
        "little_coder_node_requirement": LITTLE_CODER_NODE_REQUIREMENT,
        "little_coder_lockfile_sha256": lockfile_hash,
        "adapter_path": adapter_setting,
        "adapter_sha256": hash_file(&adapter_path),
    })
}

fn hash_file(path: &Path) -> String {
    match fs::read(path) {
        Ok(bytes) => format!("{:x}", Sha256::digest(bytes)),
        Err(_) => "missing".to_string(),
    }
}

pub fn resolved_dataset_revision(config_value: &yaml_serde::Value) -> String {
    config::extract_string(config_value, "dataset_revision")
        .unwrap_or_else(|| DEEP_SWE_DEFAULT_REVISION.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::Client;
    use std::ffi::OsStr;
    use std::os::unix::fs::PermissionsExt;

    const BASE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn write_task(root: &Path, directory: &str, task_id: &str, category: &str) {
        let task = root.join(directory);
        fs::create_dir_all(task.join("environment")).unwrap();
        fs::create_dir_all(task.join("tests")).unwrap();
        fs::write(task.join("instruction.md"), "exact task instruction\n").unwrap();
        fs::write(task.join("environment/Dockerfile"), "FROM python:3.12\n").unwrap();
        fs::write(task.join("tests/test.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        fs::write(
            task.join("task.toml"),
            format!(
                "[metadata]\ncategory = \"{category}\"\ntask_id = \"{task_id}\"\nrepository_url = \"https://github.com/example/{task_id}.git\"\nlanguage = \"rust\"\nbase_commit_hash = \"{BASE}\"\n\n[agent]\ntimeout_sec = 2.0\n\n[verifier]\ntimeout_sec = 2.0\n"
            ),
        )
        .unwrap();
    }

    fn fixture() -> (tempfile::TempDir, PathBuf) {
        let temporary = tempfile::tempdir().unwrap();
        let tasks = temporary.path().join("tasks");
        fs::create_dir_all(&tasks).unwrap();
        write_task(&tasks, "task-b", "task-b", "python");
        write_task(&tasks, "task-a", "task-a", "rust");
        (temporary, tasks)
    }

    fn model(name: &str) -> Model {
        Model {
            model_name: name.to_string(),
            display_name: name.to_string(),
            cmd: String::new(),
            proxy: "http://127.0.0.1:8080/v1".to_string(),
            cmd_stop: None,
            set_params: None,
            rate_limit_ms: None,
        }
    }

    fn tracker() -> TokenTracker {
        TokenTracker::new(Client::new("http://127.0.0.1:8080/v1").unwrap())
    }

    fn fake_pier(directory: &Path, mode: &str) -> PathBuf {
        let path = directory.join(format!("fake-pier-{mode}.py"));
        let script = format!(
            r#"#!/usr/bin/env python3
import json
import pathlib
import sys
import time

args = sys.argv[1:]
if '--version' in args:
    print('0.3.1')
    raise SystemExit(0)
if '{mode}' == 'timeout':
    time.sleep(30)
jobs = pathlib.Path(args[args.index('-o') + 1])
name = args[args.index('--job-name') + 1]
job = jobs / name
trial = job / 'trial-0'
(trial / 'agent').mkdir(parents=True, exist_ok=True)
(trial / 'artifacts').mkdir(parents=True, exist_ok=True)
(trial / 'verifier').mkdir(parents=True, exist_ok=True)
if '{mode}' != 'missing-result':
    result = {{
        'agent_result': {{
            'n_input_tokens': 13,
            'n_cache_tokens': 2,
            'n_output_tokens': 7,
            'thinking_tokens': 3,
            'metadata': {{'n_tool_calls': 2, 'tool_calls_valid': 1, 'tool_calls_invalid': 1}},
        }},
    }}
    if '{mode}' == 'thinking-fallback':
        del result['agent_result']['thinking_tokens']
    if '{mode}' == 'partial-usage':
        for key in ('n_input_tokens', 'n_cache_tokens', 'n_output_tokens'):
            del result['agent_result'][key]
    if '{mode}' == 'agent-error':
        result['exception_info'] = {{'type': 'RuntimeError', 'message': 'model failed'}}
    (trial / 'result.json').write_text(json.dumps(result) if '{mode}' != 'malformed-result' else '{{')
trajectory = {{'schema_version': 'ATIF-v1.7', 'steps': [], 'extra': {{'adapter': 'deep-swe-1', 'profile': {{}}}}}}
if '{mode}' == 'thinking-fallback':
    trajectory['final_metrics'] = {{'extra': {{'thinking_tokens': 4, 'peak_context_tokens': 9}}}}
if '{mode}' == 'partial-usage':
    trajectory['final_metrics'] = {{'total_prompt_tokens': 13, 'total_cached_tokens': 2, 'total_completion_tokens': 7, 'extra': {{'thinking_tokens': 4, 'peak_context_tokens': 9}}}}
(trial / 'agent' / 'trajectory.json').write_text(json.dumps(trajectory))
if '{mode}' != 'missing-manifest':
    (trial / 'artifacts' / 'manifest.json').write_text('{{' if '{mode}' == 'malformed-manifest' else json.dumps([]))
(trial / 'artifacts' / 'model.patch').write_text('' if '{mode}' == 'empty-patch' else 'diff --git a/a b/a\\n')
if '{mode}' not in ('missing-reward', 'sentinel-text'):
    reward = {{'reward': 0 if '{mode}' in ('fail', 'partial') else 1, 'apply_failed': 1 if '{mode}' == 'apply-failed' else 0, 'f2p': 1, 'p2p': 1}}
    if '{mode}' == 'partial':
        reward['reward'] = 0.5
    (trial / 'verifier' / 'reward.json').write_text('{{' if '{mode}' == 'malformed-reward' else json.dumps(reward))
if '{mode}' in ('sentinel', 'sentinel-text'):
    (trial / 'verifier' / 'reward.txt').write_text('-1\n')
"#
        );
        fs::write(&path, script).unwrap();
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&path, permissions).unwrap();
        path
    }

    fn config(
        tasks: &Path,
        output: &Path,
        pier: &Path,
        timeout_secs: u64,
        task_ids: &[&str],
    ) -> yaml_serde::Value {
        yaml_serde::to_value(json!({
            "_dataset_path": tasks,
            "_pier_bin": pier,
            "_skip_docker_preflight": true,
            "_skip_pier_version_check": true,
            "_timeout_secs": timeout_secs,
            "output_dir": output,
            "task_ids": task_ids,
        }))
        .unwrap()
    }

    #[test]
    fn parses_repository_url_and_selects_tasks_deterministically() {
        let (_temporary, tasks) = fixture();
        let loaded = load_tasks(&tasks, None).unwrap();
        assert_eq!(
            loaded
                .iter()
                .map(|task| task.task_id.as_str())
                .collect::<Vec<_>>(),
            vec!["task-a", "task-b"]
        );
        assert_eq!(loaded[0].repo, "example/task-a");
        assert_eq!(loaded[0].base_commit_hash, BASE);
        let selected = load_tasks(&tasks, Some(&["task-b".to_string()])).unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].task_id, "task-b");
    }

    #[test]
    fn default_selection_is_the_single_smoke_task() {
        let (_temporary, tasks) = fixture();
        let config = yaml_serde::to_value(json!({
            "_dataset_path": tasks,
            "_skip_docker_preflight": true,
            "_skip_pier_version_check": true,
        }))
        .unwrap();
        let parsed = parse_config(&config).unwrap();
        assert_eq!(parsed.task_ids, Some(vec![DEFAULT_TASK_ID.to_string()]));
    }

    #[test]
    fn rejects_duplicate_ids_missing_files_and_plural_category() {
        let (temporary, tasks) = fixture();
        write_task(&tasks, "duplicate-directory", "task-a", "rust");
        let error = load_tasks(&tasks, None).unwrap_err().to_string();
        assert!(error.contains("duplicate DeepSWE task_id"));
        fs::remove_file(tasks.join("task-a/instruction.md")).unwrap();
        let error = parse_task(&tasks.join("task-a")).unwrap_err().to_string();
        assert!(error.contains("instruction.md"));

        let other = temporary.path().join("plural");
        fs::create_dir_all(&other).unwrap();
        write_task(&other, "one", "one", "rust");
        let toml = other.join("one/task.toml");
        let content = fs::read_to_string(&toml)
            .unwrap()
            .replace("category = \"rust\"", "categories = [\"rust\"]");
        fs::write(toml, content).unwrap();
        assert!(parse_task(&other.join("one")).is_err());
    }

    #[test]
    fn pier_cli_and_environment_use_verified_contract() {
        let (_temporary, tasks) = fixture();
        let task = parse_task(&tasks.join("task-a")).unwrap();
        let temporary = tempfile::tempdir().unwrap();
        let pier = fake_pier(temporary.path(), "pass");
        let cfg = parse_config(&config(&tasks, temporary.path(), &pier, 5, &["task-a"])).unwrap();
        let args: Vec<String> =
            pier_args(&task, &cfg, &model("test-model"), Path::new("/jobs"), "job")
                .into_iter()
                .map(|arg| arg.to_string_lossy().to_string())
                .collect();
        assert!(args.contains(&"--agent-import-path".to_string()));
        assert!(!args.contains(&"--agent".to_string()));
        // Pier 0.3.1 has no --agent-timeout-sec option. The timeout is
        // forwarded through DEEP_SWE_AGENT_TIMEOUT for PiRpc instead.
        assert!(!args.contains(&"--agent-timeout-sec".to_string()));
        assert!(args.windows(2).any(|pair| pair == ["--env", "docker"]));
        assert!(args.windows(2).any(|pair| pair == ["-n", "1"]));
        assert!(args.windows(2).any(|pair| pair == ["-k", "1"]));
        assert!(args.windows(2).any(|pair| pair == ["-o", "/jobs"]));
        assert!(
            args.windows(2)
                .any(|pair| pair == ["--model", "llamacpp/test-model"])
        );
        let slash_args = pier_args(
            &task,
            &cfg,
            &model("Qwen/Qwen3-32B"),
            Path::new("/jobs"),
            "job",
        );
        assert!(slash_args.windows(2).any(|pair| {
            pair[0] == OsStr::new("--model") && pair[1] == OsStr::new("llamacpp/Qwen/Qwen3-32B")
        }));
        let prefixed_args = pier_args(
            &task,
            &cfg,
            &model("llamacpp/test-model"),
            Path::new("/jobs"),
            "job",
        );
        assert!(prefixed_args.windows(2).any(|pair| {
            pair[0] == OsStr::new("--model") && pair[1] == OsStr::new("llamacpp/test-model")
        }));
        let environment = pier_environment(&task, &cfg, &model("test-model"));
        assert_eq!(
            environment["DEEP_SWE_PROXY_URL"],
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(environment["DEEP_SWE_BASE_COMMIT"], BASE);
        assert_eq!(environment["DEEP_SWE_AGENT_TIMEOUT"], "2");
        assert_eq!(environment["LITTLE_CODER_TB_MODE"], "0");
    }

    #[test]
    fn task_commit_prefixes_are_validated_without_truncating_full_hashes() {
        for valid in ["68dafce", "72ebef44b8e024d877250f055eea60cdfaa4506", BASE] {
            validate_commit_prefix(valid, "test").unwrap();
        }
        for invalid in ["abc123", "not-a-commit", &format!("{BASE}0")] {
            validate_commit_prefix(invalid, "test").unwrap_err();
        }
    }

    #[test]
    fn dataset_checkout_root_loads_tasks_subdirectory() {
        let (temporary, _tasks) = fixture();
        let benchmark = DeepSweBenchmark::default();
        let config = yaml_serde::to_value(json!({
            "_dataset_path": temporary.path(),
            "_skip_docker_preflight": true,
            "_skip_pier_version_check": true,
            "task_ids": ["task-a", "task-b"],
        }))
        .unwrap();
        benchmark.pre_execute(&config).unwrap();
        assert_eq!(benchmark.task_count(), Some(2));
        assert_eq!(benchmark.progress(), Some((0, 2)));
    }

    #[test]
    fn fake_pier_pass_fail_and_token_delta() {
        let (temporary, tasks) = fixture();
        let output = temporary.path().join("output");
        let pier = fake_pier(temporary.path(), "pass");
        let benchmark = DeepSweBenchmark::default();
        benchmark
            .pre_execute(&config(&tasks, &output, &pier, 10, &["task-a"]))
            .unwrap();
        assert_eq!(benchmark.task_count(), Some(1));
        assert_eq!(benchmark.progress(), Some((0, 1)));
        let mut tokens = tracker();
        let before = tokens.snapshot();
        let result = benchmark
            .execute_one(&model("test-model"), &yaml_serde::Value::Null, &mut tokens)
            .unwrap()
            .unwrap();
        assert!(result.passed);
        assert_eq!(result.score, 1.0);
        let after = tokens.snapshot();
        assert_eq!((after.0 - before.0, after.1 - before.1), (7, 3));
        assert_eq!(tokens.tool_call_snapshot(), (2, 1, 1));
        let metadata = result.metadata.unwrap();
        assert_eq!(metadata["usage"]["input_tokens"], 11);
        assert_eq!(metadata["reward"], 1.0);
        assert!(
            benchmark
                .execute_one(&model("test-model"), &yaml_serde::Value::Null, &mut tokens)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn result_tool_counts_are_not_overwritten_by_trajectory_extra() {
        let temporary = tempfile::tempdir().unwrap();
        let trajectory_path = temporary.path().join("trajectory.json");
        let result = json!({
            "agent_result": {
                "n_input_tokens": 13,
                "n_cache_tokens": 2,
                "n_output_tokens": 7,
                "metadata": {
                    "n_tool_calls": 2,
                    "tool_calls_valid": 1,
                    "tool_calls_invalid": 1
                }
            }
        });
        fs::write(
            &trajectory_path,
            json!({
                "final_metrics": {
                    "total_prompt_tokens": 13,
                    "total_cached_tokens": 2,
                    "total_completion_tokens": 7
                },
                "extra": {
                    "n_tool_calls": 9,
                    "tool_calls_valid": 8,
                    "tool_calls_invalid": 1
                }
            })
            .to_string(),
        )
        .unwrap();
        let mut errors = Vec::new();
        let usage = parse_usage(&result, Some(&trajectory_path), &mut errors);
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(usage.tool_calls_total, 2);
        assert_eq!(usage.tool_calls_valid, 1);
        assert_eq!(usage.tool_calls_invalid, 1);
    }

    #[test]
    fn atif_extra_thinking_tokens_are_not_dropped() {
        let (temporary, tasks) = fixture();
        let output = temporary.path().join("output");
        let pier = fake_pier(temporary.path(), "thinking-fallback");
        let benchmark = DeepSweBenchmark::default();
        benchmark
            .pre_execute(&config(&tasks, &output, &pier, 10, &["task-a"]))
            .unwrap();
        let mut tokens = tracker();
        let before = tokens.snapshot();
        let result = benchmark
            .execute_one(&model("test-model"), &yaml_serde::Value::Null, &mut tokens)
            .unwrap()
            .unwrap();
        assert!(result.passed);
        assert_eq!(
            result.metadata.as_ref().unwrap()["usage"]["thinking_tokens"],
            4
        );
        assert_eq!(
            result.metadata.as_ref().unwrap()["usage"]["peak_context_tokens"],
            9
        );
        let after = tokens.snapshot();
        assert_eq!((after.0 - before.0, after.1 - before.1), (7, 4));
    }

    #[test]
    fn partial_result_usage_is_filled_from_trajectory_without_overwriting_result() {
        let (temporary, tasks) = fixture();
        let output = temporary.path().join("output");
        let pier = fake_pier(temporary.path(), "partial-usage");
        let benchmark = DeepSweBenchmark::default();
        benchmark
            .pre_execute(&config(&tasks, &output, &pier, 10, &["task-a"]))
            .unwrap();
        let mut tokens = tracker();
        let before = tokens.snapshot();
        let result = benchmark
            .execute_one(&model("test-model"), &yaml_serde::Value::Null, &mut tokens)
            .unwrap()
            .unwrap();
        assert!(result.passed);
        let usage = &result.metadata.as_ref().unwrap()["usage"];
        assert_eq!(usage["input_tokens"], 11);
        assert_eq!(usage["cache_tokens"], 2);
        assert_eq!(usage["output_tokens"], 7);
        assert_eq!(usage["thinking_tokens"], 3);
        assert_eq!(usage["peak_context_tokens"], 9);
        let after = tokens.snapshot();
        assert_eq!((after.0 - before.0, after.1 - before.1), (7, 3));
    }

    #[test]
    fn fake_pier_reward_sentinel_partial_and_malformed_outputs_never_pass() {
        for (mode, expected_error) in [
            ("fail", None),
            ("agent-error", Some("Pier trial exception")),
            ("partial", Some("non-binary")),
            ("sentinel", Some("sentinel")),
            ("sentinel-text", Some("sentinel")),
            ("apply-failed", Some("apply_failed")),
            ("missing-reward", Some("missing verifier")),
            ("malformed-reward", Some("malformed reward.json")),
            ("empty-patch", Some("model.patch")),
            ("malformed-manifest", Some("malformed artifact manifest")),
            ("missing-manifest", Some("missing artifact manifest")),
            ("missing-result", Some("missing or malformed Pier outputs")),
            (
                "malformed-result",
                Some("missing or malformed Pier outputs"),
            ),
        ] {
            let (temporary, tasks) = fixture();
            let output = temporary.path().join("output");
            let pier = fake_pier(temporary.path(), mode);
            let benchmark = DeepSweBenchmark::default();
            benchmark
                .pre_execute(&config(&tasks, &output, &pier, 10, &["task-a"]))
                .unwrap();
            let result = benchmark
                .execute_one(
                    &model("test-model"),
                    &yaml_serde::Value::Null,
                    &mut tracker(),
                )
                .unwrap()
                .unwrap();
            assert!(!result.passed, "mode {mode} unexpectedly passed");
            let metadata = result.metadata.unwrap();
            if let Some(expected) = expected_error {
                assert!(
                    metadata["error"].as_str().unwrap_or("").contains(expected),
                    "mode {mode}: {}",
                    metadata["error"]
                );
            }
        }
    }

    #[test]
    fn fake_pier_timeout_is_killed() {
        let (temporary, tasks) = fixture();
        let output = temporary.path().join("output");
        let pier = fake_pier(temporary.path(), "timeout");
        let benchmark = DeepSweBenchmark::default();
        benchmark
            .pre_execute(&config(&tasks, &output, &pier, 1, &["task-a"]))
            .unwrap();
        let started = Instant::now();
        let error = benchmark
            .execute_one(
                &model("test-model"),
                &yaml_serde::Value::Null,
                &mut tracker(),
            )
            .unwrap_err();
        assert!(error.to_string().contains("timed out"));
        assert!(started.elapsed() < Duration::from_secs(10));
        assert_eq!(ACTIVE_PIER_PID.load(Ordering::Acquire), 0);
    }

    #[test]
    fn tool_identity_tracks_adapter_bytes() {
        let temporary = tempfile::tempdir().unwrap();
        let adapter = temporary.path().join("adapter.py");
        fs::write(&adapter, "first").unwrap();
        let cfg = yaml_serde::to_value(json!({"adapter_path": adapter})).unwrap();
        let first = tool_checkpoint_identity(&cfg);
        fs::write(&adapter, "second").unwrap();
        let second = tool_checkpoint_identity(&cfg);
        assert_ne!(first["adapter_sha256"], second["adapter_sha256"]);
        assert_eq!(first["pier_version"], PIER_VERSION);
        assert_eq!(first["little_coder_revision"], LITTLE_CODER_REVISION);
    }

    #[test]
    fn rearm_resets_cursor_and_uses_fresh_job_identity() {
        let (temporary, tasks) = fixture();
        let output = temporary.path().join("output");
        let pier = fake_pier(temporary.path(), "pass");
        let benchmark = DeepSweBenchmark::default();
        let cfg = config(&tasks, &output, &pier, 10, &["task-a"]);
        benchmark.pre_execute(&cfg).unwrap();
        let first = benchmark
            .execute_one(&model("one"), &yaml_serde::Value::Null, &mut tracker())
            .unwrap()
            .unwrap();
        benchmark.pre_execute(&cfg).unwrap();
        assert_eq!(benchmark.progress(), Some((0, 1)));
        let second = benchmark
            .execute_one(&model("two"), &yaml_serde::Value::Null, &mut tracker())
            .unwrap()
            .unwrap();
        assert_ne!(
            first.metadata.as_ref().unwrap()["job_name"],
            second.metadata.as_ref().unwrap()["job_name"]
        );
    }
}
