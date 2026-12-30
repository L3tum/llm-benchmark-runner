use crate::benchmarks::Benchmark;
use crate::config::{self, Model};
use crate::docker_runner::{DockerRunConfig, DockerRunner};
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::{Context, Result};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Default ref (branch or commit) for the `TerminalBench` dataset.
///
/// Pin this to a specific commit hash in production to guarantee
/// reproducible task sets.  Using `main` means the dataset can change
/// under you between runs.
const TERMINAL_BENCH_REF: &str = "main";

/// Env var that overrides [`TERMINAL_BENCH_REF`] with a pinned commit, so
/// task data can be made reproducible and auditable per run.
const TERMINAL_BENCH_COMMIT_ENV: &str = "TERMINAL_BENCH_COMMIT";

/// Base URL for the `TerminalBench` GitHub raw content (ref appended at runtime).
const TERMINAL_BENCH_BASE: &str =
    "https://raw.githubusercontent.com/harbor-framework/terminal-bench-2-1";

/// Resolve the ref (branch or commit) used to fetch `TerminalBench` task data.
///
/// SECURITY (H2): the dataset is unpinned external task data — `allow_internet`
/// and every other task field come from it. The default is the `main`
/// branch, which can change under you. Set the `TERMINAL_BENCH_COMMIT` env
/// var to a specific commit to pin the source; the resolved ref is logged
/// wherever it is used. A pinned commit is not the same as a verified one —
/// treat the dataset as untrusted input and verify the source before
/// trusting it (see README, `TerminalBench` section).
///
/// Return the exact revision selected for task downloads and cache keys. The
/// runner can use this stable helper when constructing checkpoint identities;
/// `pre_execute` captures the value so the rest of a run cannot observe a
/// later environment change.
#[must_use]
pub fn terminal_bench_dataset_revision() -> String {
    match std::env::var(TERMINAL_BENCH_COMMIT_ENV) {
        Ok(v) if !v.trim().is_empty() => v.trim().to_string(),
        _ => TERMINAL_BENCH_REF.to_string(),
    }
}

/// Log which dataset ref is in use for this run (called once at download
/// time and again before validation).
fn log_dataset_ref(ref_: &str) {
    if ref_ == TERMINAL_BENCH_REF {
        eprintln!(
            "  TerminalBench: dataset source is the UNPINNED '{ref_}' branch of {TERMINAL_BENCH_BASE}. Task definitions (including allow_internet) can change between runs. Set {TERMINAL_BENCH_COMMIT_ENV}=<commit> to pin and verify a specific dataset commit."
        );
    } else {
        eprintln!(
            "  TerminalBench: using pinned dataset ref '{ref_}' from {TERMINAL_BENCH_COMMIT_ENV} - verify this commit is a dataset version you trust before running tasks from it."
        );
    }
}

/// Write `data` to `path` atomically: write to a temp file in the same
/// directory, then `rename` into place. A crash mid-download leaves the
/// previous (checksum-verified) cache file intact rather than a corrupt one.
fn atomic_write(path: &Path, data: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, data)?;
    fs::rename(&tmp, path).inspect_err(|_e| {
        let _ = fs::remove_file(&tmp);
    })?;
    Ok(())
}

/// Validate one path component from the remote dataset.  Dataset names are
/// sometimes namespaced (for example, `terminal-bench/adaptive-rejection`);
/// only the component after the namespace is used as a local path component.
fn validate_task_name_component(task_name: &str) -> Result<()> {
    if task_name.is_empty()
        || task_name == "."
        || task_name == ".."
        || !task_name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
    {
        return Err(anyhow::anyhow!(
            "invalid terminal_bench task name from dataset: {task_name:?}"
        ));
    }
    Ok(())
}

/// Convert a manifest/task.toml name to the local directory name.  Terminal
/// Bench 2.1 uses `terminal-bench/<task>` in both dataset.toml and task.toml;
/// the files themselves live under `tasks/<task>`.
fn normalize_task_name(task_name: &str) -> Result<String> {
    let local_name = if let Some((namespace, local_name)) = task_name.split_once('/') {
        validate_task_name_component(namespace)
            .with_context(|| format!("invalid task namespace in {task_name:?}"))?;
        local_name
    } else {
        task_name
    };
    validate_task_name_component(local_name)?;
    Ok(local_name.to_string())
}

fn terminal_task_file_url(ref_: &str, task_name: &str, file: &str) -> Result<String> {
    let local_name = normalize_task_name(task_name)?;
    Ok(format!(
        "{TERMINAL_BENCH_BASE}/{ref_}/tasks/{local_name}/{file}"
    ))
}

/// Validate a task name from the remote dataset before it is used in a file
/// path.  Local components must match `^[a-z0-9._-]+$` (no path separators,
/// no `..`); the canonical `terminal-bench/` namespace is stripped first.
/// Returns the safe `PathBuf` under `tasks_dir` on success.
fn validate_task_name(task_name: &str, tasks_dir: &Path) -> Result<PathBuf> {
    // Accept the dataset's canonical namespace as a convenience for callers,
    // while continuing to reject arbitrary path separators such as `a/b`.
    let local_name = task_name
        .strip_prefix("terminal-bench/")
        .unwrap_or(task_name);
    validate_task_name_component(local_name)?;
    let dir = tasks_dir.join(local_name);
    // Belt-and-suspenders: if both tasks_dir and dir exist, confirm the
    // canonical path stays under the canonical tasks_dir.
    if tasks_dir.exists() && dir.exists() {
        let canon_base = tasks_dir.canonicalize()?;
        let canon_dir = dir.canonicalize()?;
        if !canon_dir.starts_with(&canon_base) {
            return Err(anyhow::anyhow!(
                "terminal_bench task path escapes tasks_dir: {task_name:?}"
            ));
        }
    }
    Ok(dir)
}

pub struct TerminalBenchBenchmark {
    /// Internal iteration state protected by Mutex for `execute_one`
    state: Mutex<TerminalBenchState>,
}

struct TerminalBenchState {
    tasks: Vec<TerminalBenchTask>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
    config: TerminalBenchConfig,
}

#[derive(Debug, Clone, Deserialize)]
struct TerminalBenchTask {
    #[serde(flatten)]
    metadata: TaskMetadata,
    #[serde(default)]
    environment: Option<EnvConfig>,
}

impl TerminalBenchTask {
    fn name(&self) -> &str {
        self.metadata
            .task_info
            .as_ref()
            .map_or("", |info| info.name.as_str())
    }

    /// Return the safe local cache-directory component while `name()` keeps
    /// the upstream (possibly namespaced) dataset name for remote URLs.
    fn local_name(&self) -> Result<String> {
        normalize_task_name(self.name())
    }
}

#[derive(Debug, Clone, Deserialize)]
struct TaskMetadata {
    #[serde(rename = "task")]
    task_info: Option<TaskInfo>,
    #[serde(default)]
    metadata: Option<TaskDetails>,
}

#[derive(Debug, Clone, Deserialize)]
struct TaskInfo {
    #[serde(default)]
    name: String,
}

#[derive(Debug, Clone, Deserialize)]
struct TaskDetails {
    #[serde(default = "default_difficulty")]
    difficulty: String,
    #[serde(default = "default_category")]
    category: String,
}

fn default_difficulty() -> String {
    "medium".to_string()
}

fn default_category() -> String {
    "other".to_string()
}

#[derive(Debug, Clone, Deserialize)]
struct EnvConfig {
    #[serde(default)]
    docker_image: String,
    #[serde(default)]
    cpus: u64,
    #[serde(default = "default_memory")]
    memory_mb: u64,
    #[serde(default = "default_storage")]
    storage_mb: u64,
    #[serde(default)]
    gpus: u64,
    #[serde(default)]
    allow_internet: bool,
}

fn default_memory() -> u64 {
    4096
}

fn default_storage() -> u64 {
    10240
}

#[derive(Debug, Clone)]
struct TerminalBenchConfig {
    max_iterations: usize,
    timeout_secs: u64,
    dataset_revision: String,
    cache_dir: PathBuf,
}

impl Default for TerminalBenchBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(TerminalBenchState {
                tasks: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
                config: TerminalBenchConfig {
                    max_iterations: 50,
                    timeout_secs: 900, // 15 min default
                    dataset_revision: String::new(),
                    cache_dir: PathBuf::new(),
                },
            }),
        }
    }
}

impl TerminalBenchBenchmark {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Benchmark for TerminalBenchBenchmark {
    fn name(&self) -> &'static str {
        "terminal_bench"
    }

    fn display_name(&self) -> &'static str {
        "TerminalBench 2.1"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::ToolUse
    }

    fn supports_task_resume(&self) -> bool {
        true
    }

    fn load_completed_ids(&self, ids: &std::collections::HashSet<String>) -> usize {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let matched = ids
            .iter()
            .filter(|id| {
                id.strip_prefix("task-")
                    .and_then(|n| n.parse::<usize>().ok())
                    .is_some_and(|n| n < state.tasks.len())
            })
            .count();
        state.completed_ids = ids.clone();
        matched
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let num_samples = config::extract_usize(config, "num_samples");
        let max_iterations = config::extract_usize(config, "max_iterations").unwrap_or(50);
        let timeout_secs = config::extract_u64(config, "timeout_secs").unwrap_or(900);
        let categories = config::extract_string_vec(config, "categories");

        // Resolve the dataset revision once and use its revision-specific
        // cache for every download for the rest of this run.
        let dataset_revision = terminal_bench_dataset_revision();
        let cache_dir = cache_dir_for_revision(&dataset_revision)?;
        let tasks = download_tasks(&dataset_revision, &cache_dir)?;

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.tasks = filter_tasks(tasks, &categories, num_samples);
        state.config = TerminalBenchConfig {
            max_iterations,
            timeout_secs,
            dataset_revision,
            cache_dir,
        };
        state.current_idx = 0;
        state.completed_ids.clear();

        println!("  TerminalBench: {} tasks loaded", state.tasks.len());
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (task, cfg, idx) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if state.current_idx >= state.tasks.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{idx}")) {
                    state.current_idx += 1;
                    continue;
                }
                let task = state.tasks[idx].clone();
                let cfg = state.config.clone();
                state.current_idx += 1;
                break (task, cfg, idx);
            }
        };

        let result = execute_single_task(&task, idx, model, &cfg, tracker)?;
        // Token counts populated by runner.rs from tracker delta
        Ok(Some(result))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(b, "TerminalBench", "accuracy", None, None)
    }
}

/// Download `TerminalBench` 2.1 tasks from GitHub
/// Read both the legacy string form and the object form used by Terminal
/// Bench 2.1's dataset.toml.  Object entries contain a namespaced `name` such
/// as `terminal-bench/example`; local cache paths and upstream URLs are kept
/// as separate values.
fn manifest_task_entries(dataset: &toml::Value) -> Result<Vec<(String, String)>> {
    let entries = dataset
        .get("tasks")
        .and_then(|value| value.as_array())
        .ok_or_else(|| anyhow::anyhow!("dataset.toml has no tasks array"))?;
    let mut names = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for entry in entries {
        let raw_name = entry
            .as_str()
            .or_else(|| entry.get("name").and_then(|value| value.as_str()))
            .ok_or_else(|| {
                anyhow::anyhow!("dataset.toml task entry must be a string or have a name field")
            })?;
        let local_name = normalize_task_name(raw_name)
            .with_context(|| format!("invalid dataset.toml task name {raw_name:?}"))?;
        if !seen.insert(local_name.clone()) {
            return Err(anyhow::anyhow!(
                "dataset.toml contains duplicate task name {local_name:?}"
            ));
        }
        // The manifest name is already the upstream path.  In particular,
        // legacy string entries may be unnamespaced while 2.1 object entries
        // are namespaced; never invent a namespace for those URLs.
        names.push((local_name, raw_name.to_string()));
    }
    if names.is_empty() {
        return Err(anyhow::anyhow!("dataset.toml contains no tasks"));
    }
    Ok(names)
}

#[cfg(test)]
fn manifest_task_names(dataset: &toml::Value) -> Result<Vec<String>> {
    Ok(manifest_task_entries(dataset)?
        .into_iter()
        .map(|(local_name, _)| local_name)
        .collect())
}

fn remove_path(path: &Path) -> Result<()> {
    if path.is_dir() {
        fs::remove_dir_all(path)?;
    } else if path.exists() {
        fs::remove_file(path)?;
    }
    Ok(())
}

const TERMINAL_BENCH_CACHE_FORMAT: &str = "terminal-bench cache v2";

fn cache_completion_marker(dataset_revision: &str) -> String {
    format!("{TERMINAL_BENCH_CACHE_FORMAT}\ndataset_revision={dataset_revision}\n")
}

/// A completion marker is valid only for the exact dataset revision whose
/// files were downloaded. In particular, a v1 marker or a marker for another
/// `TERMINAL_BENCH_COMMIT` must never be treated as a reusable cache.
fn task_cache_matches_revision(tasks_dir: &Path, dataset_revision: &str) -> bool {
    fs::read_to_string(tasks_dir.join(".complete"))
        .is_ok_and(|marker| marker == cache_completion_marker(dataset_revision))
}

/// Publish a fully downloaded staging directory as the cache.  The revisioned
/// completion marker is written before the rename, and an incomplete old cache
/// is moved aside rather than being mistaken for a valid cache on the next run.
fn publish_task_cache(staging_dir: &Path, tasks_dir: &Path, dataset_revision: &str) -> Result<()> {
    atomic_write(
        &staging_dir.join(".complete"),
        cache_completion_marker(dataset_revision).as_bytes(),
    )?;
    let parent = tasks_dir
        .parent()
        .ok_or_else(|| anyhow::anyhow!("task cache path has no parent"))?;
    let backup = parent.join(format!("tasks.backup.{}", std::process::id()));
    if backup.exists() {
        remove_path(&backup)?;
    }

    let had_previous = tasks_dir.exists();
    if had_previous {
        fs::rename(tasks_dir, &backup)?;
    }
    match fs::rename(staging_dir, tasks_dir) {
        Ok(()) => {
            if had_previous {
                let _ = remove_path(&backup);
            }
            Ok(())
        }
        Err(error) => {
            if had_previous {
                fs::rename(&backup, tasks_dir)?;
            }
            Err(error.into())
        }
    }
}

/// Download `TerminalBench` 2.1 tasks from GitHub.  A cache is published only
/// after every required task file has been downloaded and parsed successfully.
fn download_tasks(dataset_revision: &str, cache_dir: &Path) -> Result<Vec<TerminalBenchTask>> {
    fs::create_dir_all(cache_dir)?;
    let tasks_dir = cache_dir.join("tasks");

    // An old cache without the exact revision marker may be partial or may
    // belong to another dataset revision, so rebuild it.
    if task_cache_matches_revision(&tasks_dir, dataset_revision) {
        match load_tasks_from_dir(&tasks_dir) {
            Ok(tasks) if !tasks.is_empty() => return Ok(tasks),
            Ok(_) => eprintln!("  Warning: TerminalBench cache is empty; rebuilding it"),
            Err(error) => {
                eprintln!(
                    "  Warning: TerminalBench cache is incomplete, rebuilding it ({error:#})"
                );
            }
        }
    }

    println!("  Downloading TerminalBench 2.1 tasks...");
    log_dataset_ref(dataset_revision);

    let dataset_url = format!("{TERMINAL_BENCH_BASE}/{dataset_revision}/tasks/dataset.toml");
    let dataset_bytes =
        crate::download::download_with_retry_bytes(&dataset_url, 3, 30, "llm-benchmark-runner")?;
    let dataset_content = String::from_utf8_lossy(&dataset_bytes).to_string();
    let dataset: toml::Value =
        toml::from_str(&dataset_content).context("Failed to parse dataset.toml")?;
    let task_entries = manifest_task_entries(&dataset)?;

    let staging_dir = cache_dir.join(format!("tasks.tmp.{}", std::process::id()));
    if staging_dir.exists() {
        remove_path(&staging_dir)?;
    }
    fs::create_dir(&staging_dir)?;

    let download_result = (|| -> Result<()> {
        for (task_name, remote_name) in &task_entries {
            let task_dir = validate_task_name(task_name, &staging_dir)?;
            fs::create_dir_all(&task_dir)?;

            let task_url = terminal_task_file_url(dataset_revision, remote_name, "task.toml")?;
            let bytes = crate::download::download_with_retry_bytes(
                &task_url,
                2,
                30,
                "llm-benchmark-runner",
            )
            .with_context(|| format!("failed to download task.toml for {task_name}"))?;
            atomic_write(
                &task_dir.join("task.toml"),
                String::from_utf8_lossy(&bytes).as_bytes(),
            )?;

            let instr_url =
                terminal_task_file_url(dataset_revision, remote_name, "instruction.md")?;
            let bytes = crate::download::download_with_retry_bytes(
                &instr_url,
                2,
                30,
                "llm-benchmark-runner",
            )
            .with_context(|| format!("failed to download instruction.md for {task_name}"))?;
            atomic_write(
                &task_dir.join("instruction.md"),
                String::from_utf8_lossy(&bytes).as_bytes(),
            )?;
        }

        if load_tasks_from_dir(&staging_dir)?.is_empty() {
            return Err(anyhow::anyhow!("no valid TerminalBench tasks downloaded"));
        }
        publish_task_cache(&staging_dir, &tasks_dir, dataset_revision)
    })();
    if download_result.is_err() {
        let _ = remove_path(&staging_dir);
    }
    download_result?;

    load_tasks_from_dir(&tasks_dir)
}

fn load_tasks_from_dir(tasks_dir: &Path) -> Result<Vec<TerminalBenchTask>> {
    let mut tasks = Vec::new();

    for entry in fs::read_dir(tasks_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let task_toml = entry.path().join("task.toml");
        if !task_toml.exists() {
            return Err(anyhow::anyhow!(
                "cached task {} is missing task.toml",
                entry.path().display()
            ));
        }
        let instruction_path = entry.path().join("instruction.md");
        let instruction = fs::read_to_string(&instruction_path).with_context(|| {
            format!(
                "cached task {} is missing instruction.md",
                entry.path().display()
            )
        })?;
        if instruction.trim().is_empty() {
            return Err(anyhow::anyhow!(
                "cached task {} has an empty instruction.md",
                entry.path().display()
            ));
        }
        let default_name = normalize_task_name(&entry.file_name().to_string_lossy())?;
        let content = fs::read_to_string(&task_toml)?;
        let task = parse_task_toml(&content, default_name.clone())
            .with_context(|| format!("invalid cached task.toml in {}", entry.path().display()))?;
        let local_name = task.local_name()?;
        if local_name != default_name {
            return Err(anyhow::anyhow!(
                "cached task name {local_name:?} does not match directory {default_name:?}"
            ));
        }
        tasks.push(task);
    }

    tasks.sort_by(|a, b| a.name().cmp(b.name()));
    Ok(tasks)
}

fn parse_task_toml(content: &str, default_name: String) -> Result<TerminalBenchTask> {
    let mut task: TerminalBenchTask = toml::from_str(content)?;
    let default_name = if default_name.is_empty() {
        None
    } else {
        Some(normalize_task_name(&default_name)?)
    };

    // task.toml in Terminal Bench 2.1 also uses namespaced names.  Validate
    // them here; local_name() normalizes them for cache paths while name()
    // retains the upstream name for remote downloads.
    if let Some(ref mut info) = task.metadata.task_info {
        if info.name.is_empty() {
            info.name = default_name.ok_or_else(|| {
                anyhow::anyhow!("task.toml has no task name or cache directory name")
            })?;
        } else {
            // Validate the upstream name but retain it for remote downloads.
            normalize_task_name(&info.name)?;
        }
    } else {
        task.metadata.task_info = Some(TaskInfo {
            name: default_name.ok_or_else(|| {
                anyhow::anyhow!("task.toml has no task name or cache directory name")
            })?,
        });
    }

    Ok(task)
}

fn filter_tasks(
    tasks: Vec<TerminalBenchTask>,
    categories: &Option<Vec<String>>,
    num_samples: Option<usize>,
) -> Vec<TerminalBenchTask> {
    let tasks = if let Some(cats) = categories {
        tasks
            .into_iter()
            .filter(|t| {
                let cat = t
                    .metadata
                    .metadata
                    .as_ref()
                    .map_or("other", |m| m.category.as_str());
                cats.iter().any(|c| c.as_str() == cat)
            })
            .collect()
    } else {
        tasks
    };

    match num_samples {
        Some(n) => tasks.into_iter().take(n).collect(),
        None => tasks,
    }
}

fn cache_dir() -> Result<PathBuf> {
    let dir = dirs::cache_dir()
        .ok_or_else(|| anyhow::anyhow!("No cache directory"))?
        .join("llm-benchmark-runner")
        .join("terminal_bench");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn revision_cache_key(dataset_revision: &str) -> String {
    crate::download::sha256_hex(dataset_revision.as_bytes())
}

/// Keep each selected dataset revision in a separate cache namespace. Hashing
/// the ref makes arbitrary branch names safe path components while the marker
/// retains the exact revision for auditing and validation.
fn cache_dir_for_revision(dataset_revision: &str) -> Result<PathBuf> {
    let dir = cache_dir()?.join(revision_cache_key(dataset_revision));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Build the container spec for a `TerminalBench` task — the container in
/// which LLM-generated shell commands are executed.
///
/// SECURITY (H2): this container runs LLM-generated commands, so:
///   * it must NEVER receive the host Docker socket mount (only the
///     SWE-bench evaluation harness may receive it),
///   * network access is disabled unless the task's (unpinned, external)
///     `allow_internet` field explicitly enables it — see the warning in
///     [`execute_single_task`],
///   * the `DockerRunner::exec` denylist is defense-in-depth only, not a
///     security boundary; the flags set here are the real protection.
fn build_agent_container_spec(task: &TerminalBenchTask, timeout_secs: u64) -> DockerRunConfig {
    let run_config = DockerRunConfig {
        image: task
            .environment
            .as_ref()
            .map_or_else(|| "ubuntu:22.04".to_string(), |e| e.docker_image.clone()),
        // Keep the agent container alive; `DockerRunner` removes it when the
        // configured lifetime expires or the container guard is dropped.
        command: vec!["sleep".to_string(), "infinity".to_string()],
        // SECURITY: intentionally empty — agent containers never mount the
        // host Docker socket or any host path.
        mounts: Vec::new(),
        workdir: None,
        env: Vec::new(),
        timeout_secs,
        host_repo_path: None,
        // Network is off by default and only enabled when the task (from an
        // unpinned external dataset) requests it.
        network_none: !task.environment.as_ref().is_some_and(|e| e.allow_internet),
        // Read-only root is kept; the agent gets writable /tmp, /workspace,
        // /tests and /logs via tmpfs because tasks need to write files, install
        // test dependencies, and emit agent/verifier logs.
        read_only_root: true,
        tmpfs: vec![
            "/tmp:rw,noexec,nosuid,size=64m".to_string(),
            "/workspace:rw,noexec,nosuid,size=256m".to_string(),
            "/tests:rw,nosuid,size=64m".to_string(),
            "/logs:rw,nosuid,size=64m".to_string(),
            "/logs/verifier:rw,nosuid,size=16m".to_string(),
        ],
        cap_drop_all: true,
        no_new_privileges: true,
        pids_limit: Some(128),
        memory: Some(format!(
            "{}m",
            task.environment
                .as_ref()
                .map_or_else(default_memory, |e| e.memory_mb)
        )),
        cpus: task.environment.as_ref().and_then(|e| {
            if e.cpus > 0 {
                Some(e.cpus as f64)
            } else {
                None
            }
        }),
        gpus: task.environment.as_ref().and_then(|e| {
            if e.gpus > 0 {
                Some(e.gpus.to_string())
            } else {
                None
            }
        }),
        storage_mb: task.environment.as_ref().and_then(|e| {
            if e.storage_mb > 0 {
                Some(e.storage_mb)
            } else {
                None
            }
        }),
        name_prefix: "terminal-bench".to_string(),
    };
    // Invariant: LLM-command-execution specs never mount the Docker socket.
    debug_assert!(!run_config.has_docker_socket_mount());
    run_config
}

/// Execute a single `TerminalBench` task
fn execute_single_task(
    task: &TerminalBenchTask,
    idx: usize,
    model: &Model,
    config: &TerminalBenchConfig,
    tracker: &mut TokenTracker,
) -> Result<TaskResult> {
    let task_name = task.local_name()?;
    let categories = vec![
        task.metadata
            .metadata
            .as_ref()
            .map(|m| m.category.clone())
            .unwrap_or_default(),
        task.metadata
            .metadata
            .as_ref()
            .map(|m| m.difficulty.clone())
            .unwrap_or_default(),
    ];

    // Get instruction from the same revision-specific cache used by
    // `pre_execute`, even if the process environment changes mid-run.
    let cache_dir = &config.cache_dir;
    let instruction_path = cache_dir
        .join("tasks")
        .join(&task_name)
        .join("instruction.md");
    let instruction = fs::read_to_string(&instruction_path).unwrap_or_default();

    if instruction.is_empty() {
        return Err(anyhow::anyhow!(
            "TerminalBench task '{task_name}' has no instruction.md; refusing to record an unevaluated result"
        ));
    }

    // Start detached container.
    // Security is intentionally relaxed on the filesystem (the agent needs to
    // write files and manage processes inside the container), but the
    // container never receives the host Docker socket and runs with
    // cap-drop=ALL / no-new-privileges. Network access is controlled
    // per-task via `allow_internet` from the (unpinned, external) dataset.
    //
    // SECURITY (H2) warning: `allow_internet` comes from external task data
    // and re-enables network egress for a container running LLM-generated
    // commands. We cannot enforce an egress proxy here, so this is logged
    // prominently instead. Verify the dataset commit (TERMINAL_BENCH_COMMIT)
    // before trusting per-task network grants.
    let allow_internet = task.environment.as_ref().is_some_and(|e| e.allow_internet);
    if allow_internet {
        eprintln!(
            "  WARNING: TerminalBench task '{task_name}' sets allow_internet=true - the agent container (running LLM-generated commands) WILL have network access. This grant comes from the external TerminalBench dataset (pin it via TERMINAL_BENCH_COMMIT and verify the source)."
        );
    }
    let run_config = build_agent_container_spec(task, config.timeout_secs);
    let docker_image = run_config.image.clone();
    println!("  TerminalBench: {task_name} (image: {docker_image})");

    let container = match DockerRunner::run_detached(&run_config) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("  Failed to start container for {task_name}: {e}");
            return Err(e).with_context(|| {
                format!("failed to start TerminalBench container for {task_name}")
            });
        }
    };

    // Ensure container is always stopped, even on errors
    struct ContainerGuard(String);
    impl Drop for ContainerGuard {
        fn drop(&mut self) {
            let _ = DockerRunner::stop(&self.0);
        }
    }
    let _guard = ContainerGuard(container.clone());

    // System prompt for shell agent
    let system_prompt = r#"You are an expert terminal agent. You have access to a Linux shell.
Execute commands one at a time. Each command you provide will be executed in the container.
You will see the output of each command and can decide what to do next.
When you complete the task, output a line containing only "DONE" to signal completion.
Always provide exactly one shell command per response, wrapped in a tool call to "shell_exec"."#;

    let user_prompt = format!(
        "## Task\n{instruction}\n\n## Instructions\nExecute shell commands to complete the task. Send one command at a time using the shell_exec tool."
    );

    // Define shell_exec tool
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "shell_exec",
            "description": "Execute a shell command in the terminal",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute"
                    }
                },
                "required": ["command"]
            }
        }
    })];

    // Agentic loop — client manages conversation history internally
    for iteration in 0..config.max_iterations {
        // use_history=true on first call (sends system+user), and on subsequent calls
        // (sends accumulated history + system + a continuation prompt)
        let (text, tool_calls) = if iteration == 0 {
            tracker.chat_completion_with_tools(
                &model.model_name,
                system_prompt,
                &user_prompt,
                tools.clone(),
                None,
                true, // use_history
            )?
        } else {
            // Subsequent turns: send a continuation prompt; history carries prior context
            tracker.chat_completion_with_tools(
                &model.model_name,
                system_prompt,
                "Continue executing commands to complete the task. What is your next command?",
                tools.clone(),
                None,
                true, // use_history
            )?
        };

        // Check for DONE signal
        if text.trim().to_uppercase() == "DONE"
            || (text.lines().any(|l| l.trim().to_uppercase() == "DONE"))
        {
            println!("  TerminalBench: {task_name} completed (DONE signal)");
            break;
        }

        // Execute tool calls and feed results back into history
        let mut executed_any = false;
        for tool_call in &tool_calls {
            if tool_call.name == "shell_exec"
                && let Some(cmd) = tool_call.arguments.get("command").and_then(|v| v.as_str())
            {
                if cmd.is_empty() {
                    continue;
                }
                executed_any = true;

                // Execute command in container
                let output =
                    match DockerRunner::exec_with_timeout(&container, cmd, config.timeout_secs) {
                        Ok(result) => {
                            let succeeded = result.success();
                            let status = result.status_text();
                            let stdout = result.stdout.chars().take(3000).collect::<String>();
                            let stderr = result.stderr.chars().take(1000).collect::<String>();
                            let mut rendered = if succeeded {
                                stdout
                            } else {
                                format!("[Command failed: {status}]\nstdout:\n{stdout}")
                            };
                            if !stderr.is_empty() {
                                rendered.push_str(&format!("\nstderr:\n{stderr}"));
                            }
                            rendered
                        }
                        Err(e) => format!("Error: {e}"),
                    };

                // Truncate long outputs and append to client history
                let truncated = output.chars().take(4000).collect::<String>();
                tracker.append_tool_result(&tool_call.id, &truncated);
            }
        }

        // If no tool calls were executed, the model may be stuck; break to avoid infinite loop
        if !executed_any && tool_calls.is_empty() {
            println!("  TerminalBench: {task_name} no tool calls, stopping iteration");
            break;
        }
    }

    // Run validation (guard ensures container cleanup)
    // Keep the upstream name for remote test downloads; validate_task
    // normalizes it separately for the local cache path.
    let passed = validate_task(
        &container,
        task.name(),
        cache_dir,
        &config.dataset_revision,
        config.timeout_secs,
    )?;

    Ok(TaskResult::new(
        format!("task-{idx}"),
        passed,
        if passed { 1.0 } else { 0.0 },
        categories.clone(),
    )
    .with_metadata(Some(serde_json::json!({
        "task_name": task_name,
        "categories": categories,
        "docker_image": docker_image,
    }))))
}

const REWARD_MISSING_SENTINEL: &str = "__TERMINAL_BENCH_REWARD_MISSING__";
const REWARD_FILE_COMMAND: &str = "if [ -f /logs/verifier/reward.txt ]; then cat /logs/verifier/reward.txt 2>/dev/null; else echo '__TERMINAL_BENCH_REWARD_MISSING__'; fi";

/// Decide whether a task passed using its test status, reward, and output.
///
/// A written reward is authoritative: only reward `1` can pass, and only when
/// the test command succeeded. The pytest-output fallback is available solely
/// when the reward file was missing.
fn should_pass(test_succeeded: bool, reward: &str, test_output: &str) -> bool {
    let reward = reward.trim();
    if reward == "1" {
        return test_succeeded;
    }
    if reward != REWARD_MISSING_SENTINEL || !test_succeeded {
        return false;
    }
    test_output.contains("passed")
        && !test_output.contains("failed")
        && !test_output.contains("ERROR")
}

/// Validate task by running the official test suite.
///
/// Terminal-Bench 2.1 tasks have a `tests/` directory containing `test.sh` and
/// `test_outputs.py`. The `test.sh` script installs dependencies (apt-get, pip, etc.)
/// and runs pytest, then writes `1` (pass) or `0` (fail) to `/logs/verifier/reward.txt`.
fn validate_task(
    container: &str,
    task_name: &str,
    cache_dir: &Path,
    dataset_revision: &str,
    timeout_secs: u64,
) -> Result<bool> {
    // Defense in depth: validate task_name before using it in a path.  Remote
    // URLs retain the namespaced name, while local cache paths use only the
    // normalized directory component.
    let local_name = normalize_task_name(task_name)?;
    validate_task_name(&local_name, &cache_dir.join("tasks"))?;
    let tests_dir = cache_dir.join("tasks").join(&local_name).join("tests");

    // If no test directory in cache, try to download it from the same dataset
    // revision as the instruction and task definition.
    if !tests_dir.exists() {
        // Download test.sh
        let test_sh_url = terminal_task_file_url(dataset_revision, &local_name, "tests/test.sh")?;
        if let Ok(bytes) =
            crate::download::download_with_retry_bytes(&test_sh_url, 2, 30, "llm-benchmark-runner")
        {
            std::fs::create_dir_all(&tests_dir)?;
            atomic_write(&tests_dir.join("test.sh"), &bytes)?;
        }

        // Download test_outputs.py (common Python test file)
        let test_py_url =
            terminal_task_file_url(dataset_revision, &local_name, "tests/test_outputs.py")?;
        if let Ok(bytes) =
            crate::download::download_with_retry_bytes(&test_py_url, 2, 30, "llm-benchmark-runner")
        {
            atomic_write(&tests_dir.join("test_outputs.py"), &bytes)?;
        }
    }

    // Check for test.sh first — this is the standard entrypoint
    if tests_dir.join("test.sh").exists() {
        // Copy test files into container
        for entry in fs::read_dir(&tests_dir)? {
            let entry = entry?;
            let src = entry.path();
            DockerRunner::cp_to(container, &src, "/tests/")?;
        }

        // Ensure /logs/verifier directory exists in container
        let mkdir =
            DockerRunner::exec_with_timeout(container, "mkdir -p /logs/verifier", timeout_secs)?;
        if !mkdir.success() {
            return Err(anyhow::anyhow!(
                "TerminalBench could not create verifier directory: {}",
                mkdir.error_message()
            ));
        }

        // Do not pipe through `tail`: that would hide test.sh's exit status.
        // The result object retains both streams for diagnostics.
        let test_output = DockerRunner::exec_with_timeout(
            container,
            "cd /tests && chmod +x test.sh && bash test.sh",
            timeout_secs,
        )?;
        if !test_output.success() {
            eprintln!(
                "  TerminalBench: test command failed: {}",
                test_output.error_message()
            );
        }

        // Check reward.txt for pass/fail
        let reward = DockerRunner::exec_with_timeout(container, REWARD_FILE_COMMAND, timeout_secs)?;
        if !reward.success() {
            return Err(anyhow::anyhow!(
                "TerminalBench could not read reward.txt: {}",
                reward.error_message()
            ));
        }

        let output = format!("{}\n{}", test_output.stdout, test_output.stderr);
        return Ok(should_pass(test_output.success(), &reward.stdout, &output));
    }

    // Fallback: check reward.txt directly (some tasks may have pre-existing verifier)
    let reward = DockerRunner::exec_with_timeout(container, REWARD_FILE_COMMAND, timeout_secs)?;
    if !reward.success() {
        return Err(anyhow::anyhow!(
            "TerminalBench could not read reward.txt: {}",
            reward.error_message()
        ));
    }
    // Without test.sh there is no pytest output to fall back to. Only an
    // explicit reward of 1 can pass; a missing reward remains a failure.
    Ok(should_pass(true, &reward.stdout, ""))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_zero_reward_is_authoritative_failure() {
        let output = "1 passed in 0.01s";
        assert!(!should_pass(true, "0", output));
    }

    #[test]
    fn missing_reward_uses_legacy_pytest_fallback() {
        let output = "1 passed in 0.01s";
        assert!(should_pass(true, REWARD_MISSING_SENTINEL, output));
        assert!(!should_pass(false, REWARD_MISSING_SENTINEL, output));
        assert!(!should_pass(true, REWARD_MISSING_SENTINEL, ""));
    }

    #[test]
    fn reward_one_requires_successful_test_command() {
        assert!(should_pass(true, "1", ""));
        assert!(!should_pass(false, "1", "1 passed in 0.01s"));
    }

    fn make_task(name: &str, category: &str) -> TerminalBenchTask {
        TerminalBenchTask {
            metadata: TaskMetadata {
                task_info: Some(TaskInfo {
                    name: name.to_string(),
                }),
                metadata: Some(TaskDetails {
                    difficulty: "medium".to_string(),
                    category: category.to_string(),
                }),
            },
            environment: None,
        }
    }

    #[test]
    fn filter_tasks_by_category() {
        let tasks = vec![
            make_task("task1", "file_management"),
            make_task("task2", "shell_commands"),
            make_task("task3", "file_management"),
        ];
        let filtered = filter_tasks(tasks, &Some(vec!["file_management".to_string()]), None);
        assert_eq!(filtered.len(), 2);
        assert_eq!(
            filtered[0]
                .metadata
                .task_info
                .as_ref()
                .map(|t| t.name.as_str()),
            Some("task1")
        );
    }

    #[test]
    fn filter_tasks_num_samples() {
        let tasks = vec![
            make_task("task1", "other"),
            make_task("task2", "other"),
            make_task("task3", "other"),
        ];
        let filtered = filter_tasks(tasks, &None, Some(2));
        assert_eq!(filtered.len(), 2);
    }

    #[test]
    fn filter_tasks_none_categories_returns_all() {
        let tasks = vec![make_task("task1", "debugging"), make_task("task2", "linux")];
        let filtered = filter_tasks(tasks, &None, None);
        assert_eq!(filtered.len(), 2);
    }

    #[test]
    fn filter_tasks_empty_categories_returns_none() {
        let tasks = vec![make_task("task1", "linux")];
        let filtered = filter_tasks(tasks, &Some(vec![]), None);
        assert_eq!(filtered.len(), 0);
    }

    #[test]
    fn default_difficulty_is_medium() {
        assert_eq!(default_difficulty(), "medium");
    }

    #[test]
    fn default_category_is_other() {
        assert_eq!(default_category(), "other");
    }

    #[test]
    fn default_memory_is_4096() {
        assert_eq!(default_memory(), 4096);
    }

    #[test]
    fn default_storage_is_10240() {
        assert_eq!(default_storage(), 10240);
    }

    fn make_task_with_env(name: &str, category: &str, env: EnvConfig) -> TerminalBenchTask {
        TerminalBenchTask {
            metadata: TaskMetadata {
                task_info: Some(TaskInfo {
                    name: name.to_string(),
                }),
                metadata: Some(TaskDetails {
                    difficulty: "medium".to_string(),
                    category: category.to_string(),
                }),
            },
            environment: Some(env),
        }
    }

    // ---- H2: agent container spec security (pure spec-building, no Docker daemon) ----

    #[test]
    fn terminal_bench_agent_spec_never_mounts_docker_socket() {
        let no_env = make_task("plain-task", "other");
        let no_net = make_task_with_env(
            "offline-task",
            "other",
            EnvConfig {
                docker_image: "ubuntu:24.04".to_string(),
                cpus: 1,
                memory_mb: 1024,
                storage_mb: 1024,
                gpus: 0,
                allow_internet: false,
            },
        );
        let with_net = make_task_with_env(
            "online-task",
            "other",
            EnvConfig {
                docker_image: "ubuntu:24.04".to_string(),
                cpus: 1,
                memory_mb: 1024,
                storage_mb: 1024,
                gpus: 0,
                allow_internet: true,
            },
        );
        // LLM-command-execution specs must never carry the host socket mount,
        // regardless of task environment or network settings.
        for spec in [
            build_agent_container_spec(&no_env, 60),
            build_agent_container_spec(&no_net, 60),
            build_agent_container_spec(&with_net, 60),
        ] {
            assert!(
                !spec.has_docker_socket_mount(),
                "agent container must never mount the host Docker socket: {:?}",
                spec.mounts
            );
            assert!(spec.mounts.is_empty());
            assert!(spec.cap_drop_all);
            assert!(spec.no_new_privileges);
        }
    }

    #[test]
    fn terminal_bench_agent_spec_has_writable_logs_tmpfs() {
        let spec = build_agent_container_spec(&make_task("plain-task", "other"), 60);
        assert!(spec.read_only_root);
        for path in ["/logs", "/logs/verifier"] {
            let mount = spec
                .tmpfs
                .iter()
                .find(|entry| entry.split(':').next() == Some(path))
                .unwrap_or_else(|| panic!("missing writable tmpfs for {path}"));
            let options = mount.split_once(':').unwrap().1;
            assert!(
                options.split(',').any(|option| option == "rw"),
                "{path} tmpfs must be writable: {mount}"
            );
        }
    }

    #[test]
    fn terminal_bench_agent_spec_network_disabled_by_default() {
        let no_env = make_task("plain-task", "other");
        let spec = build_agent_container_spec(&no_env, 60);
        assert!(
            spec.network_none,
            "network must be disabled when the task does not set allow_internet"
        );

        let no_net = make_task_with_env(
            "offline-task",
            "other",
            EnvConfig {
                docker_image: "ubuntu:24.04".to_string(),
                cpus: 0,
                memory_mb: 0,
                storage_mb: 0,
                gpus: 0,
                allow_internet: false,
            },
        );
        let spec = build_agent_container_spec(&no_net, 60);
        assert!(
            spec.network_none,
            "explicit allow_internet=false keeps network off"
        );
    }

    #[test]
    fn terminal_bench_agent_spec_network_enabled_only_when_requested() {
        let with_net = make_task_with_env(
            "online-task",
            "other",
            EnvConfig {
                docker_image: "ubuntu:24.04".to_string(),
                cpus: 2,
                memory_mb: 2048,
                storage_mb: 2048,
                gpus: 0,
                allow_internet: true,
            },
        );
        let spec = build_agent_container_spec(&with_net, 60);
        assert!(
            !spec.network_none,
            "allow_internet=true must enable network"
        );
        assert_eq!(spec.image, "ubuntu:24.04");
    }

    // ---- validate_task_name (path-traversal guard) ----

    #[test]
    fn validate_task_name_accepts_safe_names() {
        let base = PathBuf::from("/nonexistent/tasks");
        for name in ["hello", "abc123", "a.b-c_d", "solve-git"] {
            let dir = validate_task_name(name, &base).expect("should accept safe name");
            assert_eq!(dir, base.join(name));
        }
    }

    #[test]
    fn validate_task_name_accepts_terminal_bench_namespace() {
        let base = PathBuf::from("/nonexistent/tasks");
        assert_eq!(
            validate_task_name("terminal-bench/hello", &base).unwrap(),
            base.join("hello")
        );
    }

    #[test]
    fn validate_task_name_rejects_traversal_and_separators() {
        let base = PathBuf::from("/nonexistent/tasks");
        for name in [
            "../../evil",
            "a/b",
            "a\\b",
            "..",
            ".",
            "",
            "UPPER",
            "with space",
            "semi;colon",
        ] {
            assert!(
                validate_task_name(name, &base).is_err(),
                "should reject {name:?}"
            );
        }
    }

    #[test]
    fn manifest_accepts_strings_and_namespaced_object_entries() {
        let dataset: toml::Value = toml::from_str(
            r#"
            tasks = [
              "plain-task",
              { name = "terminal-bench/namespaced-task", digest = "sha256:abc" },
            ]
            "#,
        )
        .unwrap();
        assert_eq!(
            manifest_task_names(&dataset).unwrap(),
            vec!["plain-task".to_string(), "namespaced-task".to_string()]
        );
        let entries = manifest_task_entries(&dataset).unwrap();
        assert_eq!(entries[0].1, "plain-task");
        assert_eq!(entries[1].1, "terminal-bench/namespaced-task");
    }

    #[test]
    fn namespaced_task_toml_uses_local_cache_name() {
        let task = parse_task_toml(
            r#"
            [task]
            name = "terminal-bench/demo-task"
            [metadata]
            category = "other"
            "#,
            "demo-task".to_string(),
        )
        .unwrap();
        assert_eq!(task.name(), "terminal-bench/demo-task");
        assert_eq!(task.local_name().unwrap(), "demo-task");
        assert_eq!(
            normalize_task_name("terminal-bench/demo-task").unwrap(),
            "demo-task"
        );
        assert!(normalize_task_name("terminal-bench/nested/name").is_err());
    }

    #[test]
    fn local_cache_loads_namespaced_task_toml() {
        let root = tempfile::tempdir().unwrap();
        let tasks_dir = root.path().join("tasks");
        let task_dir = tasks_dir.join("demo-task");
        fs::create_dir_all(&task_dir).unwrap();
        fs::write(
            task_dir.join("task.toml"),
            "[task]\nname = \"terminal-bench/demo-task\"\n[metadata]\ncategory = \"other\"\n",
        )
        .unwrap();
        fs::write(task_dir.join("instruction.md"), "do the task").unwrap();
        let tasks = load_tasks_from_dir(&tasks_dir).unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].local_name().unwrap(), "demo-task");
    }

    #[test]
    fn namespaced_remote_urls_use_local_task_directory() {
        let url = terminal_task_file_url("main", "terminal-bench/demo-task", "task.toml").unwrap();
        assert!(url.ends_with("/tasks/demo-task/task.toml"));
        assert!(!url.contains("/tasks/terminal-bench/demo-task/"));
    }

    #[test]
    fn incomplete_cached_tasks_are_rejected() {
        let root = tempfile::tempdir().unwrap();
        let tasks_dir = root.path().join("tasks");
        let task_dir = tasks_dir.join("demo-task");
        fs::create_dir_all(&task_dir).unwrap();
        fs::write(task_dir.join("instruction.md"), "do the task").unwrap();
        assert!(load_tasks_from_dir(&tasks_dir).is_err());

        fs::write(
            task_dir.join("task.toml"),
            "[task]\nname = \"terminal-bench/demo-task\"\n",
        )
        .unwrap();
        fs::write(task_dir.join("instruction.md"), "  \n").unwrap();
        assert!(load_tasks_from_dir(&tasks_dir).is_err());
    }

    #[test]
    fn cache_revision_controls_cache_key_and_completion_marker() {
        assert_ne!(
            revision_cache_key("dataset-commit-a"),
            revision_cache_key("dataset-commit-b")
        );
        assert_eq!(
            revision_cache_key("dataset-commit-a"),
            revision_cache_key("dataset-commit-a")
        );

        let root = tempfile::tempdir().unwrap();
        let tasks_dir = root.path().join("tasks");
        fs::create_dir(&tasks_dir).unwrap();
        fs::write(
            tasks_dir.join(".complete"),
            cache_completion_marker("dataset-commit-a"),
        )
        .unwrap();
        assert!(task_cache_matches_revision(&tasks_dir, "dataset-commit-a"));
        assert!(!task_cache_matches_revision(&tasks_dir, "dataset-commit-b"));

        fs::write(tasks_dir.join(".complete"), b"terminal-bench cache v1\n").unwrap();
        assert!(!task_cache_matches_revision(&tasks_dir, "dataset-commit-a"));
    }

    #[test]
    fn cache_publication_replaces_incomplete_directory() {
        let root = tempfile::tempdir().unwrap();
        let staging = root.path().join("tasks.tmp");
        let published = root.path().join("tasks");
        fs::create_dir(&staging).unwrap();
        fs::create_dir(&published).unwrap();
        fs::write(staging.join("new-task"), b"new").unwrap();
        fs::write(published.join("old-task"), b"old").unwrap();

        publish_task_cache(&staging, &published, "dataset-commit-a").unwrap();
        assert_eq!(fs::read(published.join("new-task")).unwrap(), b"new");
        assert!(!published.join("old-task").exists());
        assert!(task_cache_matches_revision(&published, "dataset-commit-a"));
        assert!(!task_cache_matches_revision(&published, "dataset-commit-b"));
        assert!(!staging.exists());
    }
}
