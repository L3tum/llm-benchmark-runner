//! APPS Benchmark — Coding problems with automated test evaluation.
//!
//! Based on the APPS dataset (codeparrot/apps on `HuggingFace`).
//! Two problem types:
//! - Call-based: Write a function called `solve()`
//! - Standard Input: Read from stdin, write to stdout
//!
//! Evaluation runs Python tests in a Docker container.

use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::docker_runner::{DockerRunConfig, DockerRunner};
use crate::shared::{
    BenchmarkCategory, BenchmarkResult, BreakdownTable, Score, ScoreUnit, TaskResult,
};
use crate::token_tracker::TokenTracker;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

pub struct AppsBenchmark {
    state: Mutex<AppsState>,
}

struct AppsState {
    items: Vec<AppsInstance>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
    config: AppsConfig,
    /// Generated solutions per instance
    generated_solutions: HashMap<String, AppsSolution>,
}

impl Default for AppsBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(AppsState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
                config: AppsConfig::default(),
                generated_solutions: HashMap::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct AppsConfig {
    #[serde(default)]
    num_samples: Option<usize>,
    #[serde(default)]
    difficulty_filter: Option<Vec<String>>,
    #[serde(default = "default_timeout")]
    timeout_secs: u64,
    #[serde(default = "default_docker_image")]
    docker_image: String,
}

fn default_timeout() -> u64 {
    120
}

fn default_docker_image() -> String {
    "llm-benchmark-runner-apps-eval:latest".to_string()
}

impl Default for AppsConfig {
    fn default() -> Self {
        Self {
            num_samples: None,
            difficulty_filter: None,
            timeout_secs: default_timeout(),
            docker_image: default_docker_image(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AppsInstance {
    #[serde(rename = "problem_id")]
    problem_id: String,
    problem: String,
    #[serde(default)]
    input_output: JsonValue,
    #[serde(default)]
    starter_code: String,
    #[serde(default, rename = "is_unit_test")]
    is_unit_test: String, // "yes" or "no"
    #[serde(default)]
    difficulty: String,
    #[serde(default)]
    test: String,
    #[serde(default, rename = "output")]
    expected_output: String,
    #[serde(default, rename = "input")]
    input_text: String,
    #[serde(default)]
    test_type: String,
    #[serde(default)]
    start_code: String,
}

impl AppsInstance {
    fn is_call_based(&self) -> bool {
        self.is_unit_test == "yes" || !self.test.is_empty()
    }
}

#[derive(Debug, Clone)]
struct AppsSolution {
    code: String,
    is_call_based: bool,
    task_idx: usize,
}

const APPS_HF_DATASET: &str = "codeparrot/apps";

const SYSTEM_PROMPT: &str = "You are a coding assistant. Write Python code to solve the problem. Output your code in a ```python code block.";

fn load_apps_dataset(config: &AppsConfig) -> Result<Vec<AppsInstance>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("apps");
    let path = cache_dir.join("apps_train.jsonl");

    if path.exists() {
        match read_apps_cache(&path) {
            Ok(items) => return apply_filters(items, config),
            Err(error) => {
                eprintln!("  Warning: APPS cache is invalid, downloading it again ({error:#})");
            }
        }
    }

    // Download from HuggingFace rows API
    fs::create_dir_all(&cache_dir)?;
    println!("  Downloading APPS dataset from HuggingFace...");

    let client = reqwest::blocking::Client::builder().build()?;
    let all_rows = download_apps_rows_from(&client, crate::datasets::HF_DATASETS_API)?;

    // Cache to JSONL only after every page has been parsed successfully.
    let tmp_path = path.with_extension(format!("jsonl.tmp.{}", std::process::id()));
    let write_result = (|| -> Result<()> {
        let mut file = fs::File::create(&tmp_path)?;
        for item in &all_rows {
            writeln!(file, "{}", serde_json::to_string(item)?)?;
        }
        file.sync_all()?;
        fs::rename(&tmp_path, &path)?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result?;

    apply_filters(all_rows, config)
}

fn download_apps_rows_from(
    client: &reqwest::blocking::Client,
    api_url: &str,
) -> Result<Vec<AppsInstance>> {
    const PAGE_SIZE: usize = 100;
    let mut all_rows = Vec::new();
    let mut offset = 0usize;
    let mut expected_total: Option<usize> = None;

    loop {
        let url = reqwest::Url::parse_with_params(
            api_url,
            &[
                ("dataset", APPS_HF_DATASET),
                ("config", "default"),
                ("split", "train"),
                ("offset", &offset.to_string()),
                ("length", &PAGE_SIZE.to_string()),
            ],
        )?;
        let response: JsonValue = client.get(url).send()?.error_for_status()?.json()?;
        let page = response
            .get("rows")
            .and_then(|value| value.as_array())
            .ok_or_else(|| {
                anyhow::anyhow!("APPS HuggingFace response has no rows array at offset {offset}")
            })?;
        if let Some(total) = response
            .get("num_rows_total")
            .and_then(serde_json::Value::as_u64)
            .map(usize::try_from)
            .transpose()
            .map_err(|_| anyhow::anyhow!("APPS row total is too large"))?
        {
            if expected_total.is_some_and(|expected| expected != total) {
                anyhow::bail!("APPS row total changed during pagination");
            }
            expected_total = Some(total);
        }

        let page_len = page.len();
        if page_len == 0 {
            if all_rows.is_empty() {
                anyhow::bail!("APPS dataset download returned no instances");
            }
            break;
        }
        for item in page {
            let row = item
                .get("row")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing row in HuggingFace response"))?;
            all_rows.push(serde_json::from_value(row)?);
        }

        if let Some(total) = expected_total {
            if all_rows.len() > total {
                anyhow::bail!("APPS download exceeded its declared row count");
            }
            if all_rows.len() == total {
                break;
            }
            if page_len < PAGE_SIZE {
                anyhow::bail!(
                    "APPS download ended at {} of {} rows",
                    all_rows.len(),
                    total
                );
            }
        } else if page_len < PAGE_SIZE {
            break;
        }
        offset += page_len;
    }

    if expected_total.is_some_and(|total| all_rows.len() != total) {
        anyhow::bail!("APPS download is incomplete");
    }
    if all_rows.is_empty() {
        anyhow::bail!("APPS dataset download returned no instances");
    }
    Ok(all_rows)
}

fn read_apps_cache(path: &PathBuf) -> Result<Vec<AppsInstance>> {
    let content = fs::read_to_string(path)?;
    let items: Vec<AppsInstance> = content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let preview_end = line.floor_char_boundary(line.len().min(50));
            serde_json::from_str(line).context(format!(
                "failed to parse APPS instance: {}",
                &line[..preview_end]
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    if items.is_empty() {
        anyhow::bail!("APPS cache contains no instances");
    }
    Ok(items)
}

fn apply_filters(items: Vec<AppsInstance>, config: &AppsConfig) -> Result<Vec<AppsInstance>> {
    let mut filtered = items;

    if let Some(ref difficulties) = config.difficulty_filter {
        filtered.retain(|i| difficulties.contains(&i.difficulty));
    }

    if let Some(limit) = config.num_samples {
        filtered.truncate(limit);
    }

    Ok(filtered)
}

fn extract_code(response: &str) -> String {
    // Try to extract code from ```python...``` blocks
    if let Some(start) = response.find("```python") {
        let after = &response[start + 9..];
        if let Some(end) = after.find("```") {
            return after[..end].trim().to_string();
        }
    }
    // Try ```code...``` (language unspecified)
    if let Some(start) = response.find("```") {
        let after = &response[start + 3..];
        if let Some(end) = after.find("```") {
            let code = after[..end].trim();
            // Check if it looks like Python
            if code.contains("def ") || code.contains("import ") || code.contains("print(") {
                return code.to_string();
            }
        }
    }
    // Fallback: return entire response
    response.trim().to_string()
}

fn build_prompt(instance: &AppsInstance) -> String {
    let intro = if instance.is_call_based() {
        "Write a Python function called `solve()` that solves the following problem.\n"
    } else {
        "Write a Python program that reads from stdin and writes to stdout to solve the following problem.\n"
    };

    let starter = if !instance.starter_code.is_empty() {
        format!("\n\nStarter code:\n```\n{}\n```\n\n", instance.starter_code)
    } else if !instance.start_code.is_empty() {
        format!("\n\nStarter code:\n```\n{}\n```\n\n", instance.start_code)
    } else {
        String::new()
    };

    format!("{}Problem:\n{}\n{}", intro, instance.problem, starter)
}

fn ensure_apps_docker_image(cfg: &AppsConfig) -> Result<()> {
    // Check if image exists
    if let Ok(true) = DockerRunner::image_exists(&cfg.docker_image) {
        return Ok(());
    }

    // Build from Dockerfile
    let dockerfile_path = PathBuf::from("docker/apps-eval/Dockerfile");
    if dockerfile_path.exists() {
        println!("  Building APPS evaluation Docker image...");
        let build_cfg = crate::docker_runner::DockerBuildConfig {
            image: cfg.docker_image.clone(),
            dockerfile: dockerfile_path.clone(),
            context: dockerfile_path.parent().unwrap().to_path_buf(),
            timeout_secs: 300,
            host_repo_path: None,
        };
        let build = DockerRunner::build_image(&build_cfg)?;
        if !build.success() {
            return Err(anyhow::anyhow!(
                "failed to build APPS evaluation Docker image: {}",
                build.error_message()
            ));
        }
    } else {
        // Fall back to python:3.12-slim
        eprintln!("  WARNING: docker/apps-eval/Dockerfile not found, using python:3.12-slim");
    }

    Ok(())
}

fn build_evaluation_script() -> Result<String> {
    let mut script = String::new();
    script.push_str(
        r#"import json, sys, subprocess, traceback

def evaluate_call_based(solution_code: str, test_code: str) -> bool:
    try:
        namespace = {}
        exec(solution_code, namespace)
        exec(test_code, namespace)
        return True
    except Exception:
        return False

def evaluate_stdin(solution_code: str, input_text: str, expected_output: str) -> bool:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", solution_code],
            input=input_text, capture_output=True, text=True, timeout=10
        )
        if proc.returncode != 0:
            return False
        return proc.stdout.strip() == expected_output.strip()
    except Exception:
        return False

def main():
    with open("/work/problems.json") as f:
        problems = json.load(f)
    results = {}
    for p in problems:
        task_id = p["task_id"]
        try:
            if p["is_call_based"] and p.get("test"):
                results[task_id] = evaluate_call_based(p["solution_code"], p["test"])
            elif not p["is_call_based"] and p.get("input"):
                results[task_id] = evaluate_stdin(p["solution_code"], p["input"], p["expected_output"])
            else:
                results[task_id] = False
        except Exception as e:
            results[task_id] = False
    with open("/work/results.json", "w") as f:
        json.dump(results, f)

if __name__ == "__main__":
    main()
"#,
    );

    Ok(script)
}

fn merge_apps_results(
    task_results: &[TaskResult],
    problems: &[serde_json::Map<String, JsonValue>],
    passed_map: &HashMap<String, bool>,
) -> Result<Vec<TaskResult>> {
    let evaluated_ids: std::collections::HashSet<String> = problems
        .iter()
        .filter_map(|problem| {
            problem
                .get("task_id")
                .and_then(|value| value.as_str())
                .map(ToOwned::to_owned)
        })
        .collect();
    if evaluated_ids.len() != problems.len() {
        return Err(anyhow::anyhow!(
            "APPS evaluation problems have missing or duplicate task IDs"
        ));
    }
    for task_id in &evaluated_ids {
        if !passed_map.contains_key(task_id) {
            return Err(anyhow::anyhow!(
                "APPS Docker evaluation omitted task {task_id}"
            ));
        }
    }

    // Only merge tasks that were present in the Docker batch.  Resumed or
    // otherwise unrelated placeholder rows must remain untouched.
    Ok(task_results
        .iter()
        .map(|tr| {
            let mut new_tr = tr.clone();
            if evaluated_ids.contains(&tr.task_id)
                && let Some(&passed) = passed_map.get(&tr.task_id)
            {
                new_tr.passed = passed;
                new_tr.score = if passed { 1.0 } else { 0.0 };
            }
            new_tr
        })
        .collect())
}

impl Benchmark for AppsBenchmark {
    fn name(&self) -> &'static str {
        "apps"
    }

    fn display_name(&self) -> &'static str {
        "APPS"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::ShortContextCoding
    }

    fn supports_task_resume(&self) -> bool {
        // execute_one returns provisional zero-score results.  The runner
        // appends those placeholders before batch_evaluate performs Docker
        // evaluation, and the generated solutions are not persisted.  Resume
        // is therefore disabled rather than crediting unevaluated work.
        false
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let raw = config.get("apps").unwrap_or(config);
        let raw = serde_json::to_value(raw)?;
        let cfg = if raw.is_null() {
            AppsConfig::default()
        } else {
            serde_json::from_value(raw).context("invalid APPS configuration")?
        };

        ensure_apps_docker_image(&cfg)?;
        let items = load_apps_dataset(&cfg)?;
        println!(
            "  APPS: {} problems loaded ({} call-based, {} stdin)",
            items.len(),
            items.iter().filter(|i| i.is_call_based()).count(),
            items.iter().filter(|i| !i.is_call_based()).count()
        );

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.items = items;
        state.current_idx = 0;
        state.completed_ids.clear();
        // Re-arm generated artifacts for every model; otherwise a later
        // model can evaluate stale solutions left by the previous model.
        state.generated_solutions.clear();
        state.config = cfg;
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (instance, idx) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if state.current_idx >= state.items.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{idx}")) {
                    state.current_idx += 1;
                    continue;
                }
                let instance = state.items[idx].clone();
                state.current_idx += 1;
                break (instance, idx);
            }
        };

        let prompt = build_prompt(&instance);
        let response = tracker.chat_completion(&model.model_name, SYSTEM_PROMPT, &prompt)?;

        let code = extract_code(&response);
        let is_call_based = instance.is_call_based();

        // Store solution for batch evaluation
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.generated_solutions.insert(
                format!("task-{idx}"),
                AppsSolution {
                    code,
                    is_call_based,
                    task_idx: idx,
                },
            );
        }

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                false, // Will be updated in batch_evaluate
                0.0,
                vec![instance.difficulty.clone()],
            )
            .with_metadata(Some(serde_json::json!({
                "problem_id": instance.problem_id,
                "difficulty": instance.difficulty,
                "is_call_based": is_call_based,
            }))),
        ))
    }

    fn batch_evaluate(
        &self,
        task_results: &[TaskResult],
        _config: &yaml_serde::Value,
    ) -> Result<Option<Vec<TaskResult>>> {
        let (solutions, instances, cfg) = {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.generated_solutions.is_empty() {
                return Ok(None);
            }
            (
                state.generated_solutions.clone(),
                state.items.clone(),
                state.config.clone(),
            )
        };

        // Build problems list for evaluation
        let mut problems: Vec<serde_json::Map<String, JsonValue>> = Vec::new();

        for tr in task_results {
            let task_id = &tr.task_id;
            if let Some(solution) = solutions.get(task_id)
                && let Some(instance) = instances.get(solution.task_idx)
            {
                let mut problem = serde_json::Map::new();
                problem.insert("task_id".to_string(), JsonValue::String(task_id.clone()));
                problem.insert(
                    "solution_code".to_string(),
                    JsonValue::String(solution.code.clone()),
                );
                problem.insert(
                    "is_call_based".to_string(),
                    JsonValue::Bool(solution.is_call_based),
                );
                if solution.is_call_based && !instance.test.is_empty() {
                    problem.insert("test".to_string(), JsonValue::String(instance.test.clone()));
                }
                if !solution.is_call_based && !instance.input_text.is_empty() {
                    problem.insert(
                        "input".to_string(),
                        JsonValue::String(instance.input_text.clone()),
                    );
                    problem.insert(
                        "expected_output".to_string(),
                        JsonValue::String(instance.expected_output.clone()),
                    );
                }
                problems.push(problem);
            }
        }

        if problems.is_empty() {
            return Ok(None);
        }

        // Create temp directory
        let run_tempdir = tempfile::tempdir_in(
            dirs::cache_dir()
                .unwrap_or_else(|| PathBuf::from("/tmp"))
                .join("llm-benchmark-runner"),
        )
        .context("failed to create temp dir for APPS evaluation")?;
        let run_dir = run_tempdir.path();

        // Write problems and evaluation script
        fs::write(
            run_dir.join("problems.json"),
            serde_json::to_string_pretty(&problems)?,
        )?;
        let eval_script = build_evaluation_script()?;
        fs::write(run_dir.join("evaluate.py"), &eval_script)?;

        // Run evaluation in Docker
        println!(
            "  Running APPS evaluation for {} problems in Docker...",
            problems.len()
        );

        let mut docker = DockerRunConfig::new(
            &cfg.docker_image,
            vec!["python".to_string(), "evaluate.py".to_string()],
            cfg.timeout_secs,
        );
        docker
            .mounts
            .push(crate::docker_runner::DockerMount::readwrite(
                run_dir, "/work",
            ));
        docker.workdir = Some("/work".to_string());
        docker.name_prefix = "llm-benchmark-runner-apps".to_string();
        docker.network_none = true;
        docker.read_only_root = true;
        docker.tmpfs = vec!["/tmp".to_string()];
        docker.pids_limit = Some(50);

        let output = DockerRunner::run(&docker)?;
        if !output.success() {
            return Err(anyhow::anyhow!(
                "Docker evaluation failed: {}",
                output.error_message()
            ));
        }
        println!("  Evaluation complete. Exit code: {:?}", output.exit_code);

        // A missing results file or an incomplete result map means Docker did
        // not actually evaluate every submitted problem.  Do not turn those
        // placeholders into authoritative zero-score results.
        let results_path = run_dir.join("results.json");
        if !results_path.exists() {
            return Err(anyhow::anyhow!(
                "APPS Docker evaluation did not produce results.json"
            ));
        }
        let passed_map: HashMap<String, bool> =
            serde_json::from_str(&fs::read_to_string(&results_path)?)?;
        Ok(Some(merge_apps_results(
            task_results,
            &problems,
            &passed_map,
        )?))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let raw = &b.raw;

        let per_task: Vec<&serde_json::Value> = raw
            .get("per_task")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().collect())
            .unwrap_or_default();

        let total = per_task.len();
        let mut total_score = 0.0;

        // Per-difficulty breakdown
        let mut difficulty_scores: BTreeMap<String, Vec<f64>> = BTreeMap::new();

        for task in &per_task {
            let meta = task.get("metadata").unwrap_or(&JsonValue::Null);
            let passed = task
                .get("passed")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let score = if passed { 1.0 } else { 0.0 };
            total_score += score;

            if let Some(difficulty) = meta.get("difficulty").and_then(|v| v.as_str()) {
                difficulty_scores
                    .entry(difficulty.to_string())
                    .or_default()
                    .push(score);
            }
        }

        let pass_rate = if total > 0 {
            total_score / total as f64 * 100.0
        } else {
            0.0
        };

        let mut scores = BTreeMap::new();
        scores.insert(
            "pass_rate".to_string(),
            Score::float(pass_rate, ScoreUnit::Percent)
                .primary(true)
                .higher_is_better(true)
                .display(format!("{pass_rate:.1}%")),
        );
        scores.insert(
            "total_problems".to_string(),
            Score::integer(total as i64, ScoreUnit::Count),
        );

        // Per-difficulty breakdown
        let mut difficulty_rows = BTreeMap::new();
        for (difficulty, scores_list) in &difficulty_scores {
            let mean = scores_list.iter().sum::<f64>() / scores_list.len() as f64;
            difficulty_rows.insert(
                difficulty.clone(),
                BTreeMap::from_iter([
                    (
                        "pass_rate".to_string(),
                        Score::float(mean * 100.0, ScoreUnit::Percent)
                            .display(format!("{:.1}%", mean * 100.0)),
                    ),
                    (
                        "count".to_string(),
                        Score::integer(scores_list.len() as i64, ScoreUnit::Count),
                    ),
                ]),
            );
        }

        let mut breakdowns = BTreeMap::new();
        if !difficulty_rows.is_empty() {
            breakdowns.insert(
                "Per-Difficulty Breakdown".to_string(),
                BreakdownTable {
                    title: "Pass Rate by Difficulty".to_string(),
                    rows: difficulty_rows,
                },
            );
        }

        Ok(BenchmarkResult {
            scores,
            breakdowns,
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![crate::shared::Diagnostic {
                level: "info".to_string(),
                message: format!("APPS: {pass_rate:.1}% pass rate across {total} problems"),
            }],
            raw: raw.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_python_code_from_fence() {
        let response = "Here's the solution:\n```python\ndef solve(x):\n    return x + 1\n```";
        let code = extract_code(response);
        assert!(code.contains("def solve"));
        assert!(!code.contains("```"));
    }

    #[test]
    fn extract_python_code_from_generic_fence() {
        let response = "Here's the solution:\n```\ndef solve(x):\n    return x + 1\n```";
        let code = extract_code(response);
        assert!(code.contains("def solve"));
    }

    #[test]
    fn extract_code_fallback_no_fence() {
        let response = "def solve(x):\n    return x + 1";
        let code = extract_code(response);
        assert_eq!(code, "def solve(x):\n    return x + 1");
    }

    #[test]
    fn apps_instance_deserializes_correctly() {
        let json = r#"{"problem_id": "1", "problem": "test", "is_unit_test": "yes", "difficulty": "introductory", "test": "assert solve(1) == 2"}"#;
        let instance: AppsInstance = serde_json::from_str(json).unwrap();
        assert!(instance.is_call_based());
        assert_eq!(instance.difficulty, "introductory");
    }

    #[test]
    fn apps_instance_stdin_mode() {
        let json = r#"{"problem_id": "2", "problem": "test", "is_unit_test": "no", "difficulty": "interview", "input": "5", "output": "10"}"#;
        let instance: AppsInstance = serde_json::from_str(json).unwrap();
        assert!(!instance.is_call_based());
        assert_eq!(instance.input_text, "5");
        assert_eq!(instance.expected_output, "10");
    }

    #[test]
    fn build_prompt_call_based() {
        let instance = AppsInstance {
            problem_id: "1".to_string(),
            problem: "Write a function to add two numbers.".to_string(),
            input_output: JsonValue::Null,
            starter_code: String::new(),
            is_unit_test: "yes".to_string(),
            difficulty: "introductory".to_string(),
            test: "assert solve(1, 2) == 3".to_string(),
            expected_output: String::new(),
            input_text: String::new(),
            test_type: String::new(),
            start_code: String::new(),
        };
        let prompt = build_prompt(&instance);
        assert!(prompt.contains("solve()"));
        assert!(prompt.contains("Write a function to add two numbers"));
    }

    #[test]
    fn build_prompt_stdin() {
        let instance = AppsInstance {
            problem_id: "2".to_string(),
            problem: "Read a number and double it.".to_string(),
            input_output: JsonValue::Null,
            starter_code: String::new(),
            is_unit_test: "no".to_string(),
            difficulty: "interview".to_string(),
            test: String::new(),
            expected_output: "10".to_string(),
            input_text: "5".to_string(),
            test_type: String::new(),
            start_code: String::new(),
        };
        let prompt = build_prompt(&instance);
        assert!(prompt.contains("stdin"));
        assert!(prompt.contains("Read a number and double it"));
    }

    #[test]
    fn difficulty_filtering() {
        let items = vec![
            AppsInstance {
                problem_id: "1".to_string(),
                problem: "test".to_string(),
                input_output: JsonValue::Null,
                starter_code: String::new(),
                is_unit_test: "yes".to_string(),
                difficulty: "introductory".to_string(),
                test: String::new(),
                expected_output: String::new(),
                input_text: String::new(),
                test_type: String::new(),
                start_code: String::new(),
            },
            AppsInstance {
                problem_id: "2".to_string(),
                problem: "test".to_string(),
                input_output: JsonValue::Null,
                starter_code: String::new(),
                is_unit_test: "yes".to_string(),
                difficulty: "interview".to_string(),
                test: String::new(),
                expected_output: String::new(),
                input_text: String::new(),
                test_type: String::new(),
                start_code: String::new(),
            },
        ];
        let config = AppsConfig {
            num_samples: None,
            difficulty_filter: Some(vec!["introductory".to_string()]),
            timeout_secs: 120,
            docker_image: "test".to_string(),
        };
        let filtered = apply_filters(items, &config).unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].difficulty, "introductory");
    }

    #[test]
    fn download_rejects_a_later_malformed_page() {
        let mut server = mockito::Server::new();
        let row = |index: usize| {
            serde_json::json!({"row": {
                "problem_id": index.to_string(),
                "problem": "problem"
            }})
        };
        let rows: Vec<JsonValue> = (0..100).map(row).collect();
        let first = server
            .mock("GET", "/rows")
            .match_query(mockito::Matcher::UrlEncoded("offset".into(), "0".into()))
            .with_status(200)
            .with_body(serde_json::json!({"num_rows_total": 101, "rows": rows}).to_string())
            .create();
        let second = server
            .mock("GET", "/rows")
            .match_query(mockito::Matcher::UrlEncoded("offset".into(), "100".into()))
            .with_status(200)
            .with_body(serde_json::json!({"num_rows_total": 101}).to_string())
            .create();
        let client = reqwest::blocking::Client::new();
        assert!(download_apps_rows_from(&client, &format!("{}/rows", server.url())).is_err());
        first.assert();
        second.assert();
    }

    #[test]
    fn cache_error_preview_is_utf8_boundary_safe() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("apps.jsonl");
        let prefix = r#"{"problem_id":"1","problem":""#;
        let problem = format!("{}é trailing", "a".repeat(49 - prefix.len()));
        let line = format!("{prefix}{problem}\"}}");
        fs::write(&path, format!("{line}\n")).unwrap();
        let items = read_apps_cache(&path).unwrap();
        assert_eq!(items.len(), 1);

        fs::write(&path, "").unwrap();
        assert!(read_apps_cache(&path).is_err());
    }

    #[test]
    fn placeholder_checkpoint_resume_is_disabled() {
        assert!(!AppsBenchmark::default().supports_task_resume());
    }

    #[test]
    fn merge_requires_results_for_every_evaluated_problem() {
        let problems = vec![serde_json::Map::from_iter([(
            "task_id".to_string(),
            JsonValue::String("task-0".to_string()),
        )])];
        let results = vec![
            TaskResult::new("task-0", false, 0.0, vec![]),
            TaskResult::new("task-1", false, 0.0, vec![]),
        ];
        let passed = HashMap::from([("task-0".to_string(), true)]);
        let merged = merge_apps_results(&results, &problems, &passed).unwrap();
        assert!(merged[0].passed);
        assert!(!merged[1].passed, "unevaluated rows are not rewritten");
        assert!(merge_apps_results(&results, &problems, &HashMap::new()).is_err());
    }
}
