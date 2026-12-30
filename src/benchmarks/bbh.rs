use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use std::fs;
use std::sync::Mutex;

pub struct BbhBenchmark {
    state: Mutex<BbhState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct BbhState {
    tasks: Vec<BbhTask>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for BbhBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(BbhState {
                tasks: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct BbhTask {
    #[serde(rename = "input")]
    input_text: String,
    target: String,
    task_name: String,
    #[serde(default)]
    few_shot_examples: Vec<BbhExample>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct BbhExample {
    #[serde(rename = "input")]
    input_text: String,
    target: String,
}

/// BBH task definitions — focus on the contradiction/logic tasks most relevant to the plan.
const BBH_TASKS: &[&str] = &[
    "logical_deduction_three_objects",
    "logical_deduction_five_objects",
    "temporal_sequences",
    "disambiguation_qa",
    "hyperbaton",
    "reasoning_about_colored_objects",
    "object_counting",
    "tracking_shuffled_objects_three_objects",
    "tracking_shuffled_objects_five_objects",
    "tracking_shuffled_objects_seven_objects",
    "date_understanding",
    "navigate",
    "penguins_in_a_table",
    "reasoning_about_color",
    "boolean_expressions",
    "movie_recommendation",
    "salient_translation_error_detection",
    "cause_and_effect",
    "multistep_arithmetic_two",
    "web_of_lies",
    "formal_fallacies",
    "sports_understanding",
    "dyck_languages",
];

/// Task-specific instructions for BBH
fn task_instruction(task_name: &str) -> &'static str {
    match task_name {
        "logical_deduction_three_objects" => {
            "You are given three objects and a set of clues. Deduce the correct ordering."
        }
        "logical_deduction_five_objects" => {
            "You are given five objects and a set of clues. Deduce the correct ordering."
        }
        "temporal_sequences" => "Given a sequence of events, determine the correct temporal order.",
        "disambiguation_qa" => {
            "Given a passage with ambiguous references, answer questions about what each reference means."
        }
        "hyperbaton" => {
            "Determine whether a sentence with a syntactic manipulation preserves its meaning."
        }
        "reasoning_about_colored_objects" | "reasoning_about_color" => {
            "Reason about objects with different colors and their properties."
        }
        "object_counting" => "Count objects described in a text.",
        "tracking_shuffled_objects_three_objects" => {
            "Track the positions of three objects as they are shuffled around."
        }
        "tracking_shuffled_objects_five_objects" => {
            "Track the positions of five objects as they are shuffled around."
        }
        "tracking_shuffled_objects_seven_objects" => {
            "Track the positions of seven objects as they are shuffled around."
        }
        "date_understanding" => "Understand and reason about dates and temporal relationships.",
        "navigate" => "Follow directions and determine the final position.",
        "penguins_in_a_table" => "Answer questions based on a table of penguin data.",
        "boolean_expressions" => "Evaluate boolean expressions.",
        "movie_recommendation" => {
            "Given a movie description, recommend similar movies from a list."
        }
        "salient_translation_error_detection" => {
            "Detect the most salient error in a translated text."
        }
        "cause_and_effect" => "Identify cause and effect relationships in short scenarios.",
        "multistep_arithmetic_two" => "Solve multi-step arithmetic problems.",
        "web_of_lies" => "Determine the truth value of statements based on who said what.",
        "formal_fallacies" => "Identify whether arguments are valid or fallacious.",
        "sports_understanding" => "Answer questions based on sports rules and scenarios.",
        "dyck_languages" => "Complete a Dyck language string (balanced parentheses).",
        _ => "Answer the following question based on the provided information.",
    }
}

/// Convert `BbhInstance` objects into `BbhTask` objects for a given task name.
fn instances_to_tasks(instances: Vec<BbhInstance>, task_name: &str) -> Vec<BbhTask> {
    instances
        .into_iter()
        .map(|item| BbhTask {
            input_text: item.input,
            target: item.target,
            task_name: task_name.to_string(),
            few_shot_examples: item
                .few_shot_examples
                .unwrap_or_default()
                .into_iter()
                .map(|e| BbhExample {
                    input_text: e.input,
                    target: e.target,
                })
                .collect(),
        })
        .collect()
}

fn load_bbh_tasks(selected_tasks: &[&str]) -> Result<Vec<BbhTask>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("bbh");
    load_bbh_tasks_with(selected_tasks, &cache_dir, |task_name| {
        download_bbh_instances(task_name)
    })
}

fn download_bbh_instances(task_name: &str) -> Result<Vec<BbhInstance>> {
    // BBH on HuggingFace is hosted as per-task parquet shards.
    let url = crate::datasets::BBH_URL_TEMPLATE.replace("{0}", task_name);
    let rows = download_parquet_records(&url, 2, 120, "llm-benchmark-runner")?;
    let instances = rows
        .iter()
        .map(|row| {
            Ok(BbhInstance {
                input: row
                    .get("input")
                    .and_then(|value| value.as_str())
                    .ok_or_else(|| anyhow::anyhow!("BBH row for {task_name} has no input"))?
                    .to_string(),
                target: row
                    .get("target")
                    .and_then(|value| value.as_str())
                    .ok_or_else(|| anyhow::anyhow!("BBH row for {task_name} has no target"))?
                    .to_string(),
                few_shot_examples: None,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if instances.is_empty() {
        anyhow::bail!("BBH task {task_name} downloaded no instances");
    }
    Ok(instances)
}

fn load_bbh_tasks_with<F>(
    selected_tasks: &[&str],
    cache_dir: &std::path::Path,
    mut fetch: F,
) -> Result<Vec<BbhTask>>
where
    F: FnMut(&str) -> Result<Vec<BbhInstance>>,
{
    if selected_tasks.is_empty() {
        anyhow::bail!("BBH requires at least one task");
    }
    fs::create_dir_all(cache_dir)?;
    let mut all_tasks = Vec::new();

    for task_name in selected_tasks {
        let task_file = cache_dir.join(format!("{task_name}.json"));
        let cached = if task_file.exists() {
            let cached_result: Result<Vec<BbhInstance>> = fs::read_to_string(&task_file)
                .context("read BBH cache")
                .and_then(|content| serde_json::from_str(&content).context("parse BBH cache"));
            match cached_result {
                Ok(instances) if !instances.is_empty() => Some(instances),
                Ok(_) => {
                    eprintln!("  Warning: BBH cache for {task_name} is empty; downloading again");
                    None
                }
                Err(error) => {
                    eprintln!(
                        "  Warning: BBH cache for {task_name} is invalid, downloading again ({error:#})"
                    );
                    None
                }
            }
        } else {
            None
        };

        let instances = if let Some(instances) = cached {
            instances
        } else {
            let instances =
                fetch(task_name).with_context(|| format!("failed to load BBH task {task_name}"))?;
            if instances.is_empty() {
                anyhow::bail!("BBH task {task_name} returned no instances");
            }
            let bytes = serde_json::to_vec(&instances)?;
            let tmp = task_file.with_extension(format!("json.tmp.{}", std::process::id()));
            let write_result = (|| -> Result<()> {
                fs::write(&tmp, bytes)?;
                fs::rename(&tmp, &task_file)?;
                Ok(())
            })();
            if write_result.is_err() {
                let _ = fs::remove_file(&tmp);
            }
            write_result?;
            instances
        };
        all_tasks.extend(instances_to_tasks(instances, task_name));
    }

    if all_tasks.is_empty() {
        anyhow::bail!("BBH selected tasks produced no instances");
    }
    Ok(all_tasks)
}

#[derive(Debug, Serialize, Deserialize)]
struct BbhInstance {
    input: String,
    target: String,
    #[serde(default)]
    few_shot_examples: Option<Vec<BbhRawExample>>,
}

#[derive(Debug, Serialize, Deserialize)]
struct BbhRawExample {
    input: String,
    target: String,
}

impl Benchmark for BbhBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, tasks, limit)
    }

    fn name(&self) -> &'static str {
        "bbh"
    }

    fn display_name(&self) -> &'static str {
        "BBH (Big-Bench Hard — Logic & Reasoning)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Reasoning
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        // Default to logic/contradiction tasks; can be overridden
        let selected_tasks: Vec<&str> = if let Some(tasks_val) = config.get("tasks") {
            let tasks_val = tasks_val
                .as_sequence()
                .ok_or_else(|| anyhow::anyhow!("BBH tasks must be a sequence"))?;
            if tasks_val.is_empty() {
                anyhow::bail!("BBH tasks must contain at least one task");
            }
            tasks_val
                .iter()
                .map(|task| {
                    task.as_str()
                        .ok_or_else(|| anyhow::anyhow!("BBH task entries must be strings"))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            // Default: use first 8 tasks from BBH_TASKS.
            BBH_TASKS[..8].to_vec()
        };

        let tasks = load_bbh_tasks(&selected_tasks)?;
        println!(
            "  BBH: {} tasks from {} task types loaded",
            tasks.len(),
            selected_tasks.len()
        );
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.tasks = tasks;
        state.current_idx = 0;
        state.completed_ids.clear();
        Ok(())
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.tasks.len())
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

    fn max_parallel(&self) -> usize {
        usize::MAX
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (task, idx) = {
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
                state.current_idx += 1;
                break (task, idx);
            }
        };

        let system_prompt = task_instruction(&task.task_name);

        // Build few-shot examples
        let examples_str = task
            .few_shot_examples
            .iter()
            .map(|e| format!("Input: {}\nAnswer: {}\n", e.input_text, e.target))
            .collect::<Vec<_>>()
            .join("\n");

        let user_prompt = format!(
            "{}\n\n{}Input: {}\nAnswer:",
            system_prompt,
            if examples_str.is_empty() {
                String::new()
            } else {
                format!("Examples:\n\n{examples_str}")
            },
            task.input_text
        );

        let response = tracker.chat_completion(&model.model_name, system_prompt, &user_prompt)?;
        let response_trimmed = response.trim();

        // Exact match or substring containment for BBH
        let target_trimmed = task.target.trim();
        let is_correct = response_trimmed == target_trimmed
            || response_trimmed.to_lowercase() == target_trimmed.to_lowercase()
            || (target_trimmed.len() < 10
                && response_trimmed
                    .to_lowercase()
                    .contains(&target_trimmed.to_lowercase()));

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![task.task_name.clone()],
            )
            .with_metadata(Some(serde_json::json!({
                "task_name": task.task_name,
                "expected": task.target,
                "response": response_trimmed,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "Big-Bench-Hard",
            "accuracy",
            Some(("By Task", "Accuracy by Task")),
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instance(input: &str) -> BbhInstance {
        BbhInstance {
            input: input.to_string(),
            target: "answer".to_string(),
            few_shot_examples: None,
        }
    }

    #[test]
    fn failed_download_is_not_cached_and_is_retried() {
        let tmp = tempfile::tempdir().unwrap();
        let mut attempts = 0;
        let result = load_bbh_tasks_with(&["task"], tmp.path(), |_| {
            attempts += 1;
            Err(anyhow::anyhow!("download failed"))
        });
        assert!(result.is_err());
        assert_eq!(attempts, 1);
        assert!(!tmp.path().join("task.json").exists());

        let tasks =
            load_bbh_tasks_with(&["task"], tmp.path(), |_| Ok(vec![instance("question")])).unwrap();
        assert_eq!(tasks.len(), 1);
        assert!(tmp.path().join("task.json").exists());
    }

    #[test]
    fn empty_cache_is_redownloaded_and_partial_selection_fails() {
        let tmp = tempfile::tempdir().unwrap();
        fs::write(tmp.path().join("task.json"), b"[]").unwrap();
        let tasks =
            load_bbh_tasks_with(&["task"], tmp.path(), |_| Ok(vec![instance("fresh")])).unwrap();
        assert_eq!(tasks[0].input_text, "fresh");

        let result = load_bbh_tasks_with(&["good", "bad"], tmp.path(), |name| {
            if name == "bad" {
                Err(anyhow::anyhow!("bad shard"))
            } else {
                Ok(vec![instance("good")])
            }
        });
        assert!(result.is_err());
        assert!(!tmp.path().join("bad.json").exists());
    }

    #[test]
    fn test_task_instruction_known() {
        let instr = task_instruction("date_understanding");
        assert!(!instr.is_empty());
    }

    #[test]
    fn test_task_instruction_unknown() {
        let instr = task_instruction("nonexistent_task_xyz");
        assert_eq!(
            instr,
            "Answer the following question based on the provided information."
        );
    }

    #[test]
    fn test_instances_to_tasks_empty() {
        let tasks = instances_to_tasks(Vec::new(), "test_task");
        assert!(tasks.is_empty());
    }

    #[test]
    fn test_instances_to_tasks_populated() {
        let instances = vec![BbhInstance {
            input: "What is 2+2?".to_string(),
            target: "4".to_string(),
            few_shot_examples: None,
        }];
        let tasks = instances_to_tasks(instances, "simple_math");
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].input_text, "What is 2+2?");
    }
}
