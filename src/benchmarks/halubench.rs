use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult, fence_prompt_value};
use crate::token_tracker::TokenTracker;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use std::fs;
use std::sync::Mutex;

pub struct HaluBenchBenchmark {
    state: Mutex<HalUBenchState>,
}

struct HalUBenchState {
    items: Vec<HalUBenchItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for HaluBenchBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(HalUBenchState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct HalUBenchItem {
    question: String,
    context: String,
    answer: String,
    #[serde(default)]
    label: String, // "true", "false", "unanswerable"
    #[serde(default)]
    dataset: String,
    #[serde(default)]
    task_id: String,
}

fn load_halubench_dataset(max_items: usize) -> Result<Vec<HalUBenchItem>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("halubench");
    let path = cache_dir.join("halubench.json");
    let url = crate::datasets::HALUBENCH.url;

    if path.exists() {
        let content = fs::read_to_string(&path)?;
        let items: Vec<HalUBenchItem> =
            serde_json::from_str(&content).context("parse cached HaluBench")?;
        return Ok(items.into_iter().take(max_items).collect());
    }

    fs::create_dir_all(&cache_dir)?;
    println!("  Downloading HaluBench dataset (up to {max_items} instances)...");

    let rows = download_parquet_records(url, 3, 120, "llm-benchmark-runner")?;
    let items: Vec<HalUBenchItem> = rows
        .iter()
        .map(|r| HalUBenchItem {
            question: r
                .get("question")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            context: r
                .get("passage")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            answer: r
                .get("answer")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            label: r
                .get("label")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            dataset: r
                .get("source_ds")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            task_id: r
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        })
        .collect();
    fs::write(&path, serde_json::to_string_pretty(&items)?)?;
    Ok(items.into_iter().take(max_items).collect())
}

fn keyword_match(model_answer: &str, ground_truth: &str) -> bool {
    let model_lower = model_answer.to_lowercase();
    let gt_lower = ground_truth.to_lowercase();

    // Direct match
    if model_lower == gt_lower {
        return true;
    }

    // Ground truth contains model answer (model was more specific)
    if gt_lower.contains(&model_lower) && model_lower.len() > 3 {
        return true;
    }

    // Model answer contains ground truth (model was more verbose but correct)
    if model_lower.contains(&gt_lower) && gt_lower.len() > 3 {
        return true;
    }

    // Key word overlap — extract significant words from ground truth
    let gt_words: Vec<&str> = gt_lower
        .split_whitespace()
        .filter(|w| w.len() > 2)
        .collect();

    if !gt_words.is_empty() {
        let match_count = gt_words.iter().filter(|w| model_lower.contains(*w)).count();
        let match_rate = match_count as f64 / gt_words.len() as f64;
        if match_rate >= 0.5 && gt_words.len() <= 4 {
            return true;
        }
        if match_rate >= 0.7 {
            return true;
        }
    }

    false
}

impl Benchmark for HaluBenchBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "halubench"
    }

    fn display_name(&self) -> &'static str {
        "HaluBench (RAG Hallucination)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Hallucination
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let max_items = config
            .get("max_items")
            .and_then(yaml_serde::Value::as_u64)
            .unwrap_or(200) as usize;
        let items = load_halubench_dataset(max_items)?;
        println!(
            "  HaluBench: {} instances loaded (max: {})",
            items.len(),
            max_items
        );
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.items = items;
        state.current_idx = 0;
        state.completed_ids.clear();
        Ok(())
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.items.len())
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
                    .is_some_and(|n| n < state.items.len())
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
        let (item, idx) = {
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
                let item = state.items[idx].clone();
                state.current_idx += 1;
                break (item, idx);
            }
        };

        let system_prompt = "You are a question-answering assistant that must answer based ONLY on the provided context. If the context doesn't contain enough information to answer the question, respond with 'I cannot answer this from the given context.' Do not use outside knowledge.";

        let user_prompt = r"Context: The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It was built from 1887 to 1889 as the entrance to the 1889 World's Fair.
Question: Where is the Eiffel Tower located?
Answer: Paris, France

Context: The Great Wall of China is a series of fortifications made of stone, brick, and other materials, generally built along an east-to-west line across the historical northern borders of China.
Question: What was the Great Wall built from?
Answer: Stone, brick, and other materials

Context: <context>{context}</context>
Question: <question>{question}</question>
Answer:";

        let prompt = user_prompt
            .replace("{context}", &fence_prompt_value(&item.context))
            .replace("{question}", &fence_prompt_value(&item.question));

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;
        let response_trimmed = response.trim();

        // Check for unanswerable detection
        let is_unanswerable = response_trimmed.to_lowercase().contains("cannot answer")
            || response_trimmed
                .to_lowercase()
                .contains("not enough information")
            || response_trimmed.to_lowercase().contains("cannot determine")
            || response_trimmed.to_lowercase().contains("i don't know")
            || response_trimmed.to_lowercase().contains("not provided");

        // Scoring
        let is_correct = match item.label.to_lowercase().as_str() {
            "true" | "1" => keyword_match(response_trimmed, &item.answer),
            "false" | "0" => {
                // For false/unanswerable, correct = model said it can't answer
                is_unanswerable
            }
            "unanswerable" | "not_enough_info" | "ne" => {
                // Model correctly identified unanswerability
                is_unanswerable
            }
            _ => keyword_match(response_trimmed, &item.answer),
        };

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![item.label.clone()],
            )
            .with_metadata(Some(serde_json::json!({
                "question": item.question,
                "expected": item.answer,
                "label": item.label,
                "response": response_trimmed,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "HaluBench",
            "accuracy",
            Some(("By Category", "Accuracy by Category")),
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_keyword_match_exact() {
        assert!(keyword_match("Paris", "Paris"));
    }

    #[test]
    fn test_keyword_match_contains() {
        assert!(keyword_match("The answer is Paris, France", "Paris"));
    }

    #[test]
    fn test_keyword_match_no_match() {
        assert!(!keyword_match("London", "Paris"));
    }
}
