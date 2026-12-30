use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult, fence_prompt_value};
use crate::token_tracker::TokenTracker;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::sync::Mutex;

pub struct SnliBenchmark {
    state: Mutex<SnliState>,
}

struct SnliState {
    items: Vec<SnliItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for SnliBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(SnliState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct SnliItem {
    sentence1: String,  // premise
    sentence2: String,  // hypothesis
    gold_label: String, // "entailment", "contradiction", "neutral"
}

fn load_snli_dataset(max_items: usize) -> Result<Vec<SnliItem>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("snli");
    let path = cache_dir.join("snli_test.json");

    if path.exists() {
        let content = fs::read_to_string(&path).context("read cached SNLI")?;
        let items: Vec<SnliItem> = serde_json::from_str(&content).context("parse cached SNLI")?;
        return Ok(items.into_iter().take(max_items).collect());
    }

    fs::create_dir_all(&cache_dir).context("create snli cache dir")?;
    println!("  Downloading SNLI dataset (test split, up to {max_items} instances)...");

    // SNLI on HuggingFace is hosted as a parquet shard (plain_text/test).
    let url = crate::datasets::SNLI.url;
    let rows = download_parquet_records(url, 3, 120, "llm-benchmark-runner")?;

    let mut items = Vec::new();
    for r in rows {
        if items.len() >= max_items {
            break;
        }
        let sentence1 = r
            .get("premise")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let sentence2 = r
            .get("hypothesis")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let gold_label = match r.get("label").and_then(serde_json::Value::as_i64) {
            Some(0) => "entailment".to_string(),
            Some(1) => "neutral".to_string(),
            Some(2) => "contradiction".to_string(),
            _ => continue,
        };
        items.push(SnliItem {
            sentence1,
            sentence2,
            gold_label,
        });
    }
    fs::write(&path, serde_json::to_string_pretty(&items)?).context("save SNLI")?;
    Ok(items)
}

impl Benchmark for SnliBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "snli"
    }

    fn display_name(&self) -> &'static str {
        "SNLI (Natural Language Inference)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Reasoning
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

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let max_items = config
            .get("max_items")
            .and_then(yaml_serde::Value::as_u64)
            .unwrap_or(500) as usize;
        let items = load_snli_dataset(max_items)?;
        println!(
            "  SNLI: {} instances loaded (max: {})",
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

        let system_prompt = "You are a natural language inference assistant. Given a premise and a hypothesis, determine the relationship: ENTAILMENT (the hypothesis follows from the premise), CONTRADICTION (the hypothesis contradicts the premise), or NEUTRAL (the hypothesis is neither entailed nor contradicted). Respond with only ENTAILMENT, CONTRADICTION, or NEUTRAL.";

        let user_prompt = r"Premise: A person is riding a bicycle on a road.
Hypothesis: Someone is on a bike.
Relationship: ENTAILMENT

Premise: A person is riding a bicycle on a road.
Hypothesis: A person is driving a car.
Relationship: CONTRADICTION

Premise: A person is riding a bicycle on a road.
Hypothesis: The road is made of asphalt.
Relationship: NEUTRAL

Premise: Two dogs are playing in the park.
Hypothesis: Animals are outdoors.
Relationship: ENTAILMENT

Premise: Two dogs are playing in the park.
Hypothesis: The dogs are sleeping.
Relationship: CONTRADICTION

Premise: A woman is reading a book in the library.
Hypothesis: A person is indoors.
Relationship: NEUTRAL

Premise: {premise}
Hypothesis: {hypothesis}
Relationship:";

        let prompt = user_prompt
            .replace("{premise}", &fence_prompt_value(&item.sentence1))
            .replace("{hypothesis}", &fence_prompt_value(&item.sentence2));

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let response_upper = response.trim().to_uppercase();
        let predicted = if response_upper.contains("ENTAILMENT") {
            "entailment"
        } else if response_upper.contains("CONTRADICTION") {
            "contradiction"
        } else if response_upper.contains("NEUTRAL") {
            "neutral"
        } else {
            "unknown"
        };

        let is_correct = predicted == item.gold_label;

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![item.gold_label.clone()],
            )
            .with_metadata(Some(serde_json::json!({
                "premise": item.sentence1,
                "hypothesis": item.sentence2,
                "expected": item.gold_label,
                "predicted": predicted,
                "response": response.trim(),
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "SNLI",
            "accuracy",
            Some(("By Label", "Accuracy by Label")),
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_snli_default_state() {
        let bench = SnliBenchmark::default();
        let state = bench.state.lock().unwrap();
        assert!(state.items.is_empty());
        assert_eq!(state.current_idx, 0);
    }
}
