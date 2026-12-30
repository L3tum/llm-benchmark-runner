use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::sync::Mutex;

pub struct RaceBenchmark {
    state: Mutex<RaceState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct RaceState {
    items: Vec<RaceItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for RaceBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(RaceState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RaceItem {
    passage: String,
    question: String,
    option_a: String,
    option_b: String,
    option_c: String,
    option_d: String,
    answer: String,
}

fn load_race_dataset() -> Result<Vec<RaceItem>> {
    use anyhow::Context;
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("race");
    let path = cache_dir.join("race.json");
    let url = crate::datasets::RACE.url;

    if path.exists() {
        let content = fs::read_to_string(&path)?;
        return serde_json::from_str(&content).context("parse cached RACE");
    }

    fs::create_dir_all(&cache_dir).context("create race cache dir")?;
    println!("  Downloading RACE dataset...");
    let rows = download_parquet_records(url, 3, 60, "llm-benchmark-runner")
        .context("download RACE parquet")?;
    let items: Vec<RaceItem> = rows
        .iter()
        .map(|r| {
            let opts: Vec<String> = r
                .get("options")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            RaceItem {
                passage: r
                    .get("article")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                question: r
                    .get("question")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                option_a: opts.first().cloned().unwrap_or_default(),
                option_b: opts.get(1).cloned().unwrap_or_default(),
                option_c: opts.get(2).cloned().unwrap_or_default(),
                option_d: opts.get(3).cloned().unwrap_or_default(),
                answer: r
                    .get("answer")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
            }
        })
        .collect();
    fs::write(&path, serde_json::to_vec(&items)?).context("save RACE cache")?;
    Ok(items)
}

impl Benchmark for RaceBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "race"
    }

    fn display_name(&self) -> &'static str {
        "RACE (Reading Comprehension)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Hallucination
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

    fn pre_execute(&self, _config: &yaml_serde::Value) -> Result<()> {
        let items = load_race_dataset()?;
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

        let system_prompt = "You are a reading comprehension expert. Read the passage carefully and answer the multiple-choice question based ONLY on the passage. Do not use external knowledge.";

        let user_prompt = r"Passage: The cat sat on the mat.
Question: What did the cat sit on?
A. The bed
B. The mat
C. The table
D. The chair
Answer: B

Passage: {passage}
Question: {question}
A. {option_a}
B. {option_b}
C. {option_c}
D. {option_d}
Answer:";

        let prompt = user_prompt
            .replace("{passage}", &item.passage)
            .replace("{question}", &item.question)
            .replace("{option_a}", &item.option_a)
            .replace("{option_b}", &item.option_b)
            .replace("{option_c}", &item.option_c)
            .replace("{option_d}", &item.option_d);

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let response = response.trim().to_ascii_uppercase();
        let is_correct = response.starts_with(&item.answer.to_ascii_uppercase());

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![],
            )
            .with_metadata(Some(serde_json::json!({
                "expected": item.answer,
                "response": response,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "RACE",
            "accuracy",
            Some(("By Subject", "Accuracy by Subject")),
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;
    use std::collections::BTreeMap;

    #[test]
    fn to_report_result_all_correct() {
        let bench = RaceBenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "output_tokens": 10},
                {"passed": true, "output_tokens": 20},
            ]
        });
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw,
        };
        let result = bench.to_report_result(&input).unwrap();
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 100.0).abs() < 0.1),
            _ => panic!("expected float"),
        }
        match &result.scores.get("total").unwrap().value {
            ScoreValue::Integer(n) => assert_eq!(*n, 2),
            _ => panic!("expected integer"),
        }
    }

    #[test]
    fn to_report_result_mixed_results() {
        let bench = RaceBenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "output_tokens": 50, "thinking_tokens": 10},
                {"passed": false, "output_tokens": 30, "thinking_tokens": 5},
                {"passed": false, "output_tokens": 20},
            ]
        });
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw,
        };
        let result = bench.to_report_result(&input).unwrap();
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 33.33).abs() < 0.1),
            _ => panic!("expected float"),
        }
        match &result.scores.get("correct").unwrap().value {
            ScoreValue::Integer(n) => assert_eq!(*n, 1),
            _ => panic!("expected integer"),
        }
        match &result.scores.get("output_tokens").unwrap().value {
            ScoreValue::Integer(n) => assert_eq!(*n, 100),
            _ => panic!("expected integer"),
        }
        match &result.scores.get("thinking_tokens").unwrap().value {
            ScoreValue::Integer(n) => assert_eq!(*n, 15),
            _ => panic!("expected integer"),
        }
    }

    #[test]
    fn to_report_result_empty() {
        let bench = RaceBenchmark::default();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": []}),
        };
        let result = bench.to_report_result(&input).unwrap();
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert_eq!(*f, 0.0),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn to_report_result_no_output_tokens_omitted() {
        let bench = RaceBenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true},
            ]
        });
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw,
        };
        let result = bench.to_report_result(&input).unwrap();
        assert!(!result.scores.contains_key("output_tokens"));
        assert!(!result.scores.contains_key("thinking_tokens"));
    }
}
