use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::sync::Mutex;

pub struct TriviaQABenchmark {
    state: Mutex<TriviaQAState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct TriviaQAState {
    items: Vec<TriviaQARow>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for TriviaQABenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(TriviaQAState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TriviaQARow {
    question: String,
    entity_pages: Option<Vec<TriviaQAEntity>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TriviaQAEntity {
    title: String,
}

fn load_trivia_qa() -> Result<Vec<TriviaQARow>> {
    use anyhow::Context;
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("trivia_qa");
    let path = cache_dir.join("rc.nocontext.json");
    let url = crate::datasets::TRIVIAQA.url;

    if path.exists() {
        let content = fs::read_to_string(&path)?;
        return serde_json::from_str(&content).context("parse cached TriviaQA");
    }

    fs::create_dir_all(&cache_dir).context("create trivia_qa cache dir")?;
    println!("  Downloading TriviaQA (rc.nocontext) dataset...");
    let rows = download_parquet_records(url, 3, 60, "llm-benchmark-runner")
        .context("download TriviaQA parquet")?;
    let items: Vec<TriviaQARow> = rows
        .iter()
        .map(|r| TriviaQARow {
            question: r
                .get("question")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            entity_pages: None,
        })
        .collect();
    fs::write(&path, serde_json::to_vec(&items)?).context("save TriviaQA cache")?;
    Ok(items)
}

impl Benchmark for TriviaQABenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "triviaqa"
    }

    fn display_name(&self) -> &'static str {
        "TriviaQA (Closed-Book)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Knowledge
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

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.items.len())
    }

    fn pre_execute(&self, _config: &yaml_serde::Value) -> Result<()> {
        let items = load_trivia_qa()?;
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.items = items;
        state.current_idx = 0;
        state.completed_ids.clear();
        Ok(())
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

        let system_prompt =
            "You are a trivia expert. Answer with a single factual entity (person, place, thing).";

        let user_prompt = r"Question: Who discovered penicillin?
Answer: Alexander Fleming

Question: What is the largest ocean on Earth?
Answer: Pacific Ocean

Question: {question}
Answer:";

        let prompt = user_prompt.replace("{question}", &item.question);
        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let response = response.trim().to_lowercase();
        let is_correct = item.entity_pages.as_ref().is_some_and(|entities| {
            entities.iter().any(|e| {
                let title = e.title.to_lowercase();
                response.contains(&title) || title.contains(&response)
            })
        });

        let entity_titles: Vec<String> = item
            .entity_pages
            .as_ref()
            .map(|entities| entities.iter().map(|e| e.title.clone()).collect())
            .unwrap_or_default();

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![],
            )
            .with_metadata(Some(serde_json::json!({
                "question": item.question,
                "entities": entity_titles,
                "response": response,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(b, "TriviaQA", "exact_match", None, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;
    use std::collections::BTreeMap;

    #[test]
    fn to_report_result_all_correct() {
        let bench = TriviaQABenchmark::default();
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
        match &result.scores.get("exact_match").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 100.0).abs() < 0.1),
            _ => panic!("expected float"),
        }
        match &result.scores.get("total").unwrap().value {
            ScoreValue::Integer(n) => assert_eq!(*n, 2),
            _ => panic!("expected integer"),
        }
    }

    #[test]
    fn to_report_result_half_correct() {
        let bench = TriviaQABenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "output_tokens": 30},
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
        match &result.scores.get("exact_match").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 50.0).abs() < 0.1),
            _ => panic!("expected float"),
        }
        match &result.scores.get("correct").unwrap().value {
            ScoreValue::Integer(n) => assert_eq!(*n, 1),
            _ => panic!("expected integer"),
        }
    }

    #[test]
    fn to_report_result_empty() {
        let bench = TriviaQABenchmark::default();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": []}),
        };
        let result = bench.to_report_result(&input).unwrap();
        match &result.scores.get("exact_match").unwrap().value {
            ScoreValue::Float(f) => assert_eq!(*f, 0.0),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn to_report_result_with_thinking_tokens() {
        let bench = TriviaQABenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "output_tokens": 10, "thinking_tokens": 50},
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
        assert!(result.scores.contains_key("thinking_tokens"));
    }
}
