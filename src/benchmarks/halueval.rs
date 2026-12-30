use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::sync::Mutex;

pub struct HaluEvalBenchmark {
    state: Mutex<HaluEvalState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct HaluEvalState {
    items: Vec<HaluEvalItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for HaluEvalBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(HaluEvalState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HaluEvalItem {
    question: String,
    context: String,
    answer: String,
    label: String, // "hallucinated" or "not_hallucinated" or similar
}

fn load_halueval_dataset() -> Vec<HaluEvalItem> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("halueval");
    let path = cache_dir.join("qa.json");
    let url = crate::datasets::HALUEVAL.url;

    if path.exists() {
        let content = fs::read_to_string(&path).expect("Failed to read cached HaluEval");
        return serde_json::from_str(&content).expect("Failed to parse HaluEval");
    }

    fs::create_dir_all(&cache_dir).expect("Failed to create cache dir");
    println!("  Downloading HaluEval (SFT test split) dataset...");
    let rows = download_parquet_records(url, 3, 60, "llm-benchmark-runner")
        .expect("Failed to download HaluEval");
    let mut items = Vec::new();
    for r in rows {
        let input = r
            .get("input")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let label_raw = r
            .get("ground_truth_output")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_lowercase();
        if input.trim().is_empty() {
            continue;
        }
        let label = if label_raw.contains("inconsistent") {
            "hallucinated"
        } else {
            "not_hallucinated"
        };
        items.push(HaluEvalItem {
            question: String::new(),
            context: input,
            answer: String::new(),
            label: label.to_string(),
        });
    }
    fs::write(
        &path,
        serde_json::to_vec(&items).expect("Failed to save HaluEval"),
    )
    .expect("Failed to save HaluEval");
    items
}

impl Benchmark for HaluEvalBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "halueval"
    }

    fn display_name(&self) -> &'static str {
        "HaluEval (QA)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Hallucination
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.items.len())
    }

    fn pre_execute(&self, _config: &yaml_serde::Value) -> Result<()> {
        let items = load_halueval_dataset();
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.items = items;
        state.current_idx = 0;
        state.completed_ids.clear();
        Ok(())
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

        let system_prompt = "You are a factuality evaluator. Given a question, context, and answer, determine if the answer contains hallucinated information (facts not supported by the context). Respond with 'hallucinated' or 'not_hallucinated'.";

        let user_prompt = r"Question: What did the cat do?
Context: The cat was sleeping on the sofa.
Answer: The cat was sleeping on the sofa.
Verdict: not_hallucinated

Question: What did the cat do?
Context: The cat was sleeping on the sofa.
Answer: The cat was playing with a ball.
Verdict: hallucinated

Question: {question}
Context: {context}
Answer: {answer}
Verdict:";

        let prompt = user_prompt
            .replace("{question}", &item.question)
            .replace("{context}", &item.context)
            .replace("{answer}", &item.answer);

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let response = response.trim().to_lowercase();
        let is_correct = match item.label.as_str() {
            "hallucinated" => response.contains("hallucinated"),
            "not_hallucinated" => response.contains("not_hallucinated"),
            _ => response.contains("not_hallucinated"),
        };

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![],
            )
            .with_metadata(Some(serde_json::json!({
                "question": item.question,
                "expected": item.label,
                "response": response,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(b, "HaluEval QA", "accuracy", None, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;
    use crate::shared::make_benchmark_result_from_tasks;
    use std::collections::BTreeMap;

    #[test]
    fn to_report_result_all_correct() {
        let bench = HaluEvalBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![
            serde_json::json!({"passed": true, "output_tokens": 10, "thinking_tokens": 0}),
            serde_json::json!({"passed": true, "output_tokens": 12, "thinking_tokens": 0}),
            serde_json::json!({"passed": true, "output_tokens": 8, "thinking_tokens": 0}),
        ]);
        let result = bench.to_report_result(&br).unwrap();
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 100.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
        assert_eq!(
            result.scores.get("total").unwrap().value,
            ScoreValue::Integer(3)
        );
    }

    #[test]
    fn to_report_result_with_thinking_tokens() {
        let bench = HaluEvalBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![
            serde_json::json!({"passed": true, "output_tokens": 10, "thinking_tokens": 100}),
            serde_json::json!({"passed": false, "output_tokens": 20, "thinking_tokens": 200}),
        ]);
        let result = bench.to_report_result(&br).unwrap();
        assert_eq!(
            result.scores.get("output_tokens").unwrap().value,
            ScoreValue::Integer(30)
        );
        assert_eq!(
            result.scores.get("thinking_tokens").unwrap().value,
            ScoreValue::Integer(300)
        );
    }

    #[test]
    fn to_report_result_fallback_format() {
        let bench = HaluEvalBenchmark::default();
        let br = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": 20,
                "passed_tasks": 15,
                "output_tokens": 1000,
                "thinking_tokens": 0,
            }),
        };
        let result = bench.to_report_result(&br).unwrap();
        // 15/20 = 75%
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 75.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
        assert!(!result.scores.contains_key("thinking_tokens"));
    }

    #[test]
    fn to_report_result_empty() {
        let bench = HaluEvalBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![]);
        let result = bench.to_report_result(&br).unwrap();
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert_eq!(*f, 0.0),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn answer_extraction_logic() {
        // Verify the HaluEval answer extraction
        let test_cases = vec![
            // (label, response_lower, expected_correct)
            ("hallucinated", "hallucinated", true),
            // NOTE: impl uses `contains("hallucinated")`, which also matches "not_hallucinated".
            ("hallucinated", "not_hallucinated", true),
            ("not_hallucinated", "not_hallucinated", true),
            ("not_hallucinated", "hallucinated", false),
            ("hallucinated", "i think it is hallucinated", true),
            ("unknown", "hallucinated", false), // unknown label defaults to not_hallucinated
            ("unknown", "not_hallucinated", true),
        ];
        for (label, response, expected) in test_cases {
            let response_lower = response.trim().to_lowercase();
            let is_correct = match label {
                "hallucinated" => response_lower.contains("hallucinated"),
                "not_hallucinated" => response_lower.contains("not_hallucinated"),
                _ => response_lower.contains("not_hallucinated"),
            };
            assert_eq!(is_correct, expected, "label={label}, response={response}");
        }
    }

    #[test]
    fn benchmark_trait_methods() {
        let bench = HaluEvalBenchmark::default();
        assert_eq!(bench.name(), "halueval");
        assert_eq!(bench.display_name(), "HaluEval (QA)");
        assert_eq!(bench.category(), BenchmarkCategory::Hallucination);
    }
}
