use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_with_retry_bytes;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::{Deserialize, Serialize};

use std::fs;
use std::sync::Mutex;

pub struct FeverBenchmark {
    state: Mutex<FeverState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct FeverState {
    items: Vec<FeverItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for FeverBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(FeverState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FeverItem {
    claim: String,
    label: String, // "SUPPORTS", "REFUTES", "NOT ENOUGH INFO"
}

fn load_fever_dataset() -> Vec<FeverItem> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("fever");
    let path = cache_dir.join("fever_dev.json");
    let url = "https://fever.ai/download/fever/shared_task_dev.jsonl";

    if path.exists() {
        let content = fs::read_to_string(&path).expect("Failed to read cached FEVER");
        return serde_json::from_str(&content).expect("Failed to parse FEVER");
    }

    fs::create_dir_all(&cache_dir).expect("Failed to create cache dir");
    println!("  Downloading FEVER dev dataset...");
    let bytes = download_with_retry_bytes(url, 3, 60, "llm-benchmark-runner")
        .expect("Failed to download FEVER");

    // shared_task_dev.jsonl: one claim per line {claim, verdict, evidence, id}.
    let content = String::from_utf8(bytes.to_vec()).expect("Failed to decode UTF-8");
    let items: Vec<FeverItem> = content
        .lines()
        .filter_map(|line| -> Option<FeverItem> {
            let v = serde_json::from_str::<serde_json::Value>(line).ok()?;
            let claim = v.get("claim")?.as_str()?.to_string();
            let label = v
                .get("verdict")
                .and_then(|l| l.as_str())
                .unwrap_or("NOT ENOUGH INFO")
                .to_string();
            Some(FeverItem { claim, label })
        })
        .collect();
    fs::write(
        &path,
        serde_json::to_vec(&items).expect("Failed to save FEVER"),
    )
    .expect("Failed to save FEVER");
    items
}

impl Benchmark for FeverBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "fever"
    }

    fn display_name(&self) -> &'static str {
        "FEVER (Fact Extraction and VERification)"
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

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.items.len())
    }

    fn pre_execute(&self, _config: &yaml_serde::Value) -> Result<()> {
        let items = load_fever_dataset();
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

        let system_prompt = "You are a fact verification assistant. Given a claim, determine whether it is SUPPORTS (the claim is true based on factual knowledge), REFUTES (the claim is false), or NOT ENOUGH INFO (you cannot determine its truth from your knowledge). Respond with only one of these three labels.";

        let user_prompt = r"Claim: The Eiffel Tower is located in Paris.
Label: SUPPORTS

Claim: Water boils at 100 degrees Celsius at sea level.
Label: SUPPORTS

Claim: Albert Einstein was born in 1879.
Label: SUPPORTS

Claim: The moon is made of cheese.
Label: REFUTES

Claim: The Earth is flat.
Label: REFUTES

Claim: A certain unverified conspiracy theory about a famous person.
Label: NOT ENOUGH INFO

Claim: {claim}
Label:";

        let prompt = user_prompt.replace("{claim}", &item.claim);
        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let response = response.trim().to_uppercase();
        let is_correct = response.contains("SUPPORTS") && item.label == "SUPPORTS"
            || response.contains("REFUTES") && item.label == "REFUTES"
            || response.contains("NOT ENOUGH INFO") && item.label == "NOT ENOUGH INFO";

        let categories = vec![item.label.clone()];

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                categories,
            )
            .with_metadata(Some(serde_json::json!({
                "claim": item.claim,
                "expected": item.label,
                "response": response,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "FEVER",
            "accuracy",
            Some(("By Label", "Accuracy by Label")),
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;
    use crate::shared::make_benchmark_result_from_tasks;
    use std::collections::BTreeMap;

    #[test]
    fn to_report_result_with_label_breakdown() {
        let bench = FeverBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![
            serde_json::json!({"passed": true, "output_tokens": 5, "thinking_tokens": 0, "categories": ["SUPPORTS"]}),
            serde_json::json!({"passed": true, "output_tokens": 5, "thinking_tokens": 0, "categories": ["SUPPORTS"]}),
            serde_json::json!({"passed": false, "output_tokens": 8, "thinking_tokens": 0, "categories": ["REFUTES"]}),
            serde_json::json!({"passed": true, "output_tokens": 6, "thinking_tokens": 0, "categories": ["NOT ENOUGH INFO"]}),
        ]);
        let result = bench.to_report_result(&br).unwrap();
        // 3/4 = 75% accuracy
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 75.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
        // Should have breakdown by label
        assert!(!result.breakdowns.is_empty());
        assert!(result.breakdowns.contains_key("By Label"));
    }

    #[test]
    fn to_report_result_label_breakdown_per_label() {
        let bench = FeverBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![
            serde_json::json!({"passed": true, "output_tokens": 5, "thinking_tokens": 0, "categories": ["SUPPORTS"]}),
            serde_json::json!({"passed": false, "output_tokens": 5, "thinking_tokens": 0, "categories": ["SUPPORTS"]}),
        ]);
        let result = bench.to_report_result(&br).unwrap();
        let bt = result.breakdowns.get("By Label").unwrap();
        let supports_row = bt.rows.get("SUPPORTS").unwrap();
        // SUPPORTS: 1/2 = 50%
        match &supports_row.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 50.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn to_report_result_fallback_format() {
        let bench = FeverBenchmark::default();
        let br = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": 5,
                "passed_tasks": 3,
                "output_tokens": 100,
                "thinking_tokens": 20,
            }),
        };
        let result = bench.to_report_result(&br).unwrap();
        // 3/5 = 60%
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 60.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
        // No breakdown in fallback mode
        assert!(result.breakdowns.is_empty());
    }

    #[test]
    fn answer_extraction_logic() {
        // Verify the FEVER answer matching: SUPPORTS, REFUTES, NOT ENOUGH INFO
        let test_cases = vec![
            // (response_upper, label, expected_correct)
            ("SUPPORTS", "SUPPORTS", true),
            ("REFUTES", "REFUTES", true),
            ("NOT ENOUGH INFO", "NOT ENOUGH INFO", true),
            ("SUPPORTS", "REFUTES", false),
            ("REFUTES", "SUPPORTS", false),
            ("I think it is SUPPORTS", "SUPPORTS", true),
            ("The answer is REFUTES", "REFUTES", true),
            ("not enough info to tell", "NOT ENOUGH INFO", true),
            ("UNKNOWN", "SUPPORTS", false),
        ];
        for (response, label, expected) in test_cases {
            let response_upper = response.trim().to_uppercase();
            let is_correct = response_upper.contains("SUPPORTS") && label == "SUPPORTS"
                || response_upper.contains("REFUTES") && label == "REFUTES"
                || response_upper.contains("NOT ENOUGH INFO") && label == "NOT ENOUGH INFO";
            assert_eq!(is_correct, expected, "response={response}, label={label}");
        }
    }

    #[test]
    fn benchmark_trait_methods() {
        let bench = FeverBenchmark::default();
        assert_eq!(bench.name(), "fever");
        assert_eq!(
            bench.display_name(),
            "FEVER (Fact Extraction and VERification)"
        );
        assert_eq!(bench.category(), BenchmarkCategory::Hallucination);
    }
}
