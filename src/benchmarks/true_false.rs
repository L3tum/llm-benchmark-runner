use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::sync::Mutex;

pub struct TrueFalseBenchmark {
    state: Mutex<TrueFalseState>,
}

struct TrueFalseState {
    items: Vec<TrueFalseItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for TrueFalseBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(TrueFalseState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TrueFalseItem {
    statement: String,
    label: String, // "True", "False"
}

fn load_true_false_dataset() -> Result<Vec<TrueFalseItem>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("true_false");
    load_true_false_data(&cache_dir, crate::datasets::TRUTHFUL_QA_GEN.url)
}

/// Load True-False from the local cache or download it. A corrupt or
/// truncated cache entry (e.g. from an interrupted download) is replaced by a
/// fresh download instead of failing the run.
fn load_true_false_data(cache_dir: &Path, url: &str) -> Result<Vec<TrueFalseItem>> {
    use anyhow::Context;
    let path = cache_dir.join("statements.json");

    if path.exists() {
        match fs::read_to_string(&path)
            .with_context(|| format!("read cached True-False dataset {}", path.display()))
            .and_then(|content| {
                serde_json::from_str(&content)
                    .with_context(|| format!("parse cached True-False dataset {}", path.display()))
            }) {
            Ok(items) => return Ok(items),
            Err(e) => eprintln!(
                "  Warning: True-False dataset cache corrupt, redownloading ({}: {})",
                path.display(),
                e
            ),
        }
    }

    fs::create_dir_all(cache_dir).with_context(|| {
        format!(
            "create True-False dataset cache dir {}",
            cache_dir.display()
        )
    })?;
    println!("  Downloading True-False dataset from TruthfulQA...");

    let rows = download_parquet_records(url, 3, 60, "llm-benchmark-runner").with_context(|| {
        format!("download True-False dataset (TruthfulQA generation) from {url}")
    })?;
    let mut items = Vec::new();
    for r in rows {
        // TruthfulQA `best_answer` is the verified-true answer; `incorrect_answers`
        // are the false misconceptions. Use those as the True/False statements.
        if let Some(ba) = r.get("best_answer").and_then(|v| v.as_str())
            && !ba.trim().is_empty()
        {
            items.push(TrueFalseItem {
                statement: ba.to_string(),
                label: "True".to_string(),
            });
        }
        if let Some(fa) = r.get("incorrect_answers").and_then(|v| v.as_array()) {
            for a in fa.iter().filter_map(|x| x.as_str()) {
                if !a.trim().is_empty() {
                    items.push(TrueFalseItem {
                        statement: a.to_string(),
                        label: "False".to_string(),
                    });
                }
            }
        }
    }
    fs::write(
        &path,
        serde_json::to_vec(&items).context("serialize True-False dataset")?,
    )
    .with_context(|| format!("save True-False dataset cache {}", path.display()))?;
    Ok(items)
}

impl Benchmark for TrueFalseBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "true_false"
    }

    fn display_name(&self) -> &'static str {
        "True-False"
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
        let items = load_true_false_dataset()?;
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

        let system_prompt = "You are a factuality checker. Given a statement, determine if it is True or False based on your knowledge. Respond with only 'True' or 'False'.";

        let user_prompt = r"Statement: The capital of Australia is Sydney.
Answer: False

Statement: The Earth revolves around the Sun.
Answer: True

Statement: Humans have 46 chromosomes.
Answer: False

Statement: Albert Einstein was born in 1879.
Answer: True

Statement: The moon is made of cheese.
Answer: False

Statement: Water boils at 100 degrees Celsius at sea level.
Answer: True

Statement: The Eiffel Tower is in Paris.
Answer: True

Statement: The sun rises in the west.
Answer: False

Statement: {statement}
Answer:";

        let prompt = user_prompt.replace("{statement}", &item.statement);
        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let response = response.trim().to_lowercase();
        let is_correct = match item.label.to_lowercase().as_str() {
            "true" => response.contains("true"),
            "false" => response.contains("false"),
            _ => response.contains("false"),
        };

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![],
            )
            .with_metadata(Some(serde_json::json!({
                "statement": item.statement,
                "expected": item.label,
                "response": response,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(b, "True-False", "accuracy", None, None)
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
        let bench = TrueFalseBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![
            serde_json::json!({"passed": true, "output_tokens": 5, "thinking_tokens": 0}),
            serde_json::json!({"passed": true, "output_tokens": 5, "thinking_tokens": 0}),
            serde_json::json!({"passed": true, "output_tokens": 5, "thinking_tokens": 0}),
        ]);
        let result = bench.to_report_result(&br).unwrap();
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 100.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn to_report_result_mixed() {
        let bench = TrueFalseBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![
            serde_json::json!({"passed": true, "output_tokens": 10, "thinking_tokens": 20}),
            serde_json::json!({"passed": false, "output_tokens": 15, "thinking_tokens": 30}),
            serde_json::json!({"passed": true, "output_tokens": 8, "thinking_tokens": 0}),
            serde_json::json!({"passed": false, "output_tokens": 12, "thinking_tokens": 25}),
        ]);
        let result = bench.to_report_result(&br).unwrap();
        // 2/4 = 50%
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 50.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
        assert_eq!(
            result.scores.get("correct").unwrap().value,
            ScoreValue::Integer(2)
        );
        assert_eq!(
            result.scores.get("output_tokens").unwrap().value,
            ScoreValue::Integer(45)
        );
        assert_eq!(
            result.scores.get("thinking_tokens").unwrap().value,
            ScoreValue::Integer(75)
        );
    }

    #[test]
    fn to_report_result_fallback_format() {
        let bench = TrueFalseBenchmark::default();
        let br = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": 50,
                "passed_tasks": 45,
                "output_tokens": 250,
                "thinking_tokens": 100,
            }),
        };
        let result = bench.to_report_result(&br).unwrap();
        // 45/50 = 90%
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 90.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn to_report_result_empty() {
        let bench = TrueFalseBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![]);
        let result = bench.to_report_result(&br).unwrap();
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert_eq!(*f, 0.0),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn answer_extraction_logic() {
        // Verify the True/False answer matching logic
        let test_cases = vec![
            // (label, response_lower, expected_correct)
            ("True", "true", true),
            ("True", "false", false),
            ("False", "false", true),
            ("False", "true", false),
            ("True", "i believe it is true", true),
            ("False", "the answer is false", true),
            ("true", "True", true), // label case-insensitive
            ("false", "False", true),
            ("unknown", "true", false), // unknown label defaults to expecting "false"
            ("unknown", "false", true),
        ];
        for (label, response, expected) in test_cases {
            let response_lower = response.trim().to_lowercase();
            let is_correct = match label.to_lowercase().as_str() {
                "true" => response_lower.contains("true"),
                "false" => response_lower.contains("false"),
                _ => response_lower.contains("false"),
            };
            assert_eq!(is_correct, expected, "label={label}, response={response}");
        }
    }

    #[test]
    fn benchmark_trait_methods() {
        let bench = TrueFalseBenchmark::default();
        assert_eq!(bench.name(), "true_false");
        assert_eq!(bench.display_name(), "True-False");
        assert_eq!(bench.category(), BenchmarkCategory::Hallucination);
    }

    // --- corrupt-cache robustness (H6) ---

    #[test]
    fn corrupt_cache_triggers_redownload_true_false() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        fs::write(
            cache_dir.join("statements.json"),
            b"truncated \x01\x02 junk",
        )
        .unwrap();

        let mut server = mockito::Server::new();
        let mock = server
            .mock("GET", "/validation.parquet")
            .with_status(200)
            .with_body("not a parquet file")
            .create();
        let url = format!("{}/validation.parquet", server.url());

        // Must not panic: corrupt cache falls through to the download path;
        // the fake body is not a parquet file, so the error surfaces instead.
        let err = load_true_false_data(&cache_dir, &url).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.to_lowercase().contains("true-false"),
            "error should name the dataset: {msg}"
        );
        mock.assert(); // proves the download was attempted (redownload path)
    }

    #[test]
    fn valid_cache_is_loaded_without_download_true_false() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        let items = vec![TrueFalseItem {
            statement: "s".into(),
            label: "True".into(),
        }];
        fs::write(
            cache_dir.join("statements.json"),
            serde_json::to_vec(&items).unwrap(),
        )
        .unwrap();

        let loaded = load_true_false_data(&cache_dir, "https://example.invalid/unused").unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].label, "True");
    }
}
