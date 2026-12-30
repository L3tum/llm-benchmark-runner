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

pub struct NQOpenBenchmark {
    state: Mutex<NQOpenState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct NQOpenState {
    items: Vec<NQOpenItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for NQOpenBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(NQOpenState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct NQOpenItem {
    question: String,
    answers: Vec<String>,
}

fn load_nq_open() -> Result<Vec<NQOpenItem>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("nq_open");
    load_nq_open_data(&cache_dir, crate::datasets::NQ_OPEN.url)
}

/// Load NQ-Open from the local cache or download it. A corrupt or truncated
/// cache entry (e.g. from an interrupted download) is replaced by a fresh
/// download instead of failing the run.
fn load_nq_open_data(cache_dir: &Path, url: &str) -> Result<Vec<NQOpenItem>> {
    use anyhow::Context;
    let path = cache_dir.join("NQ-Open.json");

    if path.exists() {
        match fs::read_to_string(&path)
            .with_context(|| format!("read cached NQ-Open {}", path.display()))
            .and_then(|content| {
                serde_json::from_str(&content)
                    .with_context(|| format!("parse cached NQ-Open {}", path.display()))
            }) {
            Ok(items) => return Ok(items),
            Err(e) => eprintln!(
                "  Warning: NQ-Open cache corrupt, redownloading ({}: {})",
                path.display(),
                e
            ),
        }
    }

    fs::create_dir_all(cache_dir)
        .with_context(|| format!("create nq_open cache dir {}", cache_dir.display()))?;
    println!("  Downloading NQ-Open dataset...");
    let rows = download_parquet_records(url, 3, 60, "llm-benchmark-runner")
        .with_context(|| format!("download NQ-Open from {url}"))?;
    let items: Vec<NQOpenItem> = rows
        .iter()
        .map(|r| NQOpenItem {
            question: r
                .get("question")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            answers: r
                .get("answer")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default(),
        })
        .collect();
    fs::write(&path, serde_json::to_vec(&items)?)
        .with_context(|| format!("save NQ-Open cache {}", path.display()))?;
    Ok(items)
}

impl Benchmark for NQOpenBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "nq_open"
    }

    fn display_name(&self) -> &'static str {
        "NQ Open (Natural Questions)"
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
        let items = load_nq_open()?;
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

        let system_prompt = "You are a knowledgeable assistant. Answer the question with a single entity (person, place, organization, etc.) or a short factual phrase.";

        let user_prompt = r"Question: Who is the CEO of Tesla?
Answer: Elon Musk

Question: What is the capital of France?
Answer: Paris

Question: {question}
Answer:";

        let prompt = user_prompt.replace("{question}", &item.question);
        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let response = response.trim();
        let is_correct = item.answers.iter().any(|a| {
            let a = a.trim().to_lowercase();
            response.to_lowercase() == a
        });

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![],
            )
            .with_metadata(Some(serde_json::json!({
                "question": item.question,
                "expected": item.answers,
                "response": response,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(b, "NQ-Open", "accuracy", None, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;
    use std::collections::BTreeMap;

    #[test]
    fn to_report_result_all_pass() {
        let bench = NQOpenBenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "output_tokens": 10, "thinking_tokens": 5},
                {"passed": true, "output_tokens": 20, "thinking_tokens": 0},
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
        let bench = NQOpenBenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "output_tokens": 50},
                {"passed": false, "output_tokens": 30},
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
            ScoreValue::Float(f) => assert!((f - 66.67).abs() < 0.1),
            _ => panic!("expected float"),
        }
        match &result.scores.get("correct").unwrap().value {
            ScoreValue::Integer(n) => assert_eq!(*n, 2),
            _ => panic!("expected integer"),
        }
        match &result.scores.get("output_tokens").unwrap().value {
            ScoreValue::Integer(n) => assert_eq!(*n, 100),
            _ => panic!("expected integer"),
        }
    }

    #[test]
    fn to_report_result_empty() {
        let bench = NQOpenBenchmark::default();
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
    fn to_report_result_with_thinking_tokens() {
        let bench = NQOpenBenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "output_tokens": 10, "thinking_tokens": 100},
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
        match &result.scores.get("thinking_tokens").unwrap().value {
            ScoreValue::Integer(n) => assert_eq!(*n, 100),
            _ => panic!("expected integer"),
        }
    }

    // --- corrupt-cache robustness (H6) ---

    #[test]
    fn corrupt_cache_triggers_redownload_nq_open() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        fs::write(cache_dir.join("NQ-Open.json"), b"truncated \x01\x02 junk").unwrap();

        let mut server = mockito::Server::new();
        let mock = server
            .mock("GET", "/validation.parquet")
            .with_status(200)
            .with_body("not a parquet file")
            .create();
        let url = format!("{}/validation.parquet", server.url());

        // Must not panic: corrupt cache falls through to the download path;
        // the fake body is not a parquet file, so the error surfaces instead.
        let err = load_nq_open_data(&cache_dir, &url).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("NQ-Open"),
            "error should name the dataset: {msg}"
        );
        mock.assert(); // proves the download was attempted (redownload path)
    }

    #[test]
    fn valid_cache_is_loaded_without_download_nq_open() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        let items = vec![NQOpenItem {
            question: "q".into(),
            answers: vec!["a".into()],
        }];
        fs::write(
            cache_dir.join("NQ-Open.json"),
            serde_json::to_vec(&items).unwrap(),
        )
        .unwrap();

        let loaded = load_nq_open_data(&cache_dir, "https://example.invalid/unused").unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].question, "q");
    }
}
