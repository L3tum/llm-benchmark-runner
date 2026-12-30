use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, Score, ScoreUnit, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

pub struct SquadV2Benchmark {
    state: Mutex<SquadV2State>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct SquadV2State {
    items: Vec<SquadV2Item>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for SquadV2Benchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(SquadV2State {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SquadV2Item {
    context: String,
    question: String,
    answers: Option<Vec<SquadV2Answer>>,
    is_impossible: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SquadV2Answer {
    text: String,
}

fn load_squad_v2() -> Result<Vec<SquadV2Item>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("squad_v2");
    load_squad_v2_data(&cache_dir, crate::datasets::SQUAD_V2.url)
}

/// Load `SQuAD` 2.0 from the local cache or download it. A corrupt or truncated
/// cache entry (e.g. from an interrupted download) is replaced by a fresh
/// download instead of failing the run.
fn load_squad_v2_data(cache_dir: &Path, url: &str) -> Result<Vec<SquadV2Item>> {
    use anyhow::Context;
    let path = cache_dir.join("SQuAD2.0.json");

    if path.exists() {
        match fs::read_to_string(&path)
            .with_context(|| format!("read cached SQuAD 2.0 {}", path.display()))
            .and_then(|content| {
                serde_json::from_str(&content)
                    .with_context(|| format!("parse cached SQuAD 2.0 {}", path.display()))
            }) {
            Ok(items) => return Ok(items),
            Err(e) => eprintln!(
                "  Warning: SQuAD 2.0 cache corrupt, redownloading ({}: {})",
                path.display(),
                e
            ),
        }
    }

    fs::create_dir_all(cache_dir)
        .with_context(|| format!("create squad cache dir {}", cache_dir.display()))?;
    println!("  Downloading SQuAD 2.0 dataset...");
    let rows = download_parquet_records(url, 3, 60, "llm-benchmark-runner")
        .with_context(|| format!("download SQuAD 2.0 from {url}"))?;
    let items: Vec<SquadV2Item> = rows
        .iter()
        .map(|r| {
            let answers: Vec<SquadV2Answer> = r
                .get("answers")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .map(|ans| SquadV2Answer {
                            text: ans
                                .get("text")
                                .and_then(|t| t.as_str())
                                .unwrap_or("")
                                .to_string(),
                        })
                        .collect()
                })
                .unwrap_or_default();
            let is_impossible = answers.is_empty();
            SquadV2Item {
                context: r
                    .get("context")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                question: r
                    .get("question")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                answers: Some(answers),
                is_impossible: Some(is_impossible),
            }
        })
        .collect();
    fs::write(&path, serde_json::to_vec(&items)?)
        .with_context(|| format!("save SQuAD 2.0 cache {}", path.display()))?;
    Ok(items)
}

impl Benchmark for SquadV2Benchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "squad_v2"
    }

    fn display_name(&self) -> &'static str {
        "SQuAD 2.0"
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
        let items = load_squad_v2()?;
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

        let system_prompt = "You are a reading comprehension assistant. Answer the question using ONLY the provided context. If the answer cannot be found in the context, respond with 'no answer'.";

        let user_prompt = "Context: {context}\nQuestion: {question}\nAnswer:";
        let prompt = user_prompt
            .replace("{context}", &item.context)
            .replace("{question}", &item.question);

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;
        let response = response.trim();
        let is_unanswerable = item.is_impossible.unwrap_or(false);

        let (is_correct, f1, category) = if is_unanswerable {
            let is_correct = response.to_lowercase().contains("no answer")
                || response.to_lowercase().contains("not answerable")
                || response.to_lowercase().contains("cannot be found");
            (is_correct, 0.0, "unanswerable")
        } else if let Some(ref answers) = item.answers {
            if answers.is_empty() {
                (false, 0.0, "answerable")
            } else {
                let response_lower = response.trim().to_lowercase();
                let best_em = answers
                    .iter()
                    .any(|a| a.text.trim().to_lowercase() == response_lower);

                let best_f1 = answers
                    .iter()
                    .map(|a| compute_f1(&a.text, response))
                    .fold(0.0f64, f64::max);
                (best_em, best_f1, "answerable")
            }
        } else {
            (false, 0.0, "answerable")
        };

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                f1 * 100.0,
                vec![category.to_string()],
            )
            .with_metadata(Some(serde_json::json!({
                "is_unanswerable": is_unanswerable,
                "response": response,
                "f1": f1,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let raw = &b.raw;

        let (
            total,
            em_correct,
            f1_total,
            unanswerable_total,
            unanswerable_correct,
            output_tokens,
            thinking_tokens,
        ) = {
            if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
                let total = per_task.len() as i64;
                let em_correct = per_task
                    .iter()
                    .filter(|t| {
                        t.get("passed")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false)
                            && t.get("categories")
                                .and_then(|v| v.as_array())
                                .and_then(|arr| arr.first())
                                .and_then(|v| v.as_str())
                                .is_none_or(|s| s != "unanswerable")
                    })
                    .count() as i64;
                let f1_total: f64 = per_task
                    .iter()
                    .filter(|t| {
                        t.get("categories")
                            .and_then(|v| v.as_array())
                            .and_then(|arr| arr.first())
                            .and_then(|v| v.as_str())
                            .is_none_or(|s| s != "unanswerable")
                    })
                    .filter_map(|t| t.get("score").and_then(serde_json::Value::as_f64))
                    .sum();
                let unanswerable_tasks: Vec<_> = per_task
                    .iter()
                    .filter(|t| {
                        t.get("categories")
                            .and_then(|v| v.as_array())
                            .and_then(|arr| arr.first())
                            .and_then(|v| v.as_str())
                            .is_some_and(|s| s == "unanswerable")
                    })
                    .collect();
                let unanswerable_total = unanswerable_tasks.len() as i64;
                let unanswerable_correct = unanswerable_tasks
                    .iter()
                    .filter(|t| {
                        t.get("passed")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false)
                    })
                    .count() as i64;
                let out: i64 = per_task
                    .iter()
                    .filter_map(|t| t.get("output_tokens").and_then(serde_json::Value::as_i64))
                    .sum();
                let think: i64 = per_task
                    .iter()
                    .filter_map(|t| t.get("thinking_tokens").and_then(serde_json::Value::as_i64))
                    .sum();
                (
                    total,
                    em_correct,
                    f1_total,
                    unanswerable_total,
                    unanswerable_correct,
                    out,
                    think,
                )
            } else {
                (
                    raw.get("total")
                        .and_then(serde_json::Value::as_i64)
                        .unwrap_or(0),
                    raw.get("exact_match_correct")
                        .and_then(serde_json::Value::as_i64)
                        .unwrap_or(0),
                    raw.get("f1")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0),
                    raw.get("unanswerable_total")
                        .and_then(serde_json::Value::as_i64)
                        .unwrap_or(0),
                    raw.get("unanswerable_correct")
                        .and_then(serde_json::Value::as_i64)
                        .unwrap_or(0),
                    raw.get("output_tokens")
                        .and_then(serde_json::Value::as_i64)
                        .unwrap_or(0),
                    raw.get("thinking_tokens")
                        .and_then(serde_json::Value::as_i64)
                        .unwrap_or(0),
                )
            }
        };

        let answerable_total = total.saturating_sub(unanswerable_total);
        let em_score = if answerable_total > 0 {
            em_correct as f64 / answerable_total as f64
        } else {
            0.0
        };
        let f1_score = if answerable_total > 0 {
            f1_total / answerable_total as f64
        } else {
            0.0
        };

        let mut scores = BTreeMap::new();
        scores.insert(
            "exact_match".to_string(),
            Score::float(em_score * 100.0, ScoreUnit::Percent)
                .primary(true)
                .higher_is_better(true),
        );
        scores.insert(
            "f1".to_string(),
            Score::float(f1_score * 100.0, ScoreUnit::Percent),
        );
        scores.insert(
            "unanswerable_accuracy".to_string(),
            Score::float(
                if unanswerable_total > 0 {
                    unanswerable_correct as f64 / unanswerable_total as f64 * 100.0
                } else {
                    0.0
                },
                ScoreUnit::Percent,
            ),
        );
        scores.insert("total".to_string(), Score::integer(total, ScoreUnit::Count));
        if output_tokens > 0 {
            scores.insert(
                "output_tokens".to_string(),
                Score::integer(output_tokens, ScoreUnit::Tokens),
            );
        }
        if thinking_tokens > 0 {
            scores.insert(
                "thinking_tokens".to_string(),
                Score::integer(thinking_tokens, ScoreUnit::Tokens),
            );
        }

        Ok(BenchmarkResult {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![crate::reports::model::Diagnostic {
                level: "info".to_string(),
                message: format!(
                    "SQuAD 2.0: EM {:.1}%, F1 {:.1}% (answerable), unanswerable accuracy {:.1}% ({}/{})",
                    em_score * 100.0,
                    f1_score * 100.0,
                    unanswerable_correct as f64 / unanswerable_total.max(1) as f64 * 100.0,
                    unanswerable_correct,
                    unanswerable_total
                ),
            }],
            raw: raw.clone(),
        })
    }
}

fn compute_f1(reference: &str, response: &str) -> f64 {
    let ref_lower = reference.to_lowercase();
    let resp_lower = response.to_lowercase();
    let reference_tokens: Vec<&str> = ref_lower.split_whitespace().collect();
    let response_tokens: Vec<&str> = resp_lower.split_whitespace().collect();

    // Multiset intersection (sum of min(ref_freq, resp_freq) per distinct
    // token), matching the official SQuAD F1. The previous per-occurrence
    // counting (`ref_tokens.filter(|r| resp.contains(r))`) let precision
    // exceed 1.0 when the reference repeated a token the response mentioned
    // once (e.g. ref "a a a" vs resp "a" gave F1 = 1.5).
    let mut ref_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for t in &reference_tokens {
        *ref_counts.entry(t).or_insert(0) += 1;
    }
    let mut resp_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for t in &response_tokens {
        *resp_counts.entry(t).or_insert(0) += 1;
    }
    let intersection: usize = ref_counts
        .iter()
        .map(|(t, rc)| (*rc).min(resp_counts.get(*t).copied().unwrap_or(0)))
        .sum();

    let precision = if response_tokens.is_empty() {
        0.0
    } else {
        intersection as f64 / response_tokens.len() as f64
    };
    let recall = if reference_tokens.is_empty() {
        0.0
    } else {
        intersection as f64 / reference_tokens.len() as f64
    };

    if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;

    // --- compute_f1 ---

    #[test]
    fn f1_exact_match() {
        assert!((compute_f1("the cat sat", "the cat sat") - 1.0).abs() < 1e-6);
    }

    #[test]
    fn f1_case_insensitive() {
        assert!((compute_f1("The Cat Sat", "the cat sat") - 1.0).abs() < 1e-6);
    }

    #[test]
    fn f1_no_overlap() {
        assert!((compute_f1("the cat sat", "a dog ran") - 0.0).abs() < 1e-6);
    }

    #[test]
    fn f1_partial_overlap() {
        // "the cat" / "the dog" → intersection = 1, precision = 1/2, recall = 1/2 → F1 = 0.5
        let f = compute_f1("the cat", "the dog");
        assert!((f - 0.5).abs() < 1e-6);
    }

    #[test]
    fn f1_empty_response() {
        assert!((compute_f1("the cat", "") - 0.0).abs() < 1e-6);
    }

    #[test]
    fn f1_empty_reference() {
        assert!((compute_f1("", "the cat") - 0.0).abs() < 1e-6);
    }

    #[test]
    fn f1_never_exceeds_one_with_repeated_reference_tokens() {
        // Regression: the old per-occurrence counting gave F1 = 1.5 for
        // ref "a a a" vs resp "a" (precision 3/1, recall 3/3). With multiset
        // intersection, precision = 1/1 and recall = 1/3 → F1 = 0.5, and F1
        // is always ≤ 1.0.
        let f = compute_f1("a a a", "a");
        assert!(f <= 1.0, "F1 must never exceed 1.0, got {f}");
        assert!((f - 0.5).abs() < 1e-6, "expected F1 0.5, got {f}");

        // Symmetric: response repeats a token the reference mentions once.
        let f2 = compute_f1("a", "a a a");
        assert!(f2 <= 1.0, "F1 must never exceed 1.0, got {f2}");
        assert!((f2 - 0.5).abs() < 1e-6, "expected F1 0.5, got {f2}");

        // Fully overlapping with equal multiplicities is still a perfect match.
        assert!((compute_f1("a a b", "a a b") - 1.0).abs() < 1e-6);
    }

    // --- to_report_result ---

    #[test]
    fn to_report_result_answerable_only() {
        let bench = SquadV2Benchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "score": 0.8, "categories": ["answerable"]},
                {"passed": false, "score": 0.4, "categories": ["answerable"]},
                {"passed": true, "score": 0.9, "categories": ["answerable"]}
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
        // EM: 2/3, F1 avg: (80+40+90)/3 = 70.0
        let em = result.scores.get("exact_match").unwrap();
        match &em.value {
            ScoreValue::Float(f) => assert!((f - 66.67).abs() < 0.1),
            _ => panic!("expected float"),
        }
        let f1 = result.scores.get("f1").unwrap();
        match &f1.value {
            ScoreValue::Float(f) => assert!((f - 70.0).abs() < 0.1),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn to_report_result_unanswerable_tracking() {
        let bench = SquadV2Benchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "score": 50.0, "categories": ["answerable"]},
                {"passed": true, "score": 0.0, "categories": ["unanswerable"]},
                {"passed": false, "score": 0.0, "categories": ["unanswerable"]}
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
        // unanswerable accuracy = 1/2 = 50.0%
        let ua = result.scores.get("unanswerable_accuracy").unwrap();
        match &ua.value {
            ScoreValue::Float(f) => assert!((f - 50.0).abs() < 0.1),
            _ => panic!("expected float"),
        }
        // EM only over answerable: 1/1 = 100%
        let em = result.scores.get("exact_match").unwrap();
        match &em.value {
            ScoreValue::Float(f) => assert!((f - 100.0).abs() < 0.1),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn to_report_result_empty_per_task() {
        let bench = SquadV2Benchmark::default();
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

    // --- corrupt-cache robustness (H6) ---

    #[test]
    fn corrupt_cache_triggers_redownload_squad_v2() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        fs::write(cache_dir.join("SQuAD2.0.json"), b"truncated \x01\x02 junk").unwrap();

        let mut server = mockito::Server::new();
        let mock = server
            .mock("GET", "/validation.parquet")
            .with_status(200)
            .with_body("not a parquet file")
            .create();
        let url = format!("{}/validation.parquet", server.url());

        // Must not panic: corrupt cache falls through to the download path;
        // the fake body is not a parquet file, so the error surfaces instead.
        let err = load_squad_v2_data(&cache_dir, &url).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("SQuAD 2.0"),
            "error should name the dataset: {msg}"
        );
        mock.assert(); // proves the download was attempted (redownload path)
    }

    #[test]
    fn valid_cache_is_loaded_without_download_squad_v2() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        let items = vec![SquadV2Item {
            context: "ctx".into(),
            question: "q".into(),
            answers: Some(vec![SquadV2Answer { text: "a".into() }]),
            is_impossible: Some(false),
        }];
        fs::write(
            cache_dir.join("SQuAD2.0.json"),
            serde_json::to_vec(&items).unwrap(),
        )
        .unwrap();

        let loaded = load_squad_v2_data(&cache_dir, "https://example.invalid/unused").unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].question, "q");
    }
}
