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

/// CNN/Daily Mail benchmark with ROUGE-based faithfulness proxy.
///
/// NOTE: The `XSum` Faithfulness dataset (`EdinburghNLP/xsum_faithfulness`) provides human-annotated
/// hallucination spans. Since it is gated, we use ROUGE overlap with the human-written highlights
/// as a faithfulness proxy — a summary that closely matches the faithful reference is likely faithful.
pub struct CnnDailyMailBenchmark {
    state: Mutex<CnnDmState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct CnnDmState {
    items: Vec<CnnDmItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for CnnDailyMailBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(CnnDmState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CnnDmItem {
    article: String,
    highlights: String,
}

fn load_cnn_dailymail() -> Result<Vec<CnnDmItem>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("cnn_dailymail");
    load_cnn_dailymail_data(&cache_dir, crate::datasets::CNN_DAILYMAIL.url)
}

/// Load CNN/Daily Mail from the local cache or download it. A corrupt or
/// truncated cache entry (e.g. from an interrupted download) is replaced by a
/// fresh download instead of failing the run.
fn load_cnn_dailymail_data(cache_dir: &Path, url: &str) -> Result<Vec<CnnDmItem>> {
    use anyhow::Context;
    let path = cache_dir.join("cnn_dailymail.json");

    if path.exists() {
        match fs::read_to_string(&path)
            .with_context(|| format!("read cached CNN/DM {}", path.display()))
            .and_then(|content| {
                serde_json::from_str(&content)
                    .with_context(|| format!("parse cached CNN/DM {}", path.display()))
            }) {
            Ok(items) => return Ok(items),
            Err(e) => eprintln!(
                "  Warning: CNN/DM cache corrupt, redownloading ({}: {})",
                path.display(),
                e
            ),
        }
    }

    fs::create_dir_all(cache_dir)
        .with_context(|| format!("create CNN/DM cache dir {}", cache_dir.display()))?;
    println!("  Downloading CNN/Daily Mail dataset...");
    let rows = download_parquet_records(url, 3, 60, "llm-benchmark-runner")
        .with_context(|| format!("download CNN/DM from {url}"))?;
    let items: Vec<CnnDmItem> = rows
        .iter()
        .map(|r| CnnDmItem {
            article: r
                .get("article")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            highlights: r
                .get("highlights")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        })
        .collect();
    fs::write(
        &path,
        serde_json::to_vec(&items).context("serialize CNN/DM")?,
    )
    .with_context(|| format!("save CNN/DM cache {}", path.display()))?;
    Ok(items)
}

impl Benchmark for CnnDailyMailBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "cnn_dailymail"
    }

    fn display_name(&self) -> &'static str {
        "CNN/Daily Mail (Faithfulness Proxy)"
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
        let items = load_cnn_dailymail()?;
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

        let system_prompt = "You are a summarisation expert. Given a news article, write a few-sentence summary (3-5 sentences) that captures the key points. Do not include any information not present in the article.";

        let user_prompt = "Article: {article}\nSummary:";
        let prompt = user_prompt.replace("{article}", &item.article);

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let reference = item.highlights.trim();
        let prediction = response.trim();
        let (r1, r2, r_l) = compute_rouge_scores(reference, prediction);

        Ok(Some(
            TaskResult::new(format!("task-{idx}"), false, r1, vec![]).with_metadata(Some(
                serde_json::json!({
                    "rouge1": r1,
                    "rouge2": r2,
                    "rouge_l": r_l,
                    "reference": reference,
                    "prediction": prediction,
                }),
            )),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let raw = &b.raw;

        // Extract ROUGE averages from raw per-task data
        let (total, rouge1_total, rouge2_total, rouge_l_total) = {
            if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
                let total = per_task.len() as i64;
                let r1: f64 = per_task
                    .iter()
                    .filter_map(|t| t.get("rouge1").and_then(serde_json::Value::as_f64))
                    .sum();
                let r2: f64 = per_task
                    .iter()
                    .filter_map(|t| t.get("rouge2").and_then(serde_json::Value::as_f64))
                    .sum();
                let rl: f64 = per_task
                    .iter()
                    .filter_map(|t| t.get("rouge_l").and_then(serde_json::Value::as_f64))
                    .sum();
                (total, r1, r2, rl)
            } else {
                (
                    raw.get("total")
                        .and_then(serde_json::Value::as_i64)
                        .unwrap_or(0),
                    raw.get("rouge1")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0),
                    raw.get("rouge2")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0),
                    raw.get("rouge_l")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0),
                )
            }
        };

        let rouge1 = if total > 0 {
            rouge1_total / total as f64
        } else {
            0.0
        };
        let rouge2 = if total > 0 {
            rouge2_total / total as f64
        } else {
            0.0
        };
        let rouge_l = if total > 0 {
            rouge_l_total / total as f64
        } else {
            0.0
        };

        // Standard metrics from typed b.scores (accuracy, tokens, etc.)
        let mut scores =
            crate::shared::to_report_scores_from_result(b, "pass_rate", "accuracy", false);
        // ROUGE-1 is the headline metric for CNN/DM, not pass_rate
        if let Some(acc) = scores.get_mut("accuracy") {
            acc.primary = false;
        }

        // Add ROUGE scores and task count on top
        scores.insert(
            "rouge1".to_string(),
            Score::float(rouge1 * 100.0, ScoreUnit::Percent)
                .primary(true)
                .higher_is_better(true),
        );
        scores.insert(
            "rouge2".to_string(),
            Score::float(rouge2 * 100.0, ScoreUnit::Percent),
        );
        scores.insert(
            "rouge_l".to_string(),
            Score::float(rouge_l * 100.0, ScoreUnit::Percent),
        );
        scores.insert("total".to_string(), Score::integer(total, ScoreUnit::Count));

        Ok(BenchmarkResult {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![crate::reports::model::Diagnostic {
                level: "info".to_string(),
                message: format!(
                    "CNN/DM (Faithfulness Proxy): ROUGE-1 {:.1}%, ROUGE-2 {:.1}%, ROUGE-L {:.1}% — overlap with human-annotated faithful highlights",
                    rouge1 * 100.0,
                    rouge2 * 100.0,
                    rouge_l * 100.0
                ),
            }],
            raw: raw.clone(),
        })
    }
}

pub(super) fn compute_rouge_scores(reference: &str, prediction: &str) -> (f64, f64, f64) {
    let ref_lower = reference.to_lowercase();
    let pred_lower = prediction.to_lowercase();
    let ref_tokens: Vec<&str> = ref_lower.split_whitespace().collect();
    let pred_tokens: Vec<&str> = pred_lower.split_whitespace().collect();

    let r1 = compute_rouge_n(&ref_tokens, &pred_tokens, 1);
    let r2 = compute_rouge_n(&ref_tokens, &pred_tokens, 2);
    let r_l = compute_rouge_l(&ref_tokens, &pred_tokens);

    (r1, r2, r_l)
}

fn compute_rouge_n(reference: &[&str], prediction: &[&str], n: usize) -> f64 {
    if reference.is_empty() || prediction.is_empty() {
        return 0.0;
    }

    let ref_ngrams = ngrams(reference, n);
    let pred_ngrams = ngrams(prediction, n);

    let common: usize = ref_ngrams
        .iter()
        .map(|ngram| {
            let mut count = 0;
            for pred_ngram in &pred_ngrams {
                if ngram == pred_ngram {
                    count += 1;
                }
            }
            count
        })
        .sum();

    let precision = common as f64 / pred_ngrams.len() as f64;
    let recall = common as f64 / ref_ngrams.len() as f64;

    if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}

pub(super) fn ngrams<'a>(tokens: &'a [&'a str], n: usize) -> Vec<Vec<&'a str>> {
    if tokens.len() < n {
        return vec![tokens.to_vec()];
    }
    tokens.windows(n).map(<[&str]>::to_vec).collect()
}

fn compute_rouge_l(reference: &[&str], prediction: &[&str]) -> f64 {
    let lcs_len = longest_common_subsequence_len(reference, prediction);
    let precision = lcs_len as f64 / prediction.len() as f64;
    let recall = lcs_len as f64 / reference.len() as f64;

    if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}

fn longest_common_subsequence_len(a: &[&str], b: &[&str]) -> usize {
    let m = a.len();
    let n = b.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];

    for i in 1..=m {
        for j in 1..=n {
            if a[i - 1] == b[j - 1] {
                dp[i][j] = dp[i - 1][j - 1] + 1;
            } else {
                dp[i][j] = dp[i - 1][j].max(dp[i][j - 1]);
            }
        }
    }
    dp[m][n]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;

    // --- ngrams ---

    #[test]
    fn ngrams_single_produces_one_bigram() {
        let tokens = vec!["a", "b"];
        let result = ngrams(&tokens, 1);
        assert_eq!(result, vec![vec!["a"], vec!["b"]]);
    }

    #[test]
    fn ngrams_bigrams() {
        let tokens = vec!["a", "b", "c"];
        let result = ngrams(&tokens, 2);
        assert_eq!(result, vec![vec!["a", "b"], vec!["b", "c"]]);
    }

    #[test]
    fn ngrams_shorter_than_n_returns_all() {
        let tokens = vec!["a"];
        let result = ngrams(&tokens, 3);
        assert_eq!(result, vec![vec!["a"]]);
    }

    // --- longest common subsequence ---

    #[test]
    fn lcs_identical() {
        let a = vec!["a", "b", "c"];
        assert_eq!(longest_common_subsequence_len(&a, &a), 3);
    }

    #[test]
    fn lcs_no_overlap() {
        let a = vec!["a", "b"];
        let b = vec!["x", "y"];
        assert_eq!(longest_common_subsequence_len(&a, &b), 0);
    }

    #[test]
    fn lcs_partial_overlap() {
        let a = vec!["a", "b", "c"];
        let b = vec!["a", "c"];
        assert_eq!(longest_common_subsequence_len(&a, &b), 2);
    }

    #[test]
    fn lcs_empty_sequence() {
        let a: Vec<&str> = vec![];
        let b = vec!["a", "b"];
        assert_eq!(longest_common_subsequence_len(&a, &b), 0);
    }

    // --- compute_rouge_n ---

    #[test]
    fn rouge1_exact_match() {
        let ref_t = vec!["a", "b", "c"];
        let pred_t = vec!["a", "b", "c"];
        assert!((compute_rouge_n(&ref_t, &pred_t, 1) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rouge1_partial_overlap() {
        let ref_t = vec!["a", "b", "c"];
        let pred_t = vec!["a", "x", "c"];
        let r = compute_rouge_n(&ref_t, &pred_t, 1);
        // 2/3 precision, 2/3 recall → F1 = 2/3
        assert!((r - 2.0_f64 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn rouge1_no_overlap() {
        let ref_t = vec!["a", "b"];
        let pred_t = vec!["x", "y"];
        assert!((compute_rouge_n(&ref_t, &pred_t, 1) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn rouge1_empty_ref() {
        let ref_t: Vec<&str> = vec![];
        let pred_t = vec!["a"];
        assert_eq!(compute_rouge_n(&ref_t, &pred_t, 1), 0.0);
    }

    #[test]
    fn rouge2_basic() {
        let ref_t = vec!["a", "b", "c"];
        let pred_t = vec!["a", "b", "c"];
        // bigrams: [a b], [b c] → both match
        assert!((compute_rouge_n(&ref_t, &pred_t, 2) - 1.0).abs() < 1e-6);
    }

    // --- compute_rouge_l ---

    #[test]
    fn rouge_l_identical() {
        let t = vec!["a", "b", "c"];
        assert!((compute_rouge_l(&t, &t) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rouge_l_no_overlap() {
        let a = vec!["a", "b"];
        let b = vec!["x", "y"];
        assert_eq!(compute_rouge_l(&a, &b), 0.0);
    }

    // --- compute_rouge_scores (integration) ---

    #[test]
    fn rouge_scores_exact_match() {
        let (r1, r2, rl) = compute_rouge_scores("the cat sat", "the cat sat");
        assert!((r1 - 1.0).abs() < 1e-6);
        assert!((r2 - 1.0).abs() < 1e-6);
        assert!((rl - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rouge_scores_case_insensitive() {
        let (r1, _, _) = compute_rouge_scores("The Cat Sat", "the cat sat");
        assert!((r1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rouge_scores_no_overlap() {
        let (r1, r2, rl) = compute_rouge_scores("the cat sat", "a dog ran");
        assert!((r1 - 0.0).abs() < 1e-6);
        assert!((r2 - 0.0).abs() < 1e-6);
        assert!((rl - 0.0).abs() < 1e-6);
    }

    // --- to_report_result ---

    #[test]
    fn to_report_result_with_per_task_scores() {
        let bench = CnnDailyMailBenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"rouge1": 0.8, "rouge2": 0.6, "rouge_l": 0.7, "output_tokens": 100},
                {"rouge1": 0.4, "rouge2": 0.2, "rouge_l": 0.3}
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
        let r1 = result.scores.get("rouge1").unwrap();
        // avg rouge1 = (0.8 + 0.4) / 2 * 100 = 60.0
        match &r1.value {
            ScoreValue::Float(f) => assert!((f - 60.0).abs() < 0.1),
            _ => panic!("expected float"),
        }
        let r2 = result.scores.get("rouge2").unwrap();
        match &r2.value {
            ScoreValue::Float(f) => assert!((f - 40.0).abs() < 0.1),
            _ => panic!("expected float"),
        }
        assert!(result.scores.contains_key("total"));
    }

    #[test]
    fn to_report_result_empty_per_task() {
        let bench = CnnDailyMailBenchmark::default();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": []}),
        };
        let result = bench.to_report_result(&input).unwrap();
        match &result.scores.get("rouge1").unwrap().value {
            ScoreValue::Float(f) => assert_eq!(*f, 0.0),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn cnn_dm_primary_score_is_rouge1() {
        let bench = CnnDailyMailBenchmark::default();
        let input = BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(0.0, ScoreUnit::Percent),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": 2,
                "passed_tasks": 0,
                "per_task": [
                    {"task_id": "t1", "passed": false, "metadata": {"rouge1": 0.5, "rouge2": 0.3, "rouge_l": 0.4, "reference": "ref1", "prediction": "pred1"}},
                    {"task_id": "t2", "passed": false, "metadata": {"rouge1": 0.7, "rouge2": 0.5, "rouge_l": 0.6, "reference": "ref2", "prediction": "pred2"}}
                ]
            }),
        };
        let result = bench.to_report_result(&input).unwrap();
        let primaries: Vec<&str> = result
            .scores
            .iter()
            .filter(|(_, s)| s.primary)
            .map(|(k, _)| k.as_str())
            .collect();
        assert_eq!(
            primaries,
            vec!["rouge1"],
            "rouge1 should be the only primary score"
        );
    }

    // --- corrupt-cache robustness (H6) ---

    #[test]
    fn corrupt_cache_triggers_redownload_cnn_dailymail() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        fs::write(
            cache_dir.join("cnn_dailymail.json"),
            b"truncated \x01\x02 junk",
        )
        .unwrap();

        let mut server = mockito::Server::new();
        let mock = server
            .mock("GET", "/test.parquet")
            .with_status(200)
            .with_body("not a parquet file")
            .create();
        let url = format!("{}/test.parquet", server.url());

        // Must not panic: corrupt cache falls through to the download path;
        // the fake body is not a parquet file, so the error surfaces instead.
        let err = load_cnn_dailymail_data(&cache_dir, &url).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("CNN"), "error should name the dataset: {msg}");
        mock.assert(); // proves the download was attempted (redownload path)
    }

    #[test]
    fn valid_cache_is_loaded_without_download_cnn_dailymail() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        let items = vec![CnnDmItem {
            article: "a".into(),
            highlights: "h".into(),
        }];
        fs::write(
            cache_dir.join("cnn_dailymail.json"),
            serde_json::to_vec(&items).unwrap(),
        )
        .unwrap();

        let loaded = load_cnn_dailymail_data(&cache_dir, "https://example.invalid/unused").unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].highlights, "h");
    }
}
