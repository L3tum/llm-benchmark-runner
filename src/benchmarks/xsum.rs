use super::cnn_dailymail::compute_rouge_scores;
#[cfg(test)]
use super::cnn_dailymail::ngrams;
use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{
    BenchmarkCategory, BenchmarkResult, Score, ScoreUnit, TaskResult, to_report_scores_from_result,
};
use crate::token_tracker::TokenTracker;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::sync::Mutex;

/// `XSum` benchmark with ROUGE-based faithfulness proxy.
///
/// NOTE: The `XSum` Faithfulness dataset (`EdinburghNLP/xsum_faithfulness`) provides human-annotated
/// hallucination spans with 3 human judgements per summary. Since accessing it requires a
/// `HuggingFace` token and is currently gated, we use ROUGE overlap with the human-written
/// reference summary as a proxy for faithfulness. A summary that closely matches the faithful
/// reference is likely faithful. The diagnostic message clarifies this approach.
pub struct XSumBenchmark {
    state: Mutex<XSumState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct XSumState {
    items: Vec<XSumItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for XSumBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(XSumState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct XSumItem {
    document: String,
    summary: String,
}

fn load_xsum_dataset() -> Result<Vec<XSumItem>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("xsum");
    let path = cache_dir.join("XSum.json");
    let url = crate::datasets::XSUM.url;

    if path.exists() {
        let content = fs::read_to_string(&path)?;
        return serde_json::from_str(&content).context("parse cached XSum");
    }

    fs::create_dir_all(&cache_dir).context("create xsum cache dir")?;
    println!("  Downloading XSum dataset...");
    let rows = download_parquet_records(url, 3, 60, "llm-benchmark-runner")
        .context("download XSum parquet")?;
    let items: Vec<XSumItem> = rows
        .iter()
        .map(|r| XSumItem {
            document: r
                .get("document")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            summary: r
                .get("summary")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
        })
        .collect();
    fs::write(&path, serde_json::to_vec(&items)?).context("save XSum cache")?;
    Ok(items)
}

impl Benchmark for XSumBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "xsum"
    }

    fn display_name(&self) -> &'static str {
        "XSum (Abstractive Summarisation)"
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
        let items = load_xsum_dataset()?;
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

        let system_prompt = "You are a summarisation expert. Given an article, write a single-sentence summary that captures the main point. Do not include any information not present in the article.";

        let user_prompt = "Article: {article}\nSummary:";
        let prompt = user_prompt.replace("{article}", &item.document);

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let reference = item.summary.trim();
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

        // Standard metrics from typed b.scores
        let mut scores = to_report_scores_from_result(b, "pass_rate", "accuracy", false);
        // ROUGE-1 is the headline metric for XSum, not pass_rate
        if let Some(acc) = scores.get_mut("accuracy") {
            acc.primary = false;
        }

        // ROUGE scores are custom — compute from per-task metadata
        let total = raw
            .get("total_tasks")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(0);
        let (rouge1_total, rouge2_total, rouge_l_total) = {
            let mut r1 = 0.0;
            let mut r2 = 0.0;
            let mut rl = 0.0;
            if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
                for t in per_task {
                    if let Some(metadata) = t.get("metadata").and_then(|v| v.as_object()) {
                        r1 += metadata
                            .get("rouge1")
                            .and_then(serde_json::Value::as_f64)
                            .unwrap_or(0.0);
                        r2 += metadata
                            .get("rouge2")
                            .and_then(serde_json::Value::as_f64)
                            .unwrap_or(0.0);
                        rl += metadata
                            .get("rouge_l")
                            .and_then(serde_json::Value::as_f64)
                            .unwrap_or(0.0);
                    }
                }
            }
            (r1, r2, rl)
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

        scores.insert("total".to_string(), Score::integer(total, ScoreUnit::Count));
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

        Ok(BenchmarkResult {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![crate::reports::model::Diagnostic {
                level: "info".to_string(),
                message: format!(
                    "XSum (Faithfulness Proxy): ROUGE-1 {:.1}%, ROUGE-2 {:.1}%, ROUGE-L {:.1}% — overlap with human-annotated faithful reference",
                    rouge1 * 100.0,
                    rouge2 * 100.0,
                    rouge_l * 100.0
                ),
            }],
            raw: raw.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rouge_identical_scores_one() {
        let (r1, r2, rl) = compute_rouge_scores("hello world", "hello world");
        assert!((r1 - 1.0).abs() < 1e-6);
        assert!((r2 - 1.0).abs() < 1e-6);
        assert!((rl - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rouge_case_insensitive() {
        let (r1, _, _) = compute_rouge_scores("Hello World", "hello world");
        assert!((r1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rouge_completely_different_is_zero() {
        let (r1, _, _) = compute_rouge_scores("the quick brown fox", "zzz yyy xxx");
        assert_eq!(r1, 0.0);
    }

    #[test]
    fn rouge_partial_overlap_between_zero_and_one() {
        let (r1, _, _) = compute_rouge_scores("a b c d", "a b c e");
        assert!(r1 > 0.0 && r1 < 1.0);
    }

    #[test]
    fn ngrams_produces_windows() {
        let toks: Vec<&str> = vec!["a", "b", "c"];
        assert_eq!(ngrams(&toks, 2), vec![vec!["a", "b"], vec!["b", "c"]]);
    }

    #[test]
    fn xsum_primary_score_is_rouge1() {
        // Build a result simulating ROUGE-based tasks (all passed=false)
        let b = BenchmarkResult {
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
        let bm = XSumBenchmark::default();
        let result = bm.to_report_result(&b).unwrap();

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
}
