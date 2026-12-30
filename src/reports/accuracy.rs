//! Report-funneling helpers: build accuracy reports and convert typed scores
//! into the report-facing format.
//!
//! Moved from `shared.rs` (P6.1) to keep `shared.rs` focused on core types
//! (`BenchmarkResult`, `TaskResult`, Score, etc.) and process management.

use crate::shared::{BenchmarkResult, BreakdownTable, Diagnostic, Score, ScoreUnit, ScoreValue};
use anyhow::Result;
use std::collections::BTreeMap;

/// Standard score key names used by `to_report_result` helpers.
pub mod report_result_keys {
    pub const TOTAL: &str = "total";
    pub const CORRECT: &str = "correct";
    pub const OUTPUT_TOKENS: &str = "output_tokens";
    pub const THINKING_TOKENS: &str = "thinking_tokens";
}

/// Build a `BenchmarkResult` suitable for `to_report_result()` output,
/// reading from the typed `b.scores` instead of re-extracting from `b.raw`.
///
/// This is the canonical path: `from_task_results()` already computed
/// `pass_rate`, `output_tokens`, `thinking_tokens`, and `tool_call_*` scores.
/// This helper re-packages them with the primary metric renamed to the
/// benchmark's preferred name (e.g., "accuracy", "pass@1").
///
/// # Arguments
/// * `b` - The `BenchmarkResult` from the runner (with typed scores)
/// * `primary_score_key` - The key in `b.scores` to use as primary (e.g., "`pass_rate`")
/// * `primary_score_name` - The name to give the primary score in the output (e.g., "accuracy")
/// * `include_total_correct` - If true, also emit "total" and "correct" integer scores
///   derived from raw data (for benchmarks that expect these)
///
/// Returns a new `BenchmarkResult` with the renamed primary score and token scores.
#[must_use]
pub fn to_report_scores_from_result(
    b: &BenchmarkResult,
    primary_score_key: &str,
    primary_score_name: &str,
    include_total_correct: bool,
) -> BTreeMap<String, Score> {
    let mut scores = BTreeMap::new();

    // Primary score: rename pass_rate → accuracy (or whatever the benchmark prefers)
    if let Some(primary) = b.scores.get(primary_score_key) {
        let mut s = primary.clone();
        s.primary = true;
        scores.insert(primary_score_name.to_string(), s);
    }

    // Token counts
    for key in &[
        report_result_keys::OUTPUT_TOKENS,
        report_result_keys::THINKING_TOKENS,
    ] {
        if let Some(s) = b.scores.get(*key) {
            scores.insert((*key).to_string(), s.clone());
        }
    }

    // Tool call scores (if present)
    for key in &[
        "tool_call_success",
        "tool_calls_total",
        "tool_calls_valid",
        "tool_calls_invalid",
    ] {
        if let Some(s) = b.scores.get(*key) {
            scores.insert((*key).to_string(), s.clone());
        }
    }

    // Total/correct scores derived from raw data (for backward compat with build_accuracy_result callers)
    if include_total_correct {
        let total = b
            .raw
            .get("total_tasks")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(0);
        let correct = b
            .raw
            .get("passed_tasks")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(0);
        scores.insert(
            report_result_keys::TOTAL.to_string(),
            Score::integer(total, ScoreUnit::Count),
        );
        scores.insert(
            report_result_keys::CORRECT.to_string(),
            Score::integer(correct, ScoreUnit::Count).higher_is_better(true),
        );
    }

    scores
}

// ─── Accuracy report builder ──────────────────────────────────────────────────

/// Build a benchmark result with overall accuracy/pass@1 and optional per-category breakdown.
///
/// Reads aggregated scores from the typed `b.scores` path (`pass_rate`, `output_tokens`,
/// `thinking_tokens`) which was already computed by `from_task_results()`. Only uses
/// `b.raw.per_task` for per-category breakdown data when requested.
///
/// This function replaces the former `utils::build_accuracy_result()` (no breakdowns)
/// and `reports::report_helpers::build_accuracy_report()` (with breakdowns).
pub fn build_accuracy_report(
    b: &BenchmarkResult,
    label: &str,
    primary_score_name: &str,
    breakdown_info: Option<(&str, &str)>,
    count_key_name: Option<&str>,
) -> Result<BenchmarkResult> {
    // Read from typed scores (source of truth)
    let (pass_rate, total, correct, output_tokens, thinking_tokens) =
        if let Some(pr) = b.scores.get("pass_rate") {
            let pass_rate = match &pr.value {
                ScoreValue::Float(f) => *f,
                _ => 0.0,
            };
            // Total/correct from raw (these aren't in typed scores, but raw has them from from_task_results)
            let total = b
                .raw
                .get("total_tasks")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(0);
            let correct = b
                .raw
                .get("passed_tasks")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(0);
            // Token counts from typed scores
            let output_tokens = b
                .scores
                .get("output_tokens")
                .and_then(|s| match &s.value {
                    ScoreValue::Integer(i) => Some(*i),
                    _ => None,
                })
                .unwrap_or(0);
            let thinking_tokens = b
                .scores
                .get("thinking_tokens")
                .and_then(|s| match &s.value {
                    ScoreValue::Integer(i) => Some(*i),
                    _ => None,
                })
                .unwrap_or(0);
            (pass_rate, total, correct, output_tokens, thinking_tokens)
        } else {
            // Fallback: compute from raw per_task (for legacy/test data that doesn't have typed scores)
            if let Some(per_task) = b.raw.get("per_task").and_then(|v| v.as_array()) {
                let total = per_task.len() as i64;
                let correct = per_task
                    .iter()
                    .filter(|t| {
                        t.get("passed")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false)
                    })
                    .count() as i64;
                let pass_rate = if total > 0 {
                    correct as f64 / total as f64 * 100.0
                } else {
                    0.0
                };
                let output_tokens: i64 = per_task
                    .iter()
                    .filter_map(|t| t.get("output_tokens").and_then(serde_json::Value::as_i64))
                    .sum();
                let thinking_tokens: i64 = per_task
                    .iter()
                    .filter_map(|t| t.get("thinking_tokens").and_then(serde_json::Value::as_i64))
                    .sum();
                (pass_rate, total, correct, output_tokens, thinking_tokens)
            } else {
                let total = b
                    .raw
                    .get("total_tasks")
                    .and_then(serde_json::Value::as_i64)
                    .unwrap_or(0);
                let correct = b
                    .raw
                    .get("passed_tasks")
                    .and_then(serde_json::Value::as_i64)
                    .unwrap_or(0);
                let output_tokens = b
                    .raw
                    .get("output_tokens")
                    .and_then(serde_json::Value::as_i64)
                    .unwrap_or(0);
                let thinking_tokens = b
                    .raw
                    .get("thinking_tokens")
                    .and_then(serde_json::Value::as_i64)
                    .unwrap_or(0);
                let pass_rate = if total > 0 {
                    correct as f64 / total as f64 * 100.0
                } else {
                    0.0
                };
                (pass_rate, total, correct, output_tokens, thinking_tokens)
            }
        };

    let mut scores = BTreeMap::new();
    scores.insert(
        primary_score_name.to_string(),
        Score::float(pass_rate, ScoreUnit::Percent)
            .primary(true)
            .higher_is_better(true),
    );
    scores.insert("total".to_string(), Score::integer(total, ScoreUnit::Count));
    scores.insert(
        count_key_name.unwrap_or("correct").to_string(),
        Score::integer(correct, ScoreUnit::Count).higher_is_better(true),
    );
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

    // Per-category breakdown (only if requested)
    let mut breakdowns = BTreeMap::new();
    if let Some((breakdown_category, breakdown_title)) = breakdown_info
        && let Some(per_task) = b.raw.get("per_task").and_then(|v| v.as_array())
    {
        let mut cat_counts: BTreeMap<String, (i64, i64)> = BTreeMap::new();

        for task in per_task {
            let category = task
                .get("categories")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            let passed = task
                .get("passed")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);

            let (p, t) = cat_counts.entry(category).or_insert((0, 0));
            *t += 1;
            if passed {
                *p += 1;
            }
        }

        if !cat_counts.is_empty() {
            let mut rows = BTreeMap::new();
            for (category, (passed, total_cat)) in &cat_counts {
                let rate = if *total_cat > 0 {
                    *passed as f64 / *total_cat as f64 * 100.0
                } else {
                    0.0
                };
                rows.insert(
                    category.clone(),
                    BTreeMap::from([
                        (
                            primary_score_name.to_string(),
                            Score::float(rate, ScoreUnit::Percent).display(format!("{rate:.1}%")),
                        ),
                        (
                            "instances".to_string(),
                            Score::integer(*total_cat, ScoreUnit::Count)
                                .display(format!("{passed}/{total_cat}")),
                        ),
                    ]),
                );
            }
            breakdowns.insert(
                breakdown_category.to_string(),
                BreakdownTable {
                    title: breakdown_title.to_string(),
                    rows,
                },
            );
        }
    }

    let mut diagnostics = b.diagnostics.clone();
    diagnostics.push(Diagnostic {
        level: "info".to_string(),
        message: format!("{label}: {correct} correct out of {total} ({pass_rate:.1}%)"),
    });

    Ok(BenchmarkResult {
        scores,
        breakdowns,
        error_classification: b.error_classification.clone(),
        artifacts: b.artifacts.clone(),
        diagnostics,
        raw: b.raw.clone(),
    })
}

#[cfg(test)]
mod build_accuracy_report_tests {
    use super::*;

    fn make_raw_result_with_scores(
        tasks: Vec<(&str, bool, Option<&str>)>,
        pass_rate: f64,
    ) -> BenchmarkResult {
        let per_task_json: Vec<serde_json::Value> = tasks
            .iter()
            .map(|(id, passed, cat)| {
                serde_json::json!({
                    "task_id": id,
                    "passed": passed,
                    "categories": cat.map(|c| vec![c]).unwrap_or_default(),
                })
            })
            .collect();

        BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(pass_rate, ScoreUnit::Percent),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": tasks.len() as i64,
                "passed_tasks": tasks.iter().filter(|(_, p, _)| *p).count() as i64,
                "per_task": per_task_json,
            }),
        }
    }

    #[test]
    fn build_accuracy_report_with_breakdown() {
        let b = make_raw_result_with_scores(
            vec![
                ("t1", true, Some("easy")),
                ("t2", false, Some("easy")),
                ("t3", true, Some("hard")),
                ("t4", true, Some("hard")),
            ],
            75.0,
        );

        let result = build_accuracy_report(
            &b,
            "Test",
            "accuracy",
            Some(("By Category", "By Category")),
            None,
        )
        .unwrap();

        assert_eq!(
            result.scores.get("accuracy").unwrap().value,
            ScoreValue::Float(75.0)
        );
        assert_eq!(
            result.scores.get("total").unwrap().value,
            ScoreValue::Integer(4)
        );
        assert_eq!(
            result.scores.get("correct").unwrap().value,
            ScoreValue::Integer(3)
        );

        let breakdown = result.breakdowns.get("By Category").unwrap();
        assert_eq!(breakdown.title, "By Category");
        assert!(breakdown.rows.contains_key("easy"));
        assert!(breakdown.rows.contains_key("hard"));
    }

    #[test]
    fn build_accuracy_report_no_breakdown() {
        let b = make_raw_result_with_scores(
            vec![
                ("t1", true, Some("easy")),
                ("t2", false, Some("easy")),
                ("t3", true, Some("hard")),
            ],
            66.67,
        );

        let result = build_accuracy_report(&b, "Reverse", "accuracy", None, None).unwrap();

        assert_eq!(
            result.scores.get("accuracy").unwrap().value,
            ScoreValue::Float(66.67)
        );
        assert!(
            result.breakdowns.is_empty(),
            "should have no breakdowns when category is None"
        );
    }

    #[test]
    fn build_accuracy_report_with_custom_count_key() {
        let b = make_raw_result_with_scores(
            vec![
                ("t1", true, Some("py")),
                ("t2", true, Some("py")),
                ("t3", false, Some("java")),
            ],
            66.67,
        );

        let result = build_accuracy_report(
            &b,
            "Coding",
            "pass@1",
            Some(("By Language", "Pass@1 by Language")),
            Some("passed"),
        )
        .unwrap();

        assert_eq!(
            result.scores.get("pass@1").unwrap().value,
            ScoreValue::Float(66.67)
        );
        assert!(result.scores.contains_key("passed"));
    }

    #[test]
    fn build_accuracy_report_fallback_no_per_task() {
        let b = BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(70.0, ScoreUnit::Percent),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": 10,
                "passed_tasks": 7,
            }),
        };

        let result = build_accuracy_report(&b, "Simple", "pass@1", None, None).unwrap();

        assert_eq!(
            result.scores.get("pass@1").unwrap().value,
            ScoreValue::Float(70.0)
        );
        assert_eq!(
            result.scores.get("total").unwrap().value,
            ScoreValue::Integer(10)
        );
        assert!(result.breakdowns.is_empty());
    }

    #[test]
    fn build_accuracy_report_empty() {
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
                "total_tasks": 0,
                "passed_tasks": 0,
                "per_task": [],
            }),
        };

        let result = build_accuracy_report(&b, "Empty", "accuracy", None, None).unwrap();

        assert_eq!(
            result.scores.get("accuracy").unwrap().value,
            ScoreValue::Float(0.0)
        );
    }

    #[test]
    fn build_accuracy_report_missing_passed_key() {
        let b = BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(50.0, ScoreUnit::Percent),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": 2,
                "passed_tasks": 1,
                "per_task": [
                    {"output_tokens": 100},
                    {"passed": true, "output_tokens": 50}
                ]
            }),
        };
        let result = build_accuracy_report(&b, "Test", "score", None, None).unwrap();
        assert_eq!(
            result.scores.get("total").unwrap().value,
            ScoreValue::Integer(2)
        );
        assert_eq!(
            result.scores.get("correct").unwrap().value,
            ScoreValue::Integer(1)
        );
    }

    #[test]
    fn build_accuracy_report_diagnostic_message() {
        let b = make_raw_result_with_scores(
            vec![("t1", true, None), ("t2", true, None), ("t3", false, None)],
            66.67,
        );

        let result = build_accuracy_report(&b, "Reverse", "accuracy", None, None).unwrap();
        assert_eq!(
            result.diagnostics[0].message,
            "Reverse: 2 correct out of 3 (66.7%)"
        );
    }
}

#[cfg(test)]
mod to_report_scores_tests {
    use super::*;

    fn make_result_with_pass_rate(rate: f64) -> BenchmarkResult {
        BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(rate, ScoreUnit::Percent),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({}),
        }
    }

    #[test]
    fn to_report_scores_renames_primary() {
        let b = make_result_with_pass_rate(85.0);
        let scores = to_report_scores_from_result(&b, "pass_rate", "accuracy", false);
        assert!(scores.contains_key("accuracy"));
        assert!(scores["accuracy"].primary);
        assert!(!scores.contains_key("pass_rate"));
    }

    #[test]
    fn to_report_scores_includes_tokens() {
        let mut b = make_result_with_pass_rate(50.0);
        b.scores.insert(
            "output_tokens".to_string(),
            Score::integer(100, ScoreUnit::Tokens),
        );
        b.scores.insert(
            "thinking_tokens".to_string(),
            Score::integer(200, ScoreUnit::Tokens),
        );
        let scores = to_report_scores_from_result(&b, "pass_rate", "accuracy", false);
        assert!(scores.contains_key("output_tokens"));
        assert!(scores.contains_key("thinking_tokens"));
    }

    #[test]
    fn to_report_scores_include_total_correct() {
        let mut b = make_result_with_pass_rate(50.0);
        b.raw = serde_json::json!({"total_tasks": 10, "passed_tasks": 5});
        let scores = to_report_scores_from_result(&b, "pass_rate", "accuracy", true);
        assert!(scores.contains_key("total"));
        assert!(scores.contains_key("correct"));
    }

    #[test]
    fn to_report_scores_no_primary_if_missing() {
        let b = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({}),
        };
        let scores = to_report_scores_from_result(&b, "pass_rate", "accuracy", false);
        assert!(!scores.contains_key("accuracy"));
    }
}
