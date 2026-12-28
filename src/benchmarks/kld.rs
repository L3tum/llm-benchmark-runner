use crate::benchmarks::Benchmark;
use crate::benchmarks::mmlu_pro::MmluProBenchmark;
use crate::client::LogprobEntry;
use crate::config::Model;
use crate::shared::{
    BenchmarkCategory, BenchmarkResult, BreakdownTable, Diagnostic, Score, ScoreUnit, TaskResult,
    TestAggregate,
};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::sync::Mutex;

/// Filter a KLD `BenchmarkResult` so its breakdown/raw only contain pairs and
/// per-model scores relevant to a comparison. Moved here from `report.rs` so the
/// generic comparison-report filter stays benchmark-agnostic.
pub fn filter_kld_by_models(
    result: &BenchmarkResult,
    model_names: &HashSet<&str>,
) -> BenchmarkResult {
    let mut filtered = result.clone();
    if let Some(breakdown) = filtered.breakdowns.get_mut("pairwise_kld") {
        // Filter pairwise rows to only include pairs where both models are in the comparison.
        let filtered_rows = breakdown
            .rows
            .iter()
            .filter(|(key, _)| {
                // Pair keys are formatted "{a}_vs_{b}"; split on the full
                // "_vs_" delimiter so model names containing underscores are
                // parsed correctly (model_a_vs_model_b must yield a/b, not a
                // truncated at the first underscore).
                if let Some((a, b)) = key.split_once("_vs_") {
                    model_names.contains(a) && model_names.contains(b)
                } else {
                    false
                }
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        breakdown.rows = filtered_rows;
        // Also filter avg_kld_to_others from the raw field.
        if let Some(raw_obj) = result.raw.as_object() {
            let filtered_avg = raw_obj
                .get("avg_kld_to_others")
                .and_then(|v| v.as_object())
                .map(|avg| {
                    avg.iter()
                        .filter(|(name, _)| model_names.contains(name.as_str()))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect::<serde_json::Map<_, _>>()
                });
            if let Some(filtered_avg) = filtered_avg {
                filtered.raw["avg_kld_to_others"] = serde_json::Value::Object(filtered_avg);
            }
        }
    }
    filtered
}

fn load_prompts_from_file(path: &str, num_prompts: usize) -> Result<Vec<String>> {
    let content = fs::read_to_string(path)?;
    // Try JSON array first
    if let Ok(strings) = serde_json::from_str::<Vec<String>>(&content) {
        Ok(strings.into_iter().take(num_prompts).collect())
    } else {
        // Fallback: newline-separated text, skip empty lines
        let prompts: Vec<String> = content
            .lines()
            .filter(|line| !line.trim().is_empty())
            .take(num_prompts)
            .map(|s| s.to_string())
            .collect();
        Ok(prompts)
    }
}

pub struct KldBenchmark {
    state: Mutex<KldState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct KldState {
    prompts: Vec<String>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for KldBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(KldState {
                prompts: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

fn compute_kl_from_logprobs(logprobs_a: &[LogprobEntry], logprobs_b: &[LogprobEntry]) -> f64 {
    if logprobs_a.is_empty() || logprobs_b.is_empty() {
        return f64::INFINITY;
    }

    // Convert to probability distributions over common tokens
    fn logprobs_to_dist(lp: &[LogprobEntry]) -> HashMap<&str, f64> {
        let mut dist: HashMap<&str, f64> = HashMap::new();
        let max_logprob = lp
            .iter()
            .map(|e| e.logprob)
            .fold(f64::NEG_INFINITY, f64::max);
        for entry in lp {
            let exp = (entry.logprob - max_logprob).exp();
            if exp > 0.0 {
                dist.insert(&entry.token, exp);
            }
        }
        let total: f64 = dist.values().sum();
        if total == 0.0 || total.is_nan() {
            return HashMap::new();
        }
        for val in dist.values_mut() {
            let normalized = *val / total;
            // Epsilon floor to prevent NaN from subsequent division-by-zero
            *val = normalized.max(f64::EPSILON);
        }
        dist
    }

    let dist_a = logprobs_to_dist(logprobs_a);
    let dist_b = logprobs_to_dist(logprobs_b);

    let mut kl = 0.0;
    for (&token, p) in &dist_a {
        let q = *dist_b.get(token).unwrap_or(&0.0);
        let p = *p;
        if p > 0.0 {
            if q > 0.0 {
                kl += p * (p / q).ln();
            } else {
                return f64::INFINITY;
            }
        }
    }
    kl
}

impl Benchmark for KldBenchmark {
    fn name(&self) -> &str {
        super::BENCHMARK_KLD
    }

    fn display_name(&self) -> &'static str {
        "KLD"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Similarity
    }

    fn supports_task_resume(&self) -> bool {
        true
    }

    fn load_completed_ids(&self, ids: &std::collections::HashSet<String>) -> usize {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let matched = ids.iter().filter(|id| {
            id.strip_prefix("task-")
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n < state.prompts.len())
        }).count();
        state.completed_ids = ids.clone();
        matched
    }

    fn max_parallel(&self) -> usize {
        usize::MAX
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        // KLD per-model result: show execution statistics only.
        // The actual KLD scores are in the pairwise/aggregate table (build_kld_entries).
        let mut scores = BTreeMap::new();

        // num_prompts_evaluated as primary (matches old code)
        let num_prompts = b
            .raw
            .get("num_prompts")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        scores.insert(
            "num_prompts_evaluated".to_string(),
            Score::integer(num_prompts, ScoreUnit::Count).primary(true),
        );

        // Token counts from typed scores
        for key in &["output_tokens", "thinking_tokens"] {
            if let Some(s) = b.scores.get(*key) {
                scores.insert((*key).to_string(), s.clone());
            }
        }

        let diagnostics = vec![Diagnostic {
            level: "info".to_string(),
            message: "KLD score (similarity to other models) is shown in the aggregate/pairwise \
                      table. This per-model result only shows execution statistics."
                .to_string(),
        }];

        Ok(BenchmarkResult {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics,
            raw: b.raw.clone(),
        })
    }

    fn to_report_aggregate(&self, b: &BenchmarkResult) -> Result<Option<TestAggregate>> {
        let raw = &b.raw;

        // Extract pairwise KLD scores
        if let Some(pairwise) = raw.get("pairwise").and_then(|v| v.as_object()) {
            let mut rows = BTreeMap::new();
            for (pair_key, pair_data) in pairwise {
                if let Some(avg_kld) = pair_data.get("avg_kld").and_then(|v| v.as_f64()) {
                    let num_prompts = pair_data
                        .get("num_prompts_evaluated")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0);
                    let mut row_scores = BTreeMap::new();
                    row_scores.insert("avg_kld".to_string(), Score::float(avg_kld, ScoreUnit::Kld));
                    row_scores.insert(
                        "num_prompts_evaluated".to_string(),
                        Score::integer(num_prompts, ScoreUnit::Count),
                    );
                    rows.insert(pair_key.clone(), row_scores);
                }
            }
            if !rows.is_empty() {
                return Ok(Some(TestAggregate {
                    scores: BTreeMap::new(),
                    breakdowns: BTreeMap::from([(
                        "pairwise_kld".to_string(),
                        BreakdownTable {
                            title: "Pairwise KLD".to_string(),
                            rows,
                        },
                    )]),
                    raw: raw.clone(),
                }));
            }
        }

        Ok(None)
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let num_prompts: usize = config
            .get("num_prompts")
            .and_then(|v| v.as_i64())
            .unwrap_or(10) as usize;
        let prompt_source = config
            .get("prompt_source")
            .and_then(|v| v.as_str())
            .unwrap_or("mmlu");
        let custom_prompts_path = config.get("custom_prompts_path").and_then(|v| v.as_str());

        let prompts: Vec<String> = match custom_prompts_path {
            Some(path) => {
                println!("  Loading custom prompts from {}", path);
                load_prompts_from_file(path, num_prompts)?
            }
            None if prompt_source == "mmlu" => {
                println!("  Using MMLU-Pro test prompts for KLD");
                let mmlu = MmluProBenchmark::default();
                let test_path = mmlu.download_dataset("test")?;
                // Row-capped load: only deserialize the first N items (P4.5a)
                let items = mmlu.load_dataset_capped(&test_path, num_prompts)?;
                items.into_iter().map(|i| i.question).collect()
            }
            None => {
                return Err(anyhow::anyhow!(
                    "prompt_source '{}' not implemented; use 'mmlu' or set custom_prompts_path",
                    prompt_source
                ));
            }
        };

        if prompts.is_empty() {
            return Err(anyhow::anyhow!("No prompts loaded for KLD"));
        }

        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.prompts = prompts;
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
        let (prompt, idx) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if state.current_idx >= state.prompts.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{}", idx)) {
                    state.current_idx += 1;
                    continue;
                }
                let prompt = state.prompts[idx].clone();
                state.current_idx += 1;
                break (prompt, idx);
            }
        };

        match tracker.chat_completion_logprobs_with_usage(
            &model.model_name,
            "You are a helpful assistant.",
            &prompt,
        ) {
            Ok(logprobs) => {
                // Serialize logprobs to JSON for storage in metadata
                let logprobs_json: Vec<serde_json::Value> = logprobs
                    .iter()
                    .map(|e| serde_json::json!({ "token": e.token, "logprob": e.logprob }))
                    .collect();

                Ok(Some(
                    TaskResult::new(format!("task-{}", idx), true, 1.0, vec![]).with_metadata(
                        Some(serde_json::json!({
                            "prompt": prompt,
                            "logprobs": logprobs_json,
                        })),
                    ),
                ))
            }
            Err(e) => {
                eprintln!("  Error getting logprobs for {}: {}", model.display_name, e);
                Ok(Some(
                    TaskResult::new(format!("task-{}", idx), false, 0.0, vec![]).with_metadata(
                        Some(serde_json::json!({
                            "prompt": prompt,
                            "error": e.to_string(),
                            "logprobs": [],
                        })),
                    ),
                ))
            }
        }
    }

    fn post_execute(
        &self,
        model_results: &HashMap<String, BenchmarkResult>,
    ) -> Result<BenchmarkResult> {
        let mut all_logits: HashMap<String, Vec<Vec<LogprobEntry>>> = HashMap::new();
        let mut missing_models = Vec::new();

        for (name, result) in model_results {
            // Try per_task format first (new format)
            let entries =
                if let Some(per_task) = result.raw.get("per_task").and_then(|v| v.as_array()) {
                    let mut entries: Vec<Vec<LogprobEntry>> = Vec::new();
                    for task in per_task {
                        let mut logprobs: Vec<LogprobEntry> = Vec::new();
                        if let Some(lp_arr) = task.get("logprobs").and_then(|v| v.as_array()) {
                            for item in lp_arr {
                                if let (Some(token), Some(logprob)) =
                                    (item.get("token"), item.get("logprob"))
                                    && let (Some(token), Some(logprob)) =
                                        (token.as_str(), logprob.as_f64())
                                {
                                    logprobs.push(LogprobEntry {
                                        token: token.to_string(),
                                        logprob,
                                    });
                                }
                            }
                        }
                        entries.push(logprobs);
                    }
                    entries
                // Fallback: old kld array format
                } else if let Some(kld_arr) = result.raw.get("kld").and_then(|v| v.as_array()) {
                    let mut entries: Vec<Vec<LogprobEntry>> = Vec::new();
                    for arr in kld_arr {
                        if let Some(inner) = arr.as_array() {
                            let mut logprobs: Vec<LogprobEntry> = Vec::new();
                            for item in inner {
                                if let (Some(token), Some(logprob)) =
                                    (item.get("token"), item.get("logprob"))
                                    && let (Some(token), Some(logprob)) =
                                        (token.as_str(), logprob.as_f64())
                                {
                                    logprobs.push(LogprobEntry {
                                        token: token.to_string(),
                                        logprob,
                                    });
                                }
                            }
                            entries.push(logprobs);
                        }
                    }
                    entries
                } else {
                    missing_models.push(name.clone());
                    continue;
                };

            all_logits.insert(name.clone(), entries);
        }

        // If any model is missing KLD data, warn and continue so pairwise
        // comparisons among the available models are still computed.
        if !missing_models.is_empty() {
            eprintln!(
                "WARNING: KLD post-execute: missing KLD data for models: {} (these models failed to produce KLD scores, will be excluded from pairwise analysis)",
                missing_models.join(", ")
            );
        }

        let names: Vec<String> = all_logits.keys().cloned().collect();
        let mut pairwise = serde_json::Map::new();
        let mut kld_pairs: HashMap<(&str, &str), Vec<f64>> = HashMap::new();

        for (i, a_name) in names.iter().enumerate() {
            for b_name in names[i + 1..].iter() {
                let logits_a = &all_logits[a_name];
                let logits_b = &all_logits[b_name];
                let len = std::cmp::min(logits_a.len(), logits_b.len());
                let mut kld_values: Vec<f64> = Vec::new();
                for (logprobs_a, logprobs_b) in logits_a.iter().zip(logits_b.iter()).take(len) {
                    let kl = compute_kl_from_logprobs(logprobs_a, logprobs_b);
                    if kl.is_finite() {
                        kld_values.push(kl);
                    }
                }
                if !kld_values.is_empty() {
                    let avg_kld: f64 = kld_values.iter().sum::<f64>() / kld_values.len() as f64;
                    let key = format!("{}_vs_{}", a_name, b_name);
                    pairwise.insert(
                        key.clone(),
                        serde_json::json!({
                            "models": [a_name, b_name],
                            "avg_kld": avg_kld,
                            "num_prompts_evaluated": kld_values.len(),
                            "kld_values": kld_values,
                        }),
                    );
                    kld_pairs.insert((a_name.as_str(), b_name.as_str()), kld_values.clone());
                    kld_pairs.insert((b_name.as_str(), a_name.as_str()), kld_values);
                }
            }
        }

        // Compute average KLD to all other models
        let mut avg_kld_to_others = serde_json::Map::new();
        for model_name in &names {
            let mut kld_to_others = Vec::new();
            for other in &names {
                if other == model_name {
                    continue;
                }
                if let Some(values) = kld_pairs.get(&(model_name.as_str(), other.as_str())) {
                    let avg = values.iter().sum::<f64>() / values.len() as f64;
                    kld_to_others.push(avg);
                }
            }
            if !kld_to_others.is_empty() {
                let overall_avg = kld_to_others.iter().sum::<f64>() / kld_to_others.len() as f64;
                avg_kld_to_others.insert(
                    model_name.clone(),
                    serde_json::json!({
                        "avg_kld_to_others": overall_avg,
                        "klds": kld_to_others,
                    }),
                );
            }
        }
        pairwise.insert(
            "avg_kld_to_others".to_string(),
            serde_json::Value::Object(avg_kld_to_others),
        );

        Ok(BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::from([(
                "pairwise_kld".to_string(),
                BreakdownTable {
                    title: "Pairwise KLD".to_string(),
                    rows: pairwise
                        .iter()
                        .filter(|(k, _)| *k != "avg_kld_to_others")
                        .filter_map(|(key, data)| {
                            data.as_object().map(|obj| {
                                let avg_kld =
                                    obj.get("avg_kld").and_then(|v| v.as_f64()).unwrap_or(0.0);
                                let num_prompts = obj
                                    .get("num_prompts_evaluated")
                                    .and_then(|v| v.as_i64())
                                    .unwrap_or(0);
                                let row_scores = BTreeMap::from([
                                    ("avg_kld".to_string(), Score::float(avg_kld, ScoreUnit::Kld)),
                                    (
                                        "num_prompts_evaluated".to_string(),
                                        Score::integer(num_prompts, ScoreUnit::Count),
                                    ),
                                ]);
                                (key.clone(), row_scores)
                            })
                        })
                        .collect(),
                },
            )]),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!(pairwise),
        })
    }
}

/// Strip per-task logprobs from the raw data to reduce persisted file size.
/// Call this after `post_execute` has computed the KLD values from the logprobs.
pub fn strip_logprobs(result: &mut BenchmarkResult) {
    let Some(obj) = result.raw.as_object_mut() else {
        return;
    };
    if let Some(per_task) = obj.get_mut("per_task").and_then(|v| v.as_array_mut()) {
        for task in per_task.iter_mut() {
            if let Some(task_obj) = task.as_object_mut() {
                task_obj.remove("logprobs");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::BreakdownTable;

    fn sample_result() -> BenchmarkResult {
        let mut rows = BTreeMap::new();
        let mut row = BTreeMap::new();
        row.insert("avg_kld".to_string(), Score::float(0.5, ScoreUnit::Kld));
        rows.insert("ModelA_vs_ModelB".to_string(), row);
        let mut row2 = BTreeMap::new();
        row2.insert("avg_kld".to_string(), Score::float(0.7, ScoreUnit::Kld));
        rows.insert("ModelA_vs_ModelC".to_string(), row2);
        BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::from([(
                "pairwise_kld".to_string(),
                BreakdownTable {
                    title: "Pairwise KLD".to_string(),
                    rows,
                },
            )]),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "avg_kld_to_others": {
                    "ModelA": 0.5,
                    "ModelB": 0.6,
                    "ModelC": 0.7
                }
            }),
        }
    }

    #[test]
    fn filter_keeps_only_relevant_pairs() {
        let names: HashSet<&str> = ["ModelA", "ModelB"].into_iter().collect();
        let out = filter_kld_by_models(&sample_result(), &names);
        let bd = out.breakdowns.get("pairwise_kld").unwrap();
        // Only the ModelA_vs_ModelB pair survives (both in comparison).
        assert!(bd.rows.contains_key("ModelA_vs_ModelB"));
        assert!(!bd.rows.contains_key("ModelA_vs_ModelC"));
        // raw avg_kld_to_others filtered to the comparison models.
        let raw = out.raw.get("avg_kld_to_others").unwrap();
        assert_eq!(raw.get("ModelA").unwrap(), &serde_json::json!(0.5));
        assert!(raw.get("ModelC").is_none());
    }

    #[test]
    fn filter_handles_underscores_in_model_names() {
        // A model whose display name contains an underscore must still be
        // parsed correctly from the "{a}_vs_{b}" pair key (regression test for
        // splitting on the first underscore).
        let mut rows = BTreeMap::new();
        let mut row = BTreeMap::new();
        row.insert("avg_kld".to_string(), Score::float(0.3, ScoreUnit::Kld));
        rows.insert("My_Model_vs_Other".to_string(), row);
        let result = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::from([(
                "pairwise_kld".to_string(),
                BreakdownTable {
                    title: "Pairwise KLD".to_string(),
                    rows,
                },
            )]),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({}),
        };
        let names: HashSet<&str> = ["My_Model", "Other"].into_iter().collect();
        let out = filter_kld_by_models(&result, &names);
        let bd = out.breakdowns.get("pairwise_kld").unwrap();
        assert!(bd.rows.contains_key("My_Model_vs_Other"));
    }

    fn lp(token: &str, logprob: f64) -> LogprobEntry {
        LogprobEntry {
            token: token.to_string(),
            logprob,
        }
    }

    #[test]
    fn kl_identical_distributions_is_zero() {
        let a = vec![lp("x", -0.1), lp("y", -0.2), lp("z", -1.5)];
        let b = a.clone();
        let kl = compute_kl_from_logprobs(&a, &b);
        assert!((kl - 0.0).abs() < 1e-6, "expected ~0, got {kl}");
    }

    #[test]
    fn kl_empty_distributions_is_infinite() {
        // Empty input returns +inf (treated as "no overlap / not comparable").
        assert!(compute_kl_from_logprobs(&[], &[]).is_infinite());
    }

    #[test]
    fn kl_different_distributions_is_positive() {
        // Same tokens, very different logprobs → positive KL.
        let a = vec![lp("x", -0.05), lp("y", -0.1), lp("z", -2.0)];
        let b = vec![lp("x", -2.0), lp("y", -0.1), lp("z", -0.05)];
        let kl = compute_kl_from_logprobs(&a, &b);
        assert!(
            kl > 0.0 && !kl.is_infinite(),
            "expected finite positive, got {kl}"
        );
    }

    #[test]
    fn kl_all_negative_logprobs_no_nan() {
        // Very negative logprobs cause exp() underflow → total = 0 → NaN without guard.
        // The epsilon floor must prevent NaN.
        let a = vec![lp("x", -800.0), lp("y", -801.0), lp("z", -802.0)];
        let b = vec![lp("x", -802.0), lp("y", -801.0), lp("z", -800.0)];
        let kl = compute_kl_from_logprobs(&a, &b);
        assert!(
            !kl.is_nan(),
            "KL with very negative logprobs must not produce NaN, got {kl}"
        );
        // With identical normalized distributions (all underflow to same relative values),
        // KL should be near-zero or finite.
        assert!(
            kl.is_finite(),
            "KL with very negative logprobs must be finite, got {kl}"
        );
    }
}
