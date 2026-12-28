use crate::config::Comparison;
use crate::reports::generator::{ReportContext, ReportGenerator};
use crate::reports::html::HtmlReportGenerator;
use crate::reports::markdown::MarkdownReportGenerator;
use crate::reports::model::{ReportInput, TestReportData};
use crate::shared::{BenchmarkResult, ScoreValue, TestName};
use anyhow::Result;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

/// Ordered list of category names for display (includes reserved empty categories).
/// Build a `ReportInput` from in-memory `BenchmarkResult` objects.
///
/// This is the main report path: it iterates all registered benchmarks,
/// converts per-model results via `to_report_result`, aggregates post-execute
/// results, and assembles the full `ReportInput` consumed by the HTML and
/// Markdown generators. Benchmarks are discovered dynamically from the
/// registry — no manual list maintenance needed.
pub fn build_report_input(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    post_execute_results: &HashMap<String, BenchmarkResult>,
) -> ReportInput {
    let models_evaluated: Vec<String> = all_models_results.keys().cloned().collect();
    let timestamp = chrono::Utc::now()
        .format("%Y-%m-%d %H:%M:%S UTC")
        .to_string();

    // Build benchmark list from the registry — auto-discovers all registered benchmarks
    let benchmark_entries: Vec<_> = crate::benchmarks::iter_benchmarks().collect();

    let mut tests = BTreeMap::new();

    for (bench_name, benchmark) in &benchmark_entries {
        // Collect per-model BenchmarkResult for this benchmark
        let mut model_results: BTreeMap<String, BenchmarkResult> = BTreeMap::new();

        for (model_name, bench_results) in all_models_results {
            if let Some(bench_result) = bench_results.get(*bench_name) {
                // Call to_report_result on the in-memory result
                match benchmark.to_report_result(bench_result) {
                    Ok(result) => {
                        model_results.insert(model_name.clone(), result);
                    }
                    Err(e) => {
                        eprintln!(
                            "Warning: Failed to convert {} result for {}: {}",
                            bench_name, model_name, e
                        );
                    }
                }
            }
        }

        // Aggregate results (from post_execute)
        let aggregate = post_execute_results
            .get(*bench_name)
            .and_then(|post_result| benchmark.to_report_aggregate(post_result).ok().flatten());

        if !model_results.is_empty() || aggregate.is_some() {
            tests.insert(
                TestName::new_unchecked(*bench_name),
                TestReportData {
                    name: TestName::new_unchecked(*bench_name),
                    display_name: benchmark.display_name().to_string(),
                    category: benchmark.category(),
                    model_results,
                    aggregate,
                },
            );
        }
    }

    let summary = generate_summary_from_tests(&tests);

    // Build the raw results JSON for backwards compatibility
    let raw_results = build_raw_results_json(all_models_results);

    ReportInput {
        generated_at: timestamp,
        models: models_evaluated,
        tests,
        summary,
        raw_results,
    }
}

/// Build raw JSON from in-memory results for backwards compatibility and saving.
fn build_raw_results_json(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
) -> serde_json::Value {
    let mut models = serde_json::Map::new();
    for (model_name, bench_results) in all_models_results {
        let mut bench_json = serde_json::Map::new();
        for (bench_name, result) in bench_results {
            bench_json.insert(bench_name.clone(), serde_json::to_value(result).unwrap());
        }
        models.insert(
            model_name.clone(),
            serde_json::json!({ "benchmarks": bench_json }),
        );
    }
    serde_json::json!({ "models": models })
}

/// Persist `results.json` by merging freshly-computed per-benchmark results
/// into any existing on-disk document at `output_dir/results.json`.
///
/// `all_models_results` only carries benchmark scores/breakdowns — it does NOT
/// contain the resume metadata (`benchmarks_completed`/`benchmarks_failed`) or
/// the top-level `kld_pairwise` matrix. Those are written by the runner via
/// `save_final_results` before report generation, so we treat the on-disk file
/// as the source of truth for those fields and only refresh each model's
/// `benchmarks`. Without this merge the report step would clobber `results.json`
/// down to `{ "models": { ... "benchmarks" } }`, silently dropping resume state
/// and the KLD matrix.
fn write_results_json(output_dir: &Path, raw_results: &serde_json::Value) -> Result<()> {
    let path = output_dir.join("results.json");

    // Load the existing document (if any) so we preserve fields we do not
    // recompute here. A missing or corrupt file falls back to an empty object.
    let mut merged: serde_json::Value = match fs::read_to_string(&path) {
        Ok(content) => serde_json::from_str::<serde_json::Value>(&content)
            .ok()
            .filter(|v| v.is_object())
            .unwrap_or_else(|| serde_json::json!({})),
        Err(_) => serde_json::json!({}),
    };

    let raw_models = raw_results.get("models").and_then(|v| v.as_object());
    if let Some(raw_models) = raw_models {
        let merged_models = match merged.as_object_mut() {
            Some(m) => m,
            None => {
                return Err(anyhow::anyhow!(
                    "existing results.json at '{}' is not a JSON object; cannot merge",
                    path.display()
                ))
            }
        };
        for (model_name, model_val) in raw_models {
            let benchmarks = model_val.get("benchmarks").cloned();
            let existing_model = merged_models
                .entry(model_name.clone())
                .or_insert_with(|| serde_json::json!({}));
            if let Some(existing_obj) = existing_model.as_object_mut()
                && let Some(benchmarks) = benchmarks
            {
                existing_obj.insert("benchmarks".to_string(), benchmarks);
            }
        }
    }

    let json = serde_json::to_string_pretty(&merged)?;
    fs::write(&path, json)?;
    Ok(())
}

/// Generate a summary list from the normalized test data.
/// Finds the best model per benchmark using primary scores.
fn generate_summary_from_tests(tests: &BTreeMap<TestName, TestReportData>) -> Vec<String> {
    let mut summary = Vec::new();

    for test_data in tests.values() {
        if test_data.model_results.is_empty() {
            continue;
        }

        // Find the model with the best primary score
        let primary_scores: Vec<(&String, &BenchmarkResult, String, ScoreValue, Option<bool>)> =
            test_data
                .model_results
                .iter()
                .filter_map(|(model, result)| {
                    // Find the primary score
                    result.scores.iter().find_map(|(score_name, score)| {
                        if score.primary {
                            Some((
                                model,
                                result,
                                score_name.clone(),
                                score.value.clone(),
                                score.higher_is_better,
                            ))
                        } else {
                            None
                        }
                    })
                })
                .collect();

        if primary_scores.is_empty() {
            continue;
        }

        // Respect higher_is_better flag: default to true if unspecified
        let higher_is_better = primary_scores
            .first()
            .map(|s| s.4.unwrap_or(true))
            .unwrap_or(true);

        let best = if higher_is_better {
            primary_scores
                .iter()
                .cloned()
                .max_by(|a, b| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
        } else {
            primary_scores
                .iter()
                .cloned()
                .min_by(|a, b| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
        };

        if let Some((model, _, score_name, score_value, _)) = best {
            let formatted_score = match score_value {
                // Percent-unit scores are already stored as 0-100 (e.g. pass_rate,
                // accuracy computed as count/total*100.0). Do NOT multiply again.
                ScoreValue::Float(f) => format!("{:.1}%", f),
                ScoreValue::Integer(i) => format!("{}", i),
                ScoreValue::Bool(b) => (if b { "✓" } else { "✗" }).to_string(),
                ScoreValue::Text(t) => t.to_string(),
                ScoreValue::Missing => String::from("–"),
            };

            let metric = score_name.as_str();
            let _display_name = test_data.display_name.as_str();
            summary.push(format!("Best {}: {} ({})", metric, model, formatted_score));
        }

        // KLD pairwise aggregate info
        if let Some(ref agg) = test_data.aggregate
            && let Some(table) = agg.breakdowns.get("pairwise_kld")
        {
            for (pair, rows) in table.rows.iter() {
                if let Some(kld_score) = rows.get("avg_kld") {
                    let formatted_kld = match &kld_score.value {
                        ScoreValue::Float(f) => format!("{:.3}", f),
                        _ => "N/A".to_string(),
                    };
                    if let Some(num_prompts) = rows.get("num_prompts_evaluated") {
                        let formatted_prompts = match &num_prompts.value {
                            ScoreValue::Integer(i) => format!("{}", i),
                            _ => "N/A".to_string(),
                        };
                        summary.push(format!(
                            "KLD {}: {} ({} prompts)",
                            pair, formatted_kld, formatted_prompts
                        ));
                    }
                }
            }
        }
    }

    summary
}

fn render_report_html(input: &ReportInput) -> Result<String> {
    let ctx = ReportContext { input };
    HtmlReportGenerator.generate(&ctx)
}

fn render_markdown_report(input: &ReportInput) -> Result<String> {
    let ctx = ReportContext { input };
    MarkdownReportGenerator.generate(&ctx)
}

/// Generate all reports (HTML, Markdown, comparison reports) from in-memory results.
pub fn generate_reports(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    output_dir: &Path,
    comparisons: &[Comparison],
    post_execute_results: &HashMap<String, BenchmarkResult>,
) -> Result<()> {
    // Build the report input once and reuse it for both HTML and Markdown.
    let input = build_report_input(all_models_results, post_execute_results);

    // Main HTML report
    let html = render_report_html(&input)?;
    fs::write(output_dir.join("benchmark_report.html"), html)?;
    println!("HTML report: benchmark_report.html");

    // Markdown report
    let md = render_markdown_report(&input)?;
    fs::write(output_dir.join("benchmark_report.md"), md)?;
    println!("Markdown report: benchmark_report.md");

    // Save raw results as JSON (for backwards compatibility).
    // Merge into the existing results.json (if present) so the resume metadata
    // (benchmarks_completed/benchmarks_failed) and kld_pairwise matrix written
    // by save_final_results are not clobbered by the report step.
    write_results_json(output_dir, &input.raw_results)?;
    println!("Raw results: results.json");

    // Per-comparison reports (filter the already-built input, no re-build)
    for (idx, comparison) in comparisons.iter().enumerate() {
        if comparison.models.is_empty() {
            continue;
        }
        let filename = crate::utils::comparison_filename(&comparison.title, idx);
        generate_comparison_report(&input, output_dir, &filename, comparison)?;
    }
    Ok(())
}

/// Filter a pre-built `ReportInput` to only include models in the comparison.
/// This avoids re-running `build_report_input` (which iterates all benchmarks
/// and converts results) for each comparison (P4.1).
fn filter_report_input(input: &ReportInput, comparison: &Comparison) -> ReportInput {
    let model_names: HashSet<&str> = comparison.models.iter().map(|s| s.as_str()).collect();

    let filtered_models: Vec<String> = input
        .models
        .iter()
        .filter(|m| model_names.contains(m.as_str()))
        .cloned()
        .collect();

    let mut filtered_tests = BTreeMap::new();
    for (name, td) in &input.tests {
        let filtered_model_results: BTreeMap<String, BenchmarkResult> = td
            .model_results
            .iter()
            .filter(|(m, _)| model_names.contains(m.as_str()))
            .map(|(m, r)| (m.clone(), r.clone()))
            .collect();

        // For KLD, also filter the aggregate pairwise rows to the comparison models.
        let filtered_aggregate =
            if name.0 == crate::benchmarks::BENCHMARK_KLD && td.aggregate.is_some() {
            let filtered_kld = crate::benchmarks::kld::filter_kld_by_models(
                &BenchmarkResult {
                    scores: BTreeMap::new(),
                    breakdowns: td
                        .aggregate
                        .as_ref()
                        .and_then(|a| a.breakdowns.get("pairwise_kld"))
                        .cloned()
                        .map(|t| BTreeMap::from([("pairwise_kld".to_string(), t)]))
                        .unwrap_or_default(),
                    error_classification: BTreeMap::new(),
                    artifacts: vec![],
                    diagnostics: vec![],
                    raw: td
                        .aggregate
                        .as_ref()
                        .map(|a| a.raw.clone())
                        .unwrap_or_default(),
                },
                &model_names,
            );
            // Rebuild the aggregate with filtered breakdowns
            if let Some(agg) = &td.aggregate {
                Some(crate::shared::TestAggregate {
                    scores: agg.scores.clone(),
                    breakdowns: filtered_kld.breakdowns.clone(),
                    raw: agg.raw.clone(),
                })
            } else {
                None
            }
        } else {
            td.aggregate.clone()
        };

        filtered_tests.insert(
            name.clone(),
            TestReportData {
                name: name.clone(),
                display_name: td.display_name.clone(),
                category: td.category.clone(),
                model_results: filtered_model_results,
                aggregate: filtered_aggregate,
            },
        );
    }

    let summary = generate_summary_from_tests(&filtered_tests);

    ReportInput {
        generated_at: input.generated_at.clone(),
        models: filtered_models,
        tests: filtered_tests,
        summary,
        raw_results: input.raw_results.clone(),
    }
}

/// Generate a comparison report HTML file containing only the specified models,
/// filtered from a pre-built `ReportInput` (avoids re-building per comparison).
pub fn generate_comparison_report(
    input: &ReportInput,
    output_dir: &Path,
    filename: &str,
    comparison: &Comparison,
) -> Result<()> {
    let filtered_input = filter_report_input(input, comparison);
    let html = render_report_html(&filtered_input)?;
    let filepath = output_dir.join(filename);
    fs::write(&filepath, html)?;
    println!("Comparison report: {}", filepath.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::{BenchmarkCategory, ScoreUnit};

    // ---- build_report_input tests ----

    fn make_simple_result(pass_rate: f64) -> BenchmarkResult {
        BenchmarkResult {
            scores: std::collections::BTreeMap::from([(
                "pass_rate".to_string(),
                crate::shared::Score::float(pass_rate, ScoreUnit::Percent)
                    .primary(true)
                    .higher_is_better(true),
            )]),
            breakdowns: std::collections::BTreeMap::new(),
            error_classification: std::collections::BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"pass_rate": pass_rate / 100.0, "total_tasks": 4, "passed_tasks": (pass_rate / 100.0 * 4.0) as i64}),
        }
    }

    #[test]
    fn build_report_input_populates_tests_and_summary() {
        // We can't inject real benchmarks into the registry in a test, so
        // just verify that build_report_input runs without panicking on
        // empty inputs and produces a valid ReportInput.
        let all_results: HashMap<String, HashMap<String, BenchmarkResult>> = HashMap::new();
        let post_execute: HashMap<String, BenchmarkResult> = HashMap::new();

        let input = build_report_input(&all_results, &post_execute);
        assert_eq!(input.models, Vec::<String>::new());
        assert!(!input.generated_at.is_empty());
        assert!(input.tests.is_empty());
    }

    // ---- generate_summary_from_tests tests ----

    #[test]
    fn generate_summary_finds_best_model() {
        let mut tests = BTreeMap::new();
        tests.insert(
            TestName::new_unchecked("dummy_bench"),
            TestReportData {
                name: TestName::new_unchecked("dummy_bench"),
                display_name: "Dummy Bench".into(),
                category: BenchmarkCategory::Other("test".into()),
                model_results: BTreeMap::from([
                    ("model-A".into(), make_simple_result(85.0)),
                    ("model-B".into(), make_simple_result(92.0)),
                ]),
                aggregate: None,
            },
        );

        let summary = generate_summary_from_tests(&tests);
        assert!(!summary.is_empty());
        // Best pass@1 should be model-B at 92.0
        assert!(
            summary
                .iter()
                .any(|s| s.contains("model-B") && s.contains("92.0%"))
        );
    }

    #[test]
    fn generate_summary_skips_empty_test() {
        let mut tests = BTreeMap::new();
        tests.insert(
            TestName::new_unchecked("empty_bench"),
            TestReportData {
                name: TestName::new_unchecked("empty_bench"),
                display_name: "Empty".into(),
                category: BenchmarkCategory::Other("test".into()),
                model_results: BTreeMap::new(),
                aggregate: None,
            },
        );

        let summary = generate_summary_from_tests(&tests);
        assert!(summary.is_empty());
    }
}
