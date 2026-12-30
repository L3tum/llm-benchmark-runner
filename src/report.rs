use crate::config::Comparison;
use crate::reports::generator::{ReportContext, ReportGenerator};
use crate::reports::html::HtmlReportGenerator;
use crate::reports::markdown::MarkdownReportGenerator;
use crate::reports::model::{
    MetricSchema, ReportInput, TestAggregate, TestReportData, normalize_primary_metrics,
};
use crate::shared::{BenchmarkResult, ScoreValue, TestName};
use anyhow::Result;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Fill metadata omitted by a benchmark's lossy report conversion.
/// Converted values take precedence; source values are cloned only when needed.
fn merge_raw_metadata(target: &mut serde_json::Value, source: &serde_json::Value) {
    match target {
        serde_json::Value::Null => *target = source.clone(),
        serde_json::Value::Object(target_object) => {
            let serde_json::Value::Object(source_object) = source else {
                return;
            };
            for (key, source_value) in source_object {
                if let Some(target_value) = target_object.get_mut(key) {
                    merge_raw_metadata(target_value, source_value);
                } else {
                    target_object.insert(key.clone(), source_value.clone());
                }
            }
        }
        serde_json::Value::Array(target_array) => {
            let serde_json::Value::Array(source_array) = source else {
                return;
            };
            if target_array.is_empty() {
                *target_array = source_array.clone();
                return;
            }

            let target_len = target_array.len();
            for (index, target_value) in target_array.iter_mut().enumerate() {
                let target_task_id = target_value.get("task_id").and_then(|value| value.as_str());
                let source_index = if let Some(task_id) = target_task_id {
                    source_array.iter().position(|source_value| {
                        source_value.get("task_id").and_then(|value| value.as_str())
                            == Some(task_id)
                    })
                } else if target_len == source_array.len() {
                    Some(index)
                } else {
                    None
                };
                if let Some(source_index) = source_index {
                    merge_raw_metadata(target_value, &source_array[source_index]);
                }
            }
        }
        _ => {}
    }
}

fn preserve_common_metadata(source: &BenchmarkResult, converted: &mut BenchmarkResult) {
    for (class, count) in &source.error_classification {
        converted
            .error_classification
            .entry(class.clone())
            .or_insert(*count);
    }
    for artifact in &source.artifacts {
        if !converted.artifacts.iter().any(|existing| {
            existing.label == artifact.label
                && existing.path == artifact.path
                && existing.kind == artifact.kind
        }) {
            converted.artifacts.push(artifact.clone());
        }
    }
    for diagnostic in &source.diagnostics {
        if !converted.diagnostics.iter().any(|existing| {
            existing.level == diagnostic.level && existing.message == diagnostic.message
        }) {
            converted.diagnostics.push(diagnostic.clone());
        }
    }
    merge_raw_metadata(&mut converted.raw, &source.raw);
}

fn convert_report_result(
    benchmark: &dyn crate::benchmarks::Benchmark,
    benchmark_name: &str,
    source: &BenchmarkResult,
) -> Result<BenchmarkResult> {
    let mut converted = benchmark.to_report_result(source)?;
    preserve_common_metadata(source, &mut converted);
    normalize_primary_metrics(benchmark_name, &mut converted)?;
    Ok(converted)
}

fn convert_report_aggregate(
    benchmark: &dyn crate::benchmarks::Benchmark,
    source: &BenchmarkResult,
) -> Result<Option<TestAggregate>> {
    let Some(mut aggregate) = benchmark.to_report_aggregate(source)? else {
        return Ok(None);
    };
    merge_raw_metadata(&mut aggregate.raw, &source.raw);
    MetricSchema::from_score_maps([("aggregate", &aggregate.scores)])?;
    Ok(Some(aggregate))
}

/// Ordered list of category names for display (includes reserved empty categories).
/// Build a `ReportInput` from in-memory `BenchmarkResult` objects.
///
/// This is the main report path: it iterates all registered benchmarks,
/// converts per-model results via `to_report_result`, aggregates post-execute
/// results, and assembles the full `ReportInput` consumed by the HTML and
/// Markdown generators. Benchmarks are discovered dynamically from the
/// registry — no manual list maintenance needed.
#[must_use]
pub fn build_report_input(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    post_execute_results: &HashMap<String, BenchmarkResult>,
) -> ReportInput {
    build_report_input_with_output_dir(all_models_results, post_execute_results, None)
}

#[must_use]
pub fn build_report_input_with_output_dir(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    post_execute_results: &HashMap<String, BenchmarkResult>,
    output_dir: Option<&Path>,
) -> ReportInput {
    let models_evaluated: Vec<String> = all_models_results.keys().cloned().collect();
    let timestamp = chrono::Utc::now()
        .format("%Y-%m-%d %H:%M:%S UTC")
        .to_string();

    // Build benchmark list from the registry — auto-discovers all registered benchmarks
    let benchmark_entries: Vec<_> = crate::benchmarks::iter_benchmarks().collect();

    // Standalone JSON reports do not run the normal post-execute phase. Run
    // Minebench's artifact writer when needed so legacy tasks without an
    // output_file still receive a durable, model/run-scoped artifact link.
    let mut generated_minebench_post = None;
    let minebench_needs_post = output_dir.is_some()
        || all_models_results
            .values()
            .filter_map(|bench_results| bench_results.get("minebench"))
            .any(|result| crate::benchmarks::minebench::minebench_raw_needs_post(&result.raw));
    if !post_execute_results.contains_key("minebench") && minebench_needs_post {
        let minebench_models: HashMap<String, BenchmarkResult> = all_models_results
            .iter()
            .filter_map(|(model_name, bench_results)| {
                bench_results
                    .get("minebench")
                    .map(|result| (model_name.clone(), result.clone()))
            })
            .collect();
        if !minebench_models.is_empty() {
            generated_minebench_post = crate::benchmarks::minebench::post_execute_for_report(
                &minebench_models,
                output_dir,
            );
        }
    }

    let mut tests = BTreeMap::new();

    for (bench_name, benchmark) in &benchmark_entries {
        // Collect per-model BenchmarkResult for this benchmark
        let mut model_results: BTreeMap<String, BenchmarkResult> = BTreeMap::new();

        for (model_name, bench_results) in all_models_results {
            if let Some(bench_result) = bench_results.get(*bench_name) {
                // Call to_report_result on the in-memory result. Minebench
                // additionally merges post-execute artifact paths into legacy
                // raw tasks before conversion.
                let converted = if *bench_name == "minebench" {
                    // Reuse the owned normalized result instead of cloning the
                    // full result/raw payload just to add post-execute links.
                    let mut enriched = crate::benchmarks::minebench::minebench_result_for_model(
                        bench_result,
                        model_name,
                    );
                    if let Some(post_result) = post_execute_results
                        .get(*bench_name)
                        .or(generated_minebench_post.as_ref())
                    {
                        crate::benchmarks::minebench::merge_minebench_post_execute(
                            &mut enriched.raw,
                            model_name,
                            &post_result.raw,
                        );
                    }
                    convert_report_result(benchmark.as_ref(), bench_name.as_str(), &enriched)
                } else {
                    convert_report_result(benchmark.as_ref(), bench_name.as_str(), bench_result)
                };
                match converted {
                    Ok(result) => {
                        model_results.insert(model_name.clone(), result);
                    }
                    Err(e) => {
                        eprintln!(
                            "Warning: Failed to convert {bench_name} result for {model_name}: {e}"
                        );
                    }
                }
            }
        }

        // Aggregate results (from post_execute)
        let post_result = if *bench_name == "minebench" {
            post_execute_results
                .get(*bench_name)
                .or(generated_minebench_post.as_ref())
        } else {
            post_execute_results.get(*bench_name)
        };
        let aggregate = match post_result {
            Some(post_result) => match convert_report_aggregate(benchmark.as_ref(), post_result) {
                Ok(aggregate) => aggregate,
                Err(error) => {
                    eprintln!("Warning: Failed to convert {bench_name} aggregate: {error}");
                    None
                }
            },
            None => None,
        };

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

    // Build the raw results JSON for backwards compatibility. Minebench's
    // converted result includes artifacts recovered from metadata and the
    // normalized task schema; persist those links as well as the HTML view.
    let mut raw_results = build_raw_results_json(all_models_results);
    if let Some(minebench) = tests.get(&TestName::new_unchecked("minebench")) {
        for (model_name, result) in &minebench.model_results {
            let Some(slot) = raw_results
                .get_mut("models")
                .and_then(|models| models.as_object_mut())
                .and_then(|models| models.get_mut(model_name))
                .and_then(|model| model.get_mut("benchmarks"))
                .and_then(|benchmarks| benchmarks.as_object_mut())
                .and_then(|benchmarks| benchmarks.get_mut("minebench"))
            else {
                continue;
            };
            if let Ok(serialized) = serde_json::to_value(result) {
                *slot = serialized;
            }
        }
    }

    ReportInput {
        generated_at: timestamp,
        models: models_evaluated,
        tests,
        summary,
        raw_results,
    }
}

/// Rebase Minebench artifact paths when loading a saved results file. Legacy
/// paths may be relative to either the results directory or its parent (the
/// latter covers paths such as `benchmark_results/model-output.json`).
pub fn rebase_minebench_artifact_paths(
    all_models_results: &mut HashMap<String, HashMap<String, BenchmarkResult>>,
    results_path: &Path,
    output_dir: &Path,
) {
    let current_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let results_path = if results_path.is_absolute() {
        results_path.to_path_buf()
    } else {
        current_dir.join(results_path)
    };
    let results_dir = results_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let output_dir = if output_dir.is_absolute() {
        output_dir.to_path_buf()
    } else {
        current_dir.join(output_dir)
    };
    let mut bases = vec![
        results_dir.clone(),
        results_dir
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf(),
        output_dir,
        current_dir.clone(),
    ];
    bases.dedup();

    let resolve = |path: &str| -> String {
        let path_obj = Path::new(path);
        if path_obj.is_absolute() {
            return path.to_string();
        }
        for base in &bases {
            let candidate = base.join(path_obj);
            if candidate.exists() {
                return candidate.to_string_lossy().into_owned();
            }
        }
        if let Some(directory_name) = results_dir.file_name()
            && path_obj.starts_with(Path::new(directory_name))
            && let Some(parent) = results_dir.parent()
        {
            return parent.join(path_obj).to_string_lossy().into_owned();
        }
        results_dir.join(path_obj).to_string_lossy().into_owned()
    };

    fn rebase_json(value: &mut serde_json::Value, resolve: &dyn Fn(&str) -> String) {
        match value {
            serde_json::Value::Object(object) => {
                if let Some(path) = object
                    .get("output_file")
                    .and_then(|value| value.as_str())
                    .filter(|path| !path.is_empty())
                    .map(ToOwned::to_owned)
                {
                    object.insert(
                        "output_file".to_string(),
                        serde_json::Value::String(resolve(&path)),
                    );
                }
                for child in object.values_mut() {
                    rebase_json(child, resolve);
                }
            }
            serde_json::Value::Array(array) => {
                for child in array {
                    rebase_json(child, resolve);
                }
            }
            _ => {}
        }
    }

    for bench_results in all_models_results.values_mut() {
        if let Some(result) = bench_results.get_mut("minebench") {
            for artifact in &mut result.artifacts {
                if artifact.label == "Output" || artifact.label.starts_with("Output:") {
                    artifact.path = resolve(&artifact.path);
                }
            }
            rebase_json(&mut result.raw, &resolve);
        }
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
#[cfg(test)]
fn write_results_json(output_dir: &Path, raw_results: &serde_json::Value) -> Result<()> {
    write_results_json_with_source(output_dir, raw_results, None)
}

fn write_results_json_with_source(
    output_dir: &Path,
    raw_results: &serde_json::Value,
    source_results: Option<&serde_json::Value>,
) -> Result<()> {
    let path = output_dir.join("results.json");

    // Load the existing document (if any) so we preserve fields we do not
    // recompute here. A missing or corrupt file falls back to an empty object.
    let mut merged: serde_json::Value = if let Some(source) = source_results {
        if source.is_object() {
            source.clone()
        } else {
            serde_json::json!({})
        }
    } else {
        match fs::read_to_string(&path) {
            Ok(content) => serde_json::from_str::<serde_json::Value>(&content)
                .ok()
                .filter(serde_json::Value::is_object)
                .unwrap_or_else(|| serde_json::json!({})),
            Err(_) => serde_json::json!({}),
        }
    };

    let raw_models = raw_results.get("models").and_then(|v| v.as_object());
    if let Some(raw_models) = raw_models {
        let root = merged.as_object_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "existing results.json at '{}' is not a JSON object; cannot merge",
                path.display()
            )
        })?;
        let models_value = root
            .entry("models".to_string())
            .or_insert_with(|| serde_json::json!({}));
        let merged_models = models_value.as_object_mut().ok_or_else(|| {
            anyhow::anyhow!(
                "existing results.json at '{}' has a non-object models field; cannot merge",
                path.display()
            )
        })?;
        for (model_name, model_val) in raw_models {
            let benchmarks = model_val.get("benchmarks").cloned();
            let existing_model = merged_models
                .entry(model_name.clone())
                .or_insert_with(|| serde_json::json!({}));
            if let Some(existing_obj) = existing_model.as_object_mut()
                && let Some(benchmarks) = benchmarks
            {
                let existing_benchmarks = existing_obj
                    .entry("benchmarks".to_string())
                    .or_insert_with(|| serde_json::json!({}));
                if let Some(incoming) = benchmarks.as_object() {
                    if let Some(existing) = existing_benchmarks.as_object_mut() {
                        for (name, value) in incoming {
                            existing.insert(name.clone(), value.clone());
                        }
                    } else {
                        *existing_benchmarks = benchmarks;
                    }
                } else {
                    *existing_benchmarks = benchmarks;
                }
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
        // Build one validated schema for the whole benchmark, then borrow each
        // model's primary score instead of cloning score values or result maps.
        match MetricSchema::for_model_results(&test_data.model_results) {
            Ok(schema) => {
                let higher_is_better = schema.primary_higher_is_better().unwrap_or(true);
                let mut best: Option<(&String, &crate::shared::Score)> = None;
                for (model, result) in &test_data.model_results {
                    let Some((_, score)) = schema.primary_score(&result.scores) else {
                        continue;
                    };
                    let is_better = match best {
                        None => true,
                        Some((_, best_score)) => {
                            let ordering = score
                                .value
                                .partial_cmp(&best_score.value)
                                .unwrap_or(std::cmp::Ordering::Equal);
                            if higher_is_better {
                                ordering == std::cmp::Ordering::Greater
                            } else {
                                ordering == std::cmp::Ordering::Less
                            }
                        }
                    };
                    if is_better {
                        best = Some((model, score));
                    }
                }

                if let (Some(model), Some(score), Some(metric)) = (
                    best.map(|(model, _)| model),
                    best.map(|(_, score)| score),
                    schema.primary_metric(),
                ) {
                    let formatted_score = match &score.value {
                        // Percent-unit scores are already stored as 0-100.
                        ScoreValue::Float(f) => format!("{f:.1}%"),
                        ScoreValue::Integer(i) => format!("{i}"),
                        ScoreValue::Bool(b) => (if *b { "✓" } else { "✗" }).to_string(),
                        ScoreValue::Text(t) => t.clone(),
                        ScoreValue::Missing => String::from("–"),
                    };
                    summary.push(format!("Best {metric}: {model} ({formatted_score})"));
                }
            }
            Err(error) if !test_data.model_results.is_empty() => {
                eprintln!(
                    "Warning: Invalid metric schema for {}: {}",
                    test_data.display_name, error
                );
            }
            Err(_) => {}
        }

        // KLD pairwise aggregate info
        if let Some(ref agg) = test_data.aggregate
            && let Some(table) = agg.breakdowns.get("pairwise_kld")
        {
            for (pair, rows) in &table.rows {
                if let Some(kld_score) = rows.get("avg_kld") {
                    let formatted_kld = match &kld_score.value {
                        ScoreValue::Float(f) => format!("{f:.3}"),
                        _ => "N/A".to_string(),
                    };
                    if let Some(num_prompts) = rows.get("num_prompts_evaluated") {
                        let formatted_prompts = match &num_prompts.value {
                            ScoreValue::Integer(i) => format!("{i}"),
                            _ => "N/A".to_string(),
                        };
                        summary.push(format!(
                            "KLD {pair}: {formatted_kld} ({formatted_prompts} prompts)"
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
    generate_reports_impl(
        all_models_results,
        output_dir,
        comparisons,
        post_execute_results,
        None,
    )
}

pub fn generate_reports_with_source(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    output_dir: &Path,
    comparisons: &[Comparison],
    post_execute_results: &HashMap<String, BenchmarkResult>,
    source_results: &serde_json::Value,
) -> Result<()> {
    generate_reports_impl(
        all_models_results,
        output_dir,
        comparisons,
        post_execute_results,
        Some(source_results),
    )
}

fn generate_reports_impl(
    all_models_results: &HashMap<String, HashMap<String, BenchmarkResult>>,
    output_dir: &Path,
    comparisons: &[Comparison],
    post_execute_results: &HashMap<String, BenchmarkResult>,
    source_results: Option<&serde_json::Value>,
) -> Result<()> {
    // Build the report input once and reuse it for both HTML and Markdown.
    let input = build_report_input_with_output_dir(
        all_models_results,
        post_execute_results,
        Some(output_dir),
    );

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
    write_results_json_with_source(output_dir, &input.raw_results, source_results)?;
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
    let model_names: HashSet<&str> = comparison
        .models
        .iter()
        .map(std::string::String::as_str)
        .collect();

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
        let filtered_aggregate = if name.0 == crate::benchmarks::BENCHMARK_KLD {
            if let Some(agg) = &td.aggregate {
                let filtered_kld = crate::benchmarks::kld::filter_kld_by_models(
                    &BenchmarkResult {
                        scores: BTreeMap::new(),
                        breakdowns: agg
                            .breakdowns
                            .get("pairwise_kld")
                            .cloned()
                            .map(|table| BTreeMap::from([("pairwise_kld".to_string(), table)]))
                            .unwrap_or_default(),
                        error_classification: BTreeMap::new(),
                        artifacts: vec![],
                        diagnostics: vec![],
                        raw: agg.raw.clone(),
                    },
                    &model_names,
                );
                // Reuse the filtered raw payload instead of cloning the original
                // aggregate raw a second time.
                Some(TestAggregate {
                    scores: agg.scores.clone(),
                    breakdowns: filtered_kld.breakdowns,
                    raw: filtered_kld.raw,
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
    use crate::error_classes::WrongAnswerClass;
    use crate::shared::{
        Artifact, BenchmarkCategory, BreakdownTable, Diagnostic, Score, ScoreUnit,
    };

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
    fn write_results_json_with_source_preserves_resume_and_kld_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let source = serde_json::json!({
            "models": {"model-A": {"benchmarks_completed": ["minebench"]}},
            "resume_identity": {"version": 1},
            "kld_pairwise": {"model-A|model-B": {"value": 0.25}}
        });
        let raw_results = serde_json::json!({"models": {"model-A": {
            "benchmarks": {"minebench": {"raw": {"new": true}}}
        }}});
        write_results_json_with_source(temp.path(), &raw_results, Some(&source)).unwrap();
        let written: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(temp.path().join("results.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            written["models"]["model-A"]["benchmarks_completed"][0],
            "minebench"
        );
        assert_eq!(written["resume_identity"]["version"], 1);
        assert_eq!(written["kld_pairwise"]["model-A|model-B"]["value"], 0.25);
        assert_eq!(
            written["models"]["model-A"]["benchmarks"]["minebench"]["raw"]["new"],
            true
        );
    }

    #[test]
    fn report_output_dir_scopes_file_backed_aggregate_artifacts() {
        let temp = tempfile::tempdir().unwrap();
        let aggregate = temp.path().join("aggregate.json");
        let building = serde_json::json!({
            "version": "1.0", "boxes": [], "lines": [],
            "blocks": [{"x": 0, "y": 0, "z": 0, "type": "stone"}]
        });
        std::fs::write(
            &aggregate,
            serde_json::json!({"models": {"model-A": {"buildings": {"house": building}}}})
                .to_string(),
        )
        .unwrap();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"output_file": aggregate}),
        };
        let all = HashMap::from([(
            "model-A".to_string(),
            HashMap::from([("minebench".to_string(), input)]),
        )]);
        let requested = temp.path().join("requested");
        let report =
            build_report_input_with_output_dir(&all, &HashMap::new(), Some(requested.as_path()));
        let result = &report.tests[&TestName::new_unchecked("minebench")].model_results
            [&"model-A".to_string()];
        assert_eq!(result.artifacts.len(), 1);
        assert!(
            result.artifacts[0]
                .path
                .starts_with(&requested.to_string_lossy().into_owned())
        );
        assert!(
            std::fs::read_to_string(&result.artifacts[0].path)
                .unwrap()
                .contains("stone")
        );
    }

    #[test]
    fn write_results_json_merges_under_models_and_preserves_resume_fields() {
        let temp = tempfile::tempdir().unwrap();
        let existing = serde_json::json!({
            "models": {"model-A": {"benchmarks": {
                "minebench": {"raw": {"old": true}},
                "mmlu_pro": {"raw": {"keep": true}}
            }}},
            "benchmarks_completed": ["minebench"],
            "kld_pairwise": {"model-A": {"model-B": 0.25}}
        });
        std::fs::write(temp.path().join("results.json"), existing.to_string()).unwrap();
        let raw_results = serde_json::json!({"models": {"model-A": {"benchmarks": {
            "minebench": {"artifacts": [{"label": "Output", "path": "/tmp/castle.json"}]}
        }}}});

        write_results_json(temp.path(), &raw_results).unwrap();
        let written: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(temp.path().join("results.json")).unwrap(),
        )
        .unwrap();
        assert!(written.get("model-A").is_none());
        assert_eq!(
            written["models"]["model-A"]["benchmarks"]["minebench"]["artifacts"][0]["path"],
            "/tmp/castle.json"
        );
        assert_eq!(
            written["models"]["model-A"]["benchmarks"]["mmlu_pro"]["raw"]["keep"],
            true
        );
        assert_eq!(written["benchmarks_completed"][0], "minebench");
        assert_eq!(written["kld_pairwise"]["model-A"]["model-B"], 0.25);
    }

    #[test]
    fn rebase_minebench_paths_uses_results_directory_and_legacy_prefix() {
        let temp = tempfile::tempdir().unwrap();
        let artifacts = temp.path().join("artifacts");
        std::fs::create_dir_all(&artifacts).unwrap();
        let castle = artifacts.join("castle.json");
        std::fs::write(&castle, "{}").unwrap();
        let legacy_dir = temp.path().join("benchmark_results");
        std::fs::create_dir_all(&legacy_dir).unwrap();
        let legacy = legacy_dir.join("mock.json");
        std::fs::write(&legacy, "{}").unwrap();
        let result = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![crate::shared::Artifact {
                label: "Output".to_string(),
                path: "artifacts/castle.json".to_string(),
                kind: "file".to_string(),
            }],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [{
                "output_file": "benchmark_results/mock.json"
            }]}),
        };
        let mut models = HashMap::from([(
            "model-A".to_string(),
            HashMap::from([("minebench".to_string(), result.clone())]),
        )]);
        rebase_minebench_artifact_paths(
            &mut models,
            &legacy_dir.join("results.json"),
            &temp.path().join("out"),
        );
        let result = &models["model-A"]["minebench"];
        assert_eq!(result.artifacts[0].path, castle.to_string_lossy());
        assert_eq!(
            result.raw["per_task"][0]["output_file"].as_str().unwrap(),
            legacy.to_string_lossy()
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

    fn integer_breakdown(title: &str, rows: Vec<(&str, Vec<(&str, i64)>)>) -> BreakdownTable {
        BreakdownTable {
            title: title.to_string(),
            rows: rows
                .into_iter()
                .map(|(row, metrics)| {
                    (
                        row.to_string(),
                        metrics
                            .into_iter()
                            .map(|(metric, value)| {
                                (metric.to_string(), Score::integer(value, ScoreUnit::Count))
                            })
                            .collect(),
                    )
                })
                .collect(),
        }
    }

    fn projection_result(primary: f64, secondary: i64) -> BenchmarkResult {
        BenchmarkResult {
            scores: BTreeMap::from([
                (
                    "a_secondary".to_string(),
                    Score::integer(secondary, ScoreUnit::Count),
                ),
                (
                    "z_primary".to_string(),
                    Score::float(primary, ScoreUnit::Percent)
                        .primary(true)
                        .higher_is_better(true)
                        .display(format!("{primary:.1}%")),
                ),
            ]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({}),
        }
    }

    fn projection_report_input() -> ReportInput {
        let mut model_a = projection_result(90.0, 1);
        model_a.breakdowns.insert(
            "subjects".to_string(),
            integer_breakdown(
                "Subject Metrics",
                vec![("shared", vec![("z_metric", 12), ("a_metric", 11)])],
            ),
        );

        let mut model_b = projection_result(80.0, 2);
        model_b.breakdowns.insert(
            "subjects".to_string(),
            integer_breakdown(
                "Subject Metrics",
                vec![
                    ("shared", vec![("a_metric", 21)]),
                    ("b_only", vec![("z_metric", 23), ("a_metric", 22)]),
                ],
            ),
        );
        model_b.breakdowns.insert(
            "difficulty".to_string(),
            integer_breakdown(
                "Difficulty Metrics",
                vec![("hard", vec![("difficulty_score", 31)])],
            ),
        );

        let aggregate = TestAggregate {
            scores: BTreeMap::from([(
                "aggregate_primary".to_string(),
                Score::float(7.5, ScoreUnit::Percent)
                    .primary(true)
                    .display("7.5%".to_string()),
            )]),
            breakdowns: BTreeMap::from([(
                "regions".to_string(),
                integer_breakdown(
                    "Aggregate Regions",
                    vec![("global", vec![("z_total", 8), ("a_total", 7)])],
                ),
            )]),
            raw: serde_json::json!({"aggregate_metadata": "kept"}),
        };
        let name = TestName::new_unchecked("projection_bench");
        ReportInput {
            generated_at: "2026-01-01".to_string(),
            models: vec!["model-a".to_string(), "model-b".to_string()],
            tests: BTreeMap::from([(
                name.clone(),
                TestReportData {
                    name,
                    display_name: "Projection Bench".to_string(),
                    category: BenchmarkCategory::Math,
                    model_results: BTreeMap::from([
                        ("model-a".to_string(), model_a),
                        ("model-b".to_string(), model_b),
                    ]),
                    aggregate: Some(aggregate),
                },
            )]),
            summary: vec![],
            raw_results: serde_json::json!({}),
        }
    }

    #[test]
    fn report_renderers_project_models_metrics_and_aggregates() {
        let input = projection_report_input();
        let markdown = render_markdown_report(&input).unwrap();
        let html = render_report_html(&input).unwrap();

        // z_primary sorts after a_secondary in the map, but the explicit
        // primary schema must put and select z_primary.
        assert!(markdown.contains("| Model | z_primary | a_secondary |"));
        assert!(markdown.contains("| model-a | 90.0% | 1 |"));
        assert!(markdown.contains("| model-b | 80.0% | 2 |"));
        assert!(html.contains("<span class=\"best\">90.0%</span>"));
        assert!(html.contains("<td>model-b</td>"));

        // Rows and metric columns are the union across models. Every value is
        // selected by name, including cells missing from one model.
        assert!(markdown.contains("| model-a | b_only | – | – |"));
        assert!(markdown.contains("| model-a | shared | 11 | 12 |"));
        assert!(markdown.contains("| model-b | b_only | 22 | 23 |"));
        assert!(markdown.contains("| model-b | shared | 21 | – |"));
        assert!(markdown.contains("| model-b | hard | 31 |"));
        assert!(html.contains("<td>b_only</td>"));
        assert!(html.contains("<td>hard</td>"));
        assert!(html.contains("<th>a_metric</th>"));
        assert!(html.contains("<th>z_metric</th>"));

        // Aggregate scores and breakdowns are rendered directly by both
        // renderers rather than being dropped or special-cased.
        assert!(markdown.contains("| Aggregate | 7.5% |"));
        assert!(markdown.contains("| global | 7 | 8 |"));
        assert!(html.contains("<h4>Aggregate Metrics (aggregate)</h4>"));
        assert!(html.contains("<h4>Aggregate Regions (aggregate)</h4>"));
        assert!(html.contains("<td>global</td>"));
        assert!(html.contains("<td>7</td>"));
        assert!(html.contains("<td>8</td>"));

        let mut invalid = input.clone();
        let test = invalid
            .tests
            .get_mut(&TestName::new_unchecked("projection_bench"))
            .unwrap();
        test.model_results
            .get_mut("model-a")
            .unwrap()
            .scores
            .get_mut("a_secondary")
            .unwrap()
            .primary = true;
        assert!(render_markdown_report(&invalid).is_err());
        assert!(render_report_html(&invalid).is_err());
    }

    #[test]
    fn primary_metric_validation_rejects_ambiguity_and_honors_explicit_schema() {
        let mut ambiguous = projection_result(90.0, 1);
        ambiguous.scores.get_mut("a_secondary").unwrap().primary = true;
        let error = normalize_primary_metrics("generic", &mut ambiguous).unwrap_err();
        assert!(error.to_string().contains("multiple primary metrics"));

        let mut other = BenchmarkResult::empty();
        other.scores.insert(
            "other_primary".to_string(),
            Score::integer(1, ScoreUnit::Count).primary(true),
        );
        let models = BTreeMap::from([
            ("model-a".to_string(), ambiguous.clone()),
            ("model-b".to_string(), other),
        ]);
        assert!(MetricSchema::for_model_results(&models).is_err());

        let mut minebench = projection_result(90.0, 1);
        minebench
            .scores
            .insert("valid_json".to_string(), Score::bool(true).primary(true));
        normalize_primary_metrics("minebench", &mut minebench).unwrap();
        assert!(!minebench.scores["z_primary"].primary);
        assert!(minebench.scores["valid_json"].primary);
        let schema =
            MetricSchema::for_model_results(&BTreeMap::from([("model-a".to_string(), minebench)]))
                .unwrap();
        assert_eq!(schema.primary_metric(), Some("valid_json"));

        // The tools variant retains its generic pass-rate primary score and
        // does not synthesize Minebench's valid_json metric.
        let mut tools = projection_result(90.0, 1);
        normalize_primary_metrics("minebench_tools", &mut tools).unwrap();
        assert!(tools.scores["z_primary"].primary);
    }

    #[test]
    fn build_report_input_preserves_common_conversion_metadata() {
        let source = BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(50.0, ScoreUnit::Percent).primary(true),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::from([(WrongAnswerClass::NoAnswer, 2)]),
            artifacts: vec![Artifact {
                label: "Output".to_string(),
                path: "artifact.json".to_string(),
                kind: "file".to_string(),
            }],
            diagnostics: vec![Diagnostic {
                level: "warning".to_string(),
                message: "original diagnostic".to_string(),
            }],
            raw: serde_json::json!({
                "total_tasks": 2,
                "passed_tasks": 1,
                "metadata": {"run_id": "run-42", "nested": {"keep": true}},
                "per_task": [{
                    "task_id": "task-0",
                    "passed": true,
                    "metadata": {"expected": "A", "output_file": "artifact.json"}
                }]
            }),
        };
        let all = HashMap::from([(
            "model-a".to_string(),
            HashMap::from([("aime".to_string(), source)]),
        )]);
        let report = build_report_input(&all, &HashMap::new());
        let converted = &report.tests[&TestName::new_unchecked("aime")].model_results["model-a"];

        assert_eq!(
            converted
                .error_classification
                .get(&WrongAnswerClass::NoAnswer),
            Some(&2)
        );
        assert!(
            converted
                .artifacts
                .iter()
                .any(|artifact| { artifact.label == "Output" && artifact.path == "artifact.json" })
        );
        assert!(converted.diagnostics.iter().any(|diagnostic| {
            diagnostic.level == "warning" && diagnostic.message == "original diagnostic"
        }));
        assert!(converted.diagnostics.len() >= 2);
        assert_eq!(converted.raw["metadata"]["run_id"].as_str(), Some("run-42"));
        assert_eq!(
            converted.raw["metadata"]["nested"]["keep"].as_bool(),
            Some(true)
        );
        assert_eq!(
            converted.raw["per_task"][0]["metadata"]["expected"].as_str(),
            Some("A")
        );
    }

    #[test]
    fn raw_metadata_merge_restores_fields_dropped_by_conversion() {
        let source = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "metadata": {"run_id": "run-42", "nested": {"keep": true}},
                "per_task": [
                    {"task_id": "task-0", "metadata": {"expected": "A"}},
                    {"task_id": "task-1", "metadata": {"expected": "B"}}
                ]
            }),
        };
        let mut converted = BenchmarkResult::empty();
        converted.raw = serde_json::json!({
            "converted": true,
            "metadata": {"converted": true},
            "per_task": [{"task_id": "task-0", "passed": true}]
        });

        preserve_common_metadata(&source, &mut converted);

        assert_eq!(converted.raw["converted"].as_bool(), Some(true));
        assert_eq!(converted.raw["metadata"]["converted"].as_bool(), Some(true));
        assert_eq!(converted.raw["metadata"]["run_id"].as_str(), Some("run-42"));
        assert_eq!(
            converted.raw["metadata"]["nested"]["keep"].as_bool(),
            Some(true)
        );
        assert_eq!(
            converted.raw["per_task"][0]["metadata"]["expected"].as_str(),
            Some("A")
        );
        assert_eq!(converted.raw["per_task"][0]["passed"].as_bool(), Some(true));
    }
}
