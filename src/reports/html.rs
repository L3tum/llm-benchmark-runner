use super::categories::{get_category_order, slugify_name};
use super::generator::{ReportContext, ReportGenerator};
use super::model::{
    MetricSchema, ReportInput, ReportTable, ReportTableRow, TestReportData,
    project_aggregate_score_table, project_aggregate_tables, project_model_breakdown_tables,
};
use crate::shared::{BenchmarkCategory, BenchmarkResult, Score, ScoreValue, TestName};
use anyhow::Result;
use askama::Template;
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

mod filters;

// ─── Unified category data types ────────────────────────────────────────────

/// Unified benchmark entry for the HTML report.
/// Replaces the 12 dedicated result structs.
#[derive(Serialize, Clone)]
pub struct CategoryBenchmarkEntry {
    pub name: String,
    pub display_name: String,
    /// Type of benchmark for template rendering decisions.
    pub entry_type: BenchmarkEntryType,
    /// Per-model results for this benchmark.
    pub model_results: Vec<CategoryModelResult>,
    /// Breakdown tables for this benchmark (e.g., "By Subject", "By Difficulty").
    pub breakdowns: Vec<BreakdownTableEntry>,
    /// Pairwise rows for KLD pairwise comparison.
    pub pairwise_rows: Vec<CategoryPairwiseRow>,
}

/// Type of benchmark entry — determines how the template renders it.
#[derive(Serialize, Clone, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkEntryType {
    /// Standard accuracy/pass-rate benchmark with optional breakdowns.
    Standard,
    /// KLD pairwise comparison table.
    KldPairwise,
    /// KLD average-to-others ranking.
    KldAvg,
    /// Minebench — has building viewer.
    Minebench,
    /// SWE-Bench — has resolution tracking.
    SweBench,
}

/// Single model result within a benchmark.
#[derive(Serialize, Clone)]
pub struct CategoryModelResult {
    pub model: String,
    pub primary_score: String,
    pub primary_score_raw: f64,
    pub output_tokens: String,
    pub thinking_tokens: String,
    /// Per-category breakdown values (e.g., "Physics: 42%").
    pub breakdown_rows: Vec<(String, String)>,
    /// Whether this model is the best for this benchmark.
    pub best: bool,
}

/// Shared model/aggregate table projection used by the HTML templates.
pub type BreakdownTableEntry = ReportTable;
pub type BreakdownTableRow = ReportTableRow;

/// A pairwise comparison row for KLD.
#[derive(Serialize, Clone)]
pub struct CategoryPairwiseRow {
    pub pair_name: String,
    pub avg_kld: f64,
    pub avg_kld_str: String,
}

/// Minebench building result (kept for template compatibility).
#[derive(Serialize, Clone)]
pub struct Building {
    pub name: String,
    pub valid_json: bool,
    pub json_content: String,
}

/// Minebench result with building data.
#[derive(Serialize, Clone)]
pub struct MinebenchResult {
    pub model: String,
    pub buildings: Vec<Building>,
    pub output_tokens: String,
    pub thinking_tokens: String,
}

// ─── Mark best helper ───────────────────────────────────────────────────────

/// Generic "mark the best model" helper.
///
/// # Arguments
/// * `results` — The vector of model results to annotate
/// * `higher_is_better` — If false, the *minimum* score is best (e.g., KLD)
fn mark_best(results: &mut [CategoryModelResult], higher_is_better: bool) {
    let numeric_scores = results
        .iter()
        .map(|result| result.primary_score_raw)
        .filter(|score| score.is_finite());
    let best_score = if higher_is_better {
        numeric_scores.max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
    } else {
        // Recreate the iterator because the higher-is-better arm consumed it.
        results
            .iter()
            .map(|result| result.primary_score_raw)
            .filter(|score| score.is_finite())
            .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
    };
    let Some(best_score) = best_score else {
        return;
    };
    for result in results {
        result.best = result.primary_score_raw.is_finite()
            && (result.primary_score_raw - best_score).abs() < 1e-9;
    }
}

pub struct HtmlReportGenerator;

impl ReportGenerator for HtmlReportGenerator {
    type Output = String;

    fn generate(&self, ctx: &ReportContext<'_>) -> Result<Self::Output> {
        let input = ctx.input;

        // Validate every benchmark before projecting any template data. This
        // rejects ambiguous primary metrics instead of selecting by map order.
        for test_data in input.tests.values() {
            MetricSchema::for_model_results(&test_data.model_results)?;
            if let Some(aggregate) = &test_data.aggregate {
                MetricSchema::from_score_maps([("aggregate", &aggregate.scores)])?;
            }
        }

        // Build category data for template
        let categories = get_category_order();
        let category_data: Vec<CategoryData> = categories
            .iter()
            .map(|cat| build_category_data_for_cat(cat, input))
            .collect();

        let generated_at = &input.generated_at;
        let models = &input.models.join(", ");
        let models_list = &input.models;
        // Minebench token usage matrix (kept for template compatibility)
        let minebench_data = input.tests.get(&TestName::new_unchecked("minebench"));
        let minebench_map: HashMap<String, MinebenchResult> = minebench_data
            .map(|td| {
                td.model_results
                    .iter()
                    .map(|(m, br)| (m.clone(), to_minebench_result(m.clone(), br)))
                    .collect()
            })
            .unwrap_or_default();
        let token_usage_results: HashMap<String, MinebenchResult> = minebench_map;

        #[cfg(feature = "renderer-official")]
        let atlas_data_uri = include_str!("../reports/templates/atlas_data_uri.txt");

        let template = ReportTemplate {
            generated_at,
            models,
            models_list,
            token_usage_results: &token_usage_results,
            summary: &input.summary,
            category_data,
            #[cfg(feature = "renderer-official")]
            atlas_data_uri,
        };
        Ok(template.render()?)
    }
}

/// Determine the entry type for a benchmark name.
fn entry_type_for(name: &str) -> BenchmarkEntryType {
    match name {
        crate::benchmarks::BENCHMARK_KLD => BenchmarkEntryType::KldPairwise,
        "minebench" => BenchmarkEntryType::Minebench,
        "swe_bench"
        | "swebench"
        | "swebench_verified"
        | "swebench_pro"
        | "swebench_multilingual" => BenchmarkEntryType::SweBench,
        _ => BenchmarkEntryType::Standard,
    }
}

/// Build per-model results from a `TestReportData` for standard benchmarks.
fn build_standard_model_results(td: &TestReportData) -> Vec<CategoryModelResult> {
    let schema = MetricSchema::for_model_results(&td.model_results)
        .expect("HTML generator validates metric schemas before projection");
    let higher_is_better = schema.primary_higher_is_better().unwrap_or(true);
    let mut results: Vec<CategoryModelResult> = td
        .model_results
        .iter()
        .map(|(model, result)| {
            let (primary_score, primary_raw) = schema.primary_score(&result.scores).map_or_else(
                || ("–".to_string(), f64::NAN),
                |(_, score)| {
                    let raw = match &score.value {
                        ScoreValue::Float(value) => *value,
                        ScoreValue::Integer(value) => *value as f64,
                        ScoreValue::Bool(value) => f64::from(i32::from(*value)),
                        ScoreValue::Text(_) | ScoreValue::Missing => f64::NAN,
                    };
                    (score.display_value(), raw)
                },
            );

            let output_tokens = result
                .scores
                .get("output_tokens")
                .map_or_else(|| "–".into(), Score::display_value);
            let thinking_tokens = result
                .scores
                .get("thinking_tokens")
                .map_or_else(|| "–".into(), Score::display_value);

            CategoryModelResult {
                model: model.clone(),
                primary_score,
                primary_score_raw: primary_raw,
                output_tokens,
                thinking_tokens,
                // Kept for compatibility with older internal callers. The
                // templates now render the complete projected tables instead.
                breakdown_rows: vec![],
                best: false,
            }
        })
        .collect();

    mark_best(&mut results, higher_is_better);
    results
}

/// Build model breakdown and aggregate table entries directly from report data.
fn build_breakdown_tables(td: &TestReportData) -> Vec<BreakdownTableEntry> {
    let mut tables = project_model_breakdown_tables(&td.model_results);
    if let Some(aggregate) = &td.aggregate {
        if let Some(table) =
            project_aggregate_score_table(aggregate).expect("aggregate schema was validated")
        {
            tables.push(table);
        }
        tables.extend(project_aggregate_tables(aggregate));
    }
    tables
}

/// Build KLD-specific entries.
fn build_kld_entries(kld_td: Option<&TestReportData>) -> Vec<CategoryBenchmarkEntry> {
    let mut entries = Vec::new();

    // Render aggregate tables directly, including every row and metric.
    if let Some(td) = kld_td {
        let breakdowns = td
            .aggregate
            .as_ref()
            .map(|aggregate| {
                let mut tables = Vec::new();
                if let Some(table) = project_aggregate_score_table(aggregate)
                    .expect("aggregate schema was validated")
                {
                    tables.push(table);
                }
                tables.extend(project_aggregate_tables(aggregate));
                tables
            })
            .unwrap_or_default();
        if !breakdowns.is_empty() {
            entries.push(CategoryBenchmarkEntry {
                name: "kld_pairwise".to_string(),
                display_name: "KLD Pairwise Comparison".to_string(),
                entry_type: BenchmarkEntryType::KldPairwise,
                model_results: vec![],
                breakdowns,
                pairwise_rows: vec![],
            });
        }
    }

    // KLD avg (per-model)
    if let Some(td) = kld_td {
        let mut results: Vec<CategoryModelResult> = td
            .model_results
            .iter()
            .filter_map(|(m, br)| {
                br.scores.get("avg_kld_to_others").map(|score| {
                    let avg_kld = match &score.value {
                        ScoreValue::Float(f) => *f,
                        _ => 0.0,
                    };
                    CategoryModelResult {
                        model: m.clone(),
                        primary_score: score.display_value(),
                        primary_score_raw: avg_kld,
                        output_tokens: br
                            .scores
                            .get("output_tokens")
                            .map_or_else(|| "–".into(), super::super::shared::Score::display_value),
                        thinking_tokens: br
                            .scores
                            .get("thinking_tokens")
                            .map_or_else(|| "–".into(), super::super::shared::Score::display_value),
                        breakdown_rows: vec![],
                        best: false,
                    }
                })
            })
            .collect();

        if !results.is_empty() {
            // KLD: lower is better
            mark_best(&mut results, false);
            entries.push(CategoryBenchmarkEntry {
                name: "kld_avg".to_string(),
                display_name: "KLD Average to Others".to_string(),
                entry_type: BenchmarkEntryType::KldAvg,
                model_results: results,
                breakdowns: vec![],
                pairwise_rows: vec![],
            });
        }
    }

    entries
}

fn build_category_data_for_cat(cat: &BenchmarkCategory, input: &ReportInput) -> CategoryData {
    // Iterate over ALL tests matching this category dynamically
    let mut benchmarks: Vec<CategoryBenchmarkEntry> = Vec::new();

    for td in input.tests.values() {
        if td.category != *cat {
            continue;
        }

        let name = &td.name.0;
        let display_name = &td.display_name;

        // Special handling for KLD
        if name == crate::benchmarks::BENCHMARK_KLD {
            benchmarks.extend(build_kld_entries(Some(td)));
            continue;
        }

        // Standard/dynamic path
        let etype = entry_type_for(name);

        match etype {
            BenchmarkEntryType::Standard => {
                let model_results = build_standard_model_results(td);
                let breakdowns = build_breakdown_tables(td);
                if !model_results.is_empty() {
                    benchmarks.push(CategoryBenchmarkEntry {
                        name: name.clone(),
                        display_name: display_name.clone(),
                        entry_type: etype,
                        model_results,
                        breakdowns,
                        pairwise_rows: vec![],
                    });
                }
            }
            BenchmarkEntryType::Minebench => {
                // Keep the existing Minebench handling for building viewer
                let model_results: Vec<CategoryModelResult> = td
                    .model_results
                    .iter()
                    .map(|(m, br)| {
                        let output_tokens = br
                            .scores
                            .get("output_tokens")
                            .map_or_else(|| "–".into(), super::super::shared::Score::display_value);
                        let thinking_tokens = br
                            .scores
                            .get("thinking_tokens")
                            .map_or_else(|| "–".into(), super::super::shared::Score::display_value);
                        CategoryModelResult {
                            model: m.clone(),
                            primary_score: "–".to_string(),
                            primary_score_raw: 0.0,
                            output_tokens,
                            thinking_tokens,
                            breakdown_rows: vec![],
                            best: false,
                        }
                    })
                    .collect();
                benchmarks.push(CategoryBenchmarkEntry {
                    name: name.clone(),
                    display_name: display_name.clone(),
                    entry_type: etype,
                    model_results,
                    breakdowns: build_breakdown_tables(td),
                    pairwise_rows: vec![],
                });
            }
            BenchmarkEntryType::SweBench => {
                let model_results = build_standard_model_results(td);
                if !model_results.is_empty() {
                    benchmarks.push(CategoryBenchmarkEntry {
                        name: name.clone(),
                        display_name: display_name.clone(),
                        entry_type: etype,
                        model_results,
                        breakdowns: build_breakdown_tables(td),
                        pairwise_rows: vec![],
                    });
                }
            }
            BenchmarkEntryType::KldPairwise => {
                // Shouldn't reach here for non-KLD
            }
            BenchmarkEntryType::KldAvg => {
                // Shouldn't reach here for non-KLD
            }
        }
    }

    let has_results = !benchmarks.is_empty();
    let model_count = benchmarks
        .iter()
        .map(|b| b.model_results.len())
        .max()
        .unwrap_or(0);

    CategoryData {
        name: cat.display().clone(),
        name_slug: slugify_name(cat.display()),
        has_results,
        benchmarks,
        model_count,
    }
}

// ─── Minebench-specific helper (kept for template compat) ───────────────────

/// Parsed content is cached with the exact source text. The content check is
/// intentional: mtime/size alone can miss rapid same-length rewrites.
struct MinebenchCacheEntry {
    content: String,
    name: String,
    buildings: Vec<Building>,
}

static MINEBENCH_BUILDING_CACHE: std::sync::OnceLock<
    std::sync::Mutex<HashMap<PathBuf, MinebenchCacheEntry>>,
> = std::sync::OnceLock::new();

fn minebench_cache() -> &'static std::sync::Mutex<HashMap<PathBuf, MinebenchCacheEntry>> {
    MINEBENCH_BUILDING_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

#[cfg(test)]
pub(crate) fn clear_minebench_building_cache() {
    minebench_cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}

fn missing_minebench_building() -> Building {
    Building {
        name: "missing".to_string(),
        valid_json: false,
        json_content: String::new(),
    }
}

fn invalid_minebench_building(name: &str, content: String) -> Building {
    Building {
        name: name.to_string(),
        valid_json: false,
        json_content: content,
    }
}

fn minebench_name_from_path(output_file: &str, fallback: Option<&str>) -> String {
    if let Some(name) = fallback
        && !name.is_empty()
        && name != "unknown"
    {
        return name.to_string();
    }
    if let Some(stem) = Path::new(output_file)
        .file_stem()
        .and_then(|stem| stem.to_str())
        && let Some((_, building)) = stem.rsplit_once("-minebench-")
        && !building.is_empty()
    {
        return building.to_string();
    }
    "building".to_string()
}

fn minebench_inline_json(value: &serde_json::Value) -> Option<&str> {
    value
        .get("json_output")
        .or_else(|| value.get("raw_response"))
        .and_then(|output| output.as_str())
        .filter(|output| !output.is_empty())
}

fn minebench_building_from_value(name: &str, value: &serde_json::Value) -> Building {
    let name = if name.trim().is_empty() {
        "unknown"
    } else {
        name
    };
    // post_execute entries may contain output_file/json_output alongside the
    // building fields. Older wrappers may instead contain only json_output.
    let has_building_fields = ["version", "boxes", "lines", "blocks"]
        .iter()
        .any(|field| value.get(field).is_some_and(|value| !value.is_null()));
    let nested = if has_building_fields {
        None
    } else {
        minebench_inline_json(value)
            .and_then(|output| serde_json::from_str::<serde_json::Value>(output).ok())
    };
    let building_value = nested.as_ref().unwrap_or(value);
    let valid_json =
        crate::benchmarks::minebench::validate_minebench_building_value(building_value).is_ok();
    Building {
        name: name.to_string(),
        valid_json,
        json_content: building_value.to_string(),
    }
}

fn minebench_buildings_from_value(
    name: &str,
    value: &serde_json::Value,
    depth: usize,
    model_name: Option<&str>,
) -> Vec<Building> {
    if depth > 1024 {
        return vec![invalid_minebench_building(name, value.to_string())];
    }
    let has_building_fields = ["version", "boxes", "lines", "blocks"]
        .iter()
        .any(|field| value.get(field).is_some_and(|value| !value.is_null()));
    if !has_building_fields
        && minebench_inline_json(value).is_none()
        && let Some(reference) = value
            .get("output_file")
            .and_then(|path| path.as_str())
            .filter(|path| !path.is_empty())
    {
        let mut parsed =
            parse_minebench_buildings_with_name_at(reference, Some(name), depth + 1, model_name);
        if parsed.len() == 1
            && !parsed[0].valid_json
            && matches!(parsed[0].name.as_str(), "missing" | "invalid" | "building")
        {
            parsed[0].name = name.to_string();
        }
        return parsed;
    }
    vec![minebench_building_from_value(name, value)]
}

fn minebench_buildings_from_map(
    buildings: &serde_json::Map<String, serde_json::Value>,
    depth: usize,
    model_name: Option<&str>,
) -> Vec<Building> {
    buildings
        .iter()
        .flat_map(|(name, value)| minebench_buildings_from_value(name, value, depth, model_name))
        .collect()
}

/// Accept both the canonical one-building artifact written by Minebench and
/// the legacy models.*.buildings aggregate used by the mock/report format.
fn parse_minebench_root(
    root: &serde_json::Value,
    fallback_name: &str,
    depth: usize,
    model_name: Option<&str>,
) -> Vec<Building> {
    let has_model_container =
        root.get("models").is_some() || root.get("minebench_outputs").is_some();
    if let Some(models) = root.get("models").and_then(|models| models.as_object()) {
        let mut result = Vec::new();
        for (model_key, model) in models {
            if model_name.is_some_and(|name| name != model_key) {
                continue;
            }
            if let Some(buildings) = model
                .get("buildings")
                .and_then(|buildings| buildings.as_object())
            {
                result.extend(minebench_buildings_from_map(buildings, depth, model_name));
            }
        }
        if !result.is_empty() {
            return result;
        }
    }

    if !has_model_container
        && let Some(buildings) = root
            .get("buildings")
            .and_then(|buildings| buildings.as_object())
    {
        let result = minebench_buildings_from_map(buildings, depth, model_name);
        if !result.is_empty() {
            return result;
        }
    }

    if let Some(outputs) = root
        .get("minebench_outputs")
        .and_then(|outputs| outputs.as_object())
    {
        let mut result = Vec::new();
        for (model_key, model_output) in outputs {
            if model_name.is_some_and(|name| name != model_key) {
                continue;
            }
            if let Some(buildings) = model_output.as_object() {
                result.extend(minebench_buildings_from_map(buildings, depth, model_name));
            }
        }
        if !result.is_empty() {
            return result;
        }
    }

    if has_model_container && model_name.is_some() {
        return vec![invalid_minebench_building(
            fallback_name,
            format!("missing model {}", model_name.unwrap_or_default()),
        )];
    }

    if let Some(array) = root.as_array() {
        return array
            .iter()
            .enumerate()
            .flat_map(|(index, value)| {
                let name = value
                    .get("name")
                    .or_else(|| value.get("building"))
                    .and_then(|name| name.as_str())
                    .filter(|name| !name.trim().is_empty())
                    .map_or_else(|| format!("building-{index}"), ToOwned::to_owned);
                minebench_buildings_from_value(&name, value, depth, model_name)
            })
            .collect();
    }

    // A direct artifact is one building object, not a models/buildings map.
    if root.is_object() {
        let has_building_fields = ["version", "boxes", "lines", "blocks"]
            .iter()
            .any(|field| root.get(field).is_some_and(|value| !value.is_null()));
        if !has_building_fields
            && let Some(nested) = root.get("building").filter(|value| value.is_object())
        {
            return minebench_buildings_from_value(fallback_name, nested, depth, model_name);
        }
        return minebench_buildings_from_value(fallback_name, root, depth, model_name);
    }

    vec![invalid_minebench_building("invalid", root.to_string())]
}

#[cfg(test)]
fn parse_minebench_buildings_with_name(
    output_file: &str,
    fallback_name: Option<&str>,
) -> Vec<Building> {
    parse_minebench_buildings_with_name_at(output_file, fallback_name, 0, None)
}

fn parse_minebench_buildings_for_model(
    output_file: &str,
    fallback_name: Option<&str>,
    model_name: &str,
) -> Vec<Building> {
    parse_minebench_buildings_with_name_at(output_file, fallback_name, 0, Some(model_name))
}

fn minebench_has_path_only_reference(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(object) => {
            let has_building_fields = ["version", "boxes", "lines", "blocks"]
                .iter()
                .any(|field| object.get(*field).is_some_and(|value| !value.is_null()));
            if !has_building_fields
                && minebench_inline_json(value).is_none()
                && object
                    .get("output_file")
                    .and_then(|path| path.as_str())
                    .is_some_and(|path| !path.is_empty())
            {
                return true;
            }
            object.values().any(minebench_has_path_only_reference)
        }
        serde_json::Value::Array(array) => array.iter().any(minebench_has_path_only_reference),
        _ => false,
    }
}

fn rebase_minebench_output_files(value: &mut serde_json::Value, base: &Path) {
    match value {
        serde_json::Value::Object(object) => {
            if let Some(reference) = object
                .get("output_file")
                .and_then(|value| value.as_str())
                .filter(|path| !path.is_empty())
                .map(ToOwned::to_owned)
            {
                let reference_path = Path::new(&reference);
                if !reference_path.is_absolute() {
                    let normal = base.join(reference_path);
                    let rebased = if normal.exists() {
                        normal
                    } else if reference_path.starts_with(base) && reference_path.exists() {
                        reference_path.to_path_buf()
                    } else if let Some(directory_name) = base.file_name()
                        && reference_path.starts_with(Path::new(directory_name))
                    {
                        let legacy = base
                            .parent()
                            .unwrap_or_else(|| Path::new("."))
                            .join(reference_path);
                        if legacy.exists() { legacy } else { normal }
                    } else {
                        normal
                    };
                    object.insert(
                        "output_file".to_string(),
                        serde_json::Value::String(rebased.to_string_lossy().into_owned()),
                    );
                }
            }
            for child in object.values_mut() {
                rebase_minebench_output_files(child, base);
            }
        }
        serde_json::Value::Array(array) => {
            for child in array {
                rebase_minebench_output_files(child, base);
            }
        }
        _ => {}
    }
}

fn parse_minebench_buildings_with_name_at(
    output_file: &str,
    fallback_name: Option<&str>,
    depth: usize,
    model_name: Option<&str>,
) -> Vec<Building> {
    if depth > 1024 {
        return vec![invalid_minebench_building("invalid", String::new())];
    }
    let Some(_visit) = crate::benchmarks::minebench::MinebenchFileVisitGuard::new(output_file)
    else {
        return vec![invalid_minebench_building("invalid", String::new())];
    };
    let path = PathBuf::from(output_file);
    let fallback_name = minebench_name_from_path(output_file, fallback_name);
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            minebench_cache()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&path);
            return vec![Building {
                name: fallback_name,
                valid_json: false,
                json_content: format!("missing artifact: {output_file}"),
            }];
        }
        Err(error) => {
            return vec![Building {
                name: fallback_name,
                valid_json: false,
                json_content: format!("unable to read {output_file}: {error}"),
            }];
        }
    };

    let cacheable = serde_json::from_str::<serde_json::Value>(&raw).map_or(true, |root| {
        !minebench_has_path_only_reference(&root)
            && !(model_name.is_some()
                && (root.get("models").is_some() || root.get("minebench_outputs").is_some()))
    });
    if cacheable {
        let cache = minebench_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = cache.get(&path)
            && cached.content == raw
            && cached.name == fallback_name
        {
            return cached.buildings.clone();
        }
    }

    let mut result = match serde_json::from_str::<serde_json::Value>(&raw) {
        Ok(mut root) => {
            let base = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            rebase_minebench_output_files(&mut root, base);
            parse_minebench_root(&root, &fallback_name, depth, model_name)
        }
        Err(_) => vec![invalid_minebench_building("invalid", raw.clone())],
    };
    // A parseable but empty/wrong-shaped document is still an invalid build;
    // never report a successful empty viewer data set.
    if result.is_empty() {
        result.push(invalid_minebench_building(&fallback_name, raw.clone()));
    }

    if cacheable {
        minebench_cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                path,
                MinebenchCacheEntry {
                    content: raw,
                    name: fallback_name,
                    buildings: result.clone(),
                },
            );
    }
    result
}

/// Parse minebench building data from a JSON file, using a content-validated
/// per-path cache.
#[cfg(test)]
fn parse_minebench_buildings(output_file: &str) -> Vec<Building> {
    parse_minebench_buildings_with_name(output_file, None)
}

fn parse_minebench_inline(
    content: &str,
    fallback_name: &str,
    model_name: Option<&str>,
) -> Vec<Building> {
    let mut result = match serde_json::from_str::<serde_json::Value>(content) {
        Ok(root) => parse_minebench_root(&root, fallback_name, 0, model_name),
        Err(_) => vec![invalid_minebench_building("invalid", content.to_string())],
    };
    if result.is_empty() {
        result.push(invalid_minebench_building(
            fallback_name,
            content.to_string(),
        ));
    }
    result
}

fn extend_minebench_buildings(target: &mut Vec<Building>, new_buildings: Vec<Building>) {
    for mut building in new_buildings {
        if target.iter().any(|existing| {
            existing.name == building.name && existing.json_content == building.json_content
        }) {
            continue;
        }
        if target.iter().any(|existing| existing.name == building.name) {
            let base = building.name.clone();
            let mut suffix = 2;
            while target
                .iter()
                .any(|existing| existing.name == format!("{base}-{suffix}"))
            {
                suffix += 1;
            }
            building.name = format!("{base}-{suffix}");
        }
        target.push(building);
    }
}

fn to_minebench_result(model: String, br: &BenchmarkResult) -> MinebenchResult {
    let output_tokens = br
        .scores
        .get("output_tokens")
        .map_or_else(|| "–".into(), super::super::shared::Score::display_value);
    let thinking_tokens = br
        .scores
        .get("thinking_tokens")
        .map_or_else(|| "–".into(), super::super::shared::Score::display_value);

    let task_outputs = crate::benchmarks::minebench::minebench_task_outputs_for_model(
        &br.raw,
        &br.artifacts,
        &model,
    );
    let mut output_names: HashMap<String, String> = task_outputs
        .iter()
        .filter(|output| {
            !output.output_file.is_empty()
                && !output.building.is_empty()
                && output.building != "unknown"
        })
        .map(|output| (output.output_file.clone(), output.building.clone()))
        .collect();
    let path_counts: HashMap<String, usize> = task_outputs
        .iter()
        .filter(|output| !output.output_file.is_empty())
        .fold(HashMap::new(), |mut counts, output| {
            *counts.entry(output.output_file.clone()).or_insert(0) += 1;
            counts
        });
    let aggregate_sources: std::collections::HashSet<String> = task_outputs
        .iter()
        .map(|output| output.source_file.clone())
        .filter(|path| !path.is_empty())
        .collect();

    let mut buildings = Vec::new();
    let mut covered_inline_names = std::collections::HashSet::new();
    for output in &task_outputs {
        let content = crate::benchmarks::minebench::minebench_output_content(output);
        let shared_path = !output.output_file.is_empty()
            && path_counts.get(&output.output_file).copied().unwrap_or(0) > 1;
        let inline_only = output.output_file.is_empty() && output.source_file.is_empty();
        if !content.is_empty() && (shared_path || inline_only) {
            let fallback = if output.building.is_empty() || output.building == "unknown" {
                let path = if output.output_file.is_empty() {
                    &output.source_file
                } else {
                    &output.output_file
                };
                minebench_name_from_path(path, None)
            } else {
                output.building.clone()
            };
            let parsed = parse_minebench_inline(&content, &fallback, Some(&model));
            covered_inline_names.extend(parsed.iter().map(|building| building.name.clone()));
            extend_minebench_buildings(&mut buildings, parsed);
        }
    }

    for output in &task_outputs {
        if output.missing {
            let name = if output.building.is_empty() || output.building == "unknown" {
                minebench_name_from_path(&output.source_file, None)
            } else {
                output.building.clone()
            };
            covered_inline_names.insert(name.clone());
            extend_minebench_buildings(
                &mut buildings,
                vec![Building {
                    name,
                    valid_json: false,
                    json_content: format!("missing aggregate entry in {}", output.source_file),
                }],
            );
        }
    }

    let mut paths = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for artifact in br.artifacts.iter().filter(|artifact| {
        (artifact.label == "Output" || artifact.label.starts_with("Output:"))
            && !task_outputs.is_empty()
    }) {
        if !artifact.path.is_empty()
            && !aggregate_sources.contains(&artifact.path)
            && seen.insert(artifact.path.clone())
        {
            paths.push(artifact.path.clone());
        }
    }
    // Raw metadata is a fallback for old saved results whose typed artifact
    // list was empty. Expanded aggregates use direct siblings when available,
    // or their source aggregate when no direct file has been materialized.
    for output in &task_outputs {
        if output.missing {
            continue;
        }
        let path = if !output.output_file.is_empty() {
            Some(output.output_file.clone())
        } else if !output.source_file.is_empty() {
            let direct = crate::benchmarks::minebench::minebench_direct_path_from_source(
                &output.source_file,
                &output.building,
                output.task_index,
            );
            if Path::new(&direct).exists() {
                output_names.insert(direct.clone(), output.building.clone());
                Some(direct)
            } else {
                Some(output.source_file.clone())
            }
        } else {
            None
        };
        if let Some(path) = path
            && seen.insert(path.clone())
        {
            paths.push(path);
        }
    }

    for path in paths {
        let parsed = parse_minebench_buildings_for_model(
            &path,
            output_names.get(&path).map(String::as_str),
            &model,
        );
        let filtered = parsed
            .into_iter()
            .filter(|building| !covered_inline_names.contains(&building.name))
            .collect();
        extend_minebench_buildings(&mut buildings, filtered);
    }
    if buildings.is_empty() {
        buildings.push(missing_minebench_building());
    }

    MinebenchResult {
        model,
        buildings,
        output_tokens,
        thinking_tokens,
    }
}

/// Per-category data for the template.
#[derive(Serialize)]
struct CategoryData {
    name: String,
    name_slug: String,
    has_results: bool,
    model_count: usize,
    /// Unified list of benchmark entries for this category.
    benchmarks: Vec<CategoryBenchmarkEntry>,
}

/// Report template with category data.
#[cfg(not(feature = "renderer-official"))]
#[derive(Template)]
#[template(path = "report.html")]
struct ReportTemplate<'a> {
    generated_at: &'a str,
    models: &'a str,
    models_list: &'a [String],
    token_usage_results: &'a HashMap<String, MinebenchResult>,
    summary: &'a [String],
    category_data: Vec<CategoryData>,
}

/// Official renderer version of the template
#[cfg(feature = "renderer-official")]
#[derive(Template)]
#[template(path = "report-official.html")]
struct ReportTemplate<'a> {
    generated_at: &'a str,
    models: &'a str,
    models_list: &'a [String],
    token_usage_results: &'a HashMap<String, MinebenchResult>,
    summary: &'a [String],
    category_data: Vec<CategoryData>,
    atlas_data_uri: &'a str,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::{Artifact, ScoreUnit};
    use std::collections::BTreeMap;

    fn minebench_test_building(block_type: &str) -> serde_json::Value {
        serde_json::json!({
            "version": "1.0",
            "boxes": [],
            "lines": [],
            "blocks": [{"x": 0, "y": 0, "z": 0, "type": block_type}],
        })
    }

    #[test]
    fn minebench_parser_accepts_direct_building_artifact() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("model-minebench-castle.json");
        std::fs::write(&path, minebench_test_building("stone").to_string()).unwrap();

        let buildings = parse_minebench_buildings(path.to_str().unwrap());
        assert_eq!(buildings.len(), 1);
        assert_eq!(buildings[0].name, "castle");
        assert!(buildings[0].valid_json);
        assert!(buildings[0].json_content.contains("stone"));
        clear_minebench_building_cache();
    }

    #[test]
    fn minebench_aggregate_cache_refreshes_referenced_files() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let castle = temp.path().join("castle.json");
        let aggregate = temp.path().join("aggregate.json");
        std::fs::write(&castle, minebench_test_building("stone").to_string()).unwrap();
        std::fs::write(
            &aggregate,
            serde_json::json!({"models": {"model-A": {"buildings": {
                "castle": {"output_file": "castle.json"}
            }}}})
            .to_string(),
        )
        .unwrap();
        let first = parse_minebench_buildings(aggregate.to_str().unwrap());
        assert!(first[0].json_content.contains("stone"));
        std::fs::write(&castle, minebench_test_building("glass").to_string()).unwrap();
        let second = parse_minebench_buildings(aggregate.to_str().unwrap());
        assert_eq!(second.len(), 1);
        assert!(second[0].json_content.contains("glass"));
        clear_minebench_building_cache();
    }

    #[test]
    fn minebench_parser_accepts_legacy_models_buildings_shape() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("aggregate.json");
        let root = serde_json::json!({
            "models": {"model-A": {"buildings": {
                "castle": minebench_test_building("stone"),
                "dragon": minebench_test_building("glass"),
            }}}
        });
        std::fs::write(&path, root.to_string()).unwrap();

        let buildings = parse_minebench_buildings(path.to_str().unwrap());
        assert_eq!(buildings.len(), 2);
        assert!(buildings.iter().all(|building| building.valid_json));
        assert!(buildings.iter().any(|building| building.name == "castle"));
        assert!(buildings.iter().any(|building| building.name == "dragon"));
        clear_minebench_building_cache();
    }

    #[test]
    fn minebench_parser_reads_path_only_aggregate_entries() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let castle = temp.path().join("model-A-minebench-castle.json");
        let dragon = temp.path().join("model-A-minebench-dragon.json");
        std::fs::write(&castle, minebench_test_building("stone").to_string()).unwrap();
        std::fs::write(&dragon, minebench_test_building("glass").to_string()).unwrap();
        let aggregate = temp.path().join("aggregate.json");
        let root = serde_json::json!({"models": {"model-A": {"buildings": {
            "castle": {"output_file": castle},
            "dragon": {"output_file": dragon},
        }}}});
        std::fs::write(&aggregate, root.to_string()).unwrap();

        let buildings = parse_minebench_buildings(aggregate.to_str().unwrap());
        assert_eq!(buildings.len(), 2);
        assert!(buildings.iter().all(|building| building.valid_json));
        assert!(buildings.iter().any(|building| building.name == "castle"));
        assert!(buildings.iter().any(|building| building.name == "dragon"));

        let relative_aggregate = temp.path().join("relative-aggregate.json");
        std::fs::write(
            &relative_aggregate,
            serde_json::json!({"models": {"model-A": {"buildings": {
                "castle": {"output_file": "model-A-minebench-castle.json"},
                "dragon": {"output_file": "model-A-minebench-dragon.json"}
            }}}})
            .to_string(),
        )
        .unwrap();
        let buildings = parse_minebench_buildings(relative_aggregate.to_str().unwrap());
        assert_eq!(buildings.len(), 2);
        assert!(buildings.iter().all(|building| building.valid_json));

        let legacy_dir = temp.path().join("benchmark_results");
        std::fs::create_dir_all(&legacy_dir).unwrap();
        let legacy_castle = legacy_dir.join("model-A-minebench-castle.json");
        std::fs::write(&legacy_castle, minebench_test_building("stone").to_string()).unwrap();
        let legacy_aggregate = legacy_dir.join("legacy.json");
        std::fs::write(
            &legacy_aggregate,
            serde_json::json!({"models": {"model-A": {"buildings": {
                "castle": {"output_file": "benchmark_results/model-A-minebench-castle.json"}
            }}}})
            .to_string(),
        )
        .unwrap();
        let buildings = parse_minebench_buildings(legacy_aggregate.to_str().unwrap());
        assert_eq!(buildings.len(), 1);
        assert!(buildings[0].valid_json);
        assert_eq!(buildings[0].name, "castle");
        assert!(buildings[0].json_content.contains("stone"));

        let nested_normal = legacy_dir
            .join("benchmark_results")
            .join("model-A-minebench-castle.json");
        std::fs::create_dir_all(nested_normal.parent().unwrap()).unwrap();
        std::fs::write(nested_normal, minebench_test_building("glass").to_string()).unwrap();
        let buildings = parse_minebench_buildings(legacy_aggregate.to_str().unwrap());
        assert_eq!(buildings.len(), 1);
        assert!(buildings[0].json_content.contains("glass"));
        clear_minebench_building_cache();
    }

    #[test]
    fn minebench_result_preserves_shared_inline_output_paths() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let shared = temp.path().join("shared.json");
        std::fs::write(&shared, minebench_test_building("stone").to_string()).unwrap();
        let shared = shared.to_string_lossy().into_owned();
        let raw = serde_json::json!({"per_task": [
            {"passed": true, "categories": ["castle"], "output_file": shared,
             "json_output": minebench_test_building("stone").to_string()},
            {"passed": true, "categories": ["dragon"], "output_file": shared,
             "json_output": minebench_test_building("glass").to_string()}
        ]});
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw,
        };

        let result = to_minebench_result("model-A".to_string(), &input);
        assert_eq!(result.buildings.len(), 2);
        assert!(
            result
                .buildings
                .iter()
                .any(|building| building.name == "castle")
        );
        assert!(
            result
                .buildings
                .iter()
                .any(|building| building.name == "dragon")
        );
        assert!(result.buildings.iter().all(|building| building.valid_json));
        clear_minebench_building_cache();
    }

    #[test]
    fn minebench_outputs_model_container_is_parsed_before_missing_fallback() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let aggregate = temp.path().join("outputs.json");
        std::fs::write(
            &aggregate,
            serde_json::json!({"minebench_outputs": {"M": {
                "castle": minebench_test_building("stone")
            }}})
            .to_string(),
        )
        .unwrap();
        let buildings = parse_minebench_buildings_for_model(aggregate.to_str().unwrap(), None, "M");
        assert_eq!(buildings.len(), 1);
        assert_eq!(buildings[0].name, "castle");
        assert!(buildings[0].valid_json);
        clear_minebench_building_cache();
    }

    #[test]
    fn minebench_shared_artifact_is_filtered_by_model() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let aggregate = temp.path().join("shared.json");
        std::fs::write(
            &aggregate,
            serde_json::json!({"models": {
                "model-A": {"buildings": {"a-one": minebench_test_building("stone")}},
                "model-B": {"buildings": {"b-one": minebench_test_building("glass")}}
            }})
            .to_string(),
        )
        .unwrap();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![Artifact {
                label: "Output".to_string(),
                path: aggregate.to_string_lossy().into_owned(),
                kind: "file".to_string(),
            }],
            diagnostics: vec![],
            raw: serde_json::json!({}),
        };
        let result_b = to_minebench_result("model-B".to_string(), &input);
        assert_eq!(result_b.buildings.len(), 1);
        assert_eq!(result_b.buildings[0].name, "b-one");
        assert!(result_b.buildings[0].json_content.contains("glass"));
        let result_missing = to_minebench_result("model-C".to_string(), &input);
        assert!(
            result_missing
                .buildings
                .iter()
                .all(|building| building.name != "a-one")
        );
        assert!(
            result_missing
                .buildings
                .iter()
                .all(|building| !building.json_content.contains("a-one"))
        );
        clear_minebench_building_cache();
    }

    #[test]
    fn minebench_result_keeps_distinct_missing_artifact_rows() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let castle = temp.path().join("model-A-minebench-castle.json");
        let dragon = temp.path().join("model-A-minebench-dragon.json");
        let raw = serde_json::json!({"per_task": [
            {"passed": false, "categories": ["castle"], "output_file": castle},
            {"passed": false, "categories": ["dragon"], "output_file": dragon}
        ]});
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw,
        };
        let result = to_minebench_result("model-A".to_string(), &input);
        assert_eq!(result.buildings.len(), 2);
        assert!(
            result
                .buildings
                .iter()
                .any(|building| building.name == "castle")
        );
        assert!(
            result
                .buildings
                .iter()
                .any(|building| building.name == "dragon")
        );
        assert!(result.buildings.iter().all(|building| !building.valid_json));
        clear_minebench_building_cache();
    }

    #[test]
    fn minebench_parser_rejects_zero_building_json() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("empty.json");
        std::fs::write(
            &path,
            r#"{"version":"1.0","boxes":[],"lines":[],"blocks":[]}"#,
        )
        .unwrap();

        let buildings = parse_minebench_buildings(path.to_str().unwrap());
        assert_eq!(buildings.len(), 1);
        assert!(!buildings[0].valid_json);
        clear_minebench_building_cache();
    }

    #[test]
    fn minebench_cache_invalidates_when_file_content_changes() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("model-minebench-castle.json");
        std::fs::write(&path, minebench_test_building("stone").to_string()).unwrap();
        let first = parse_minebench_buildings(path.to_str().unwrap());
        assert!(first[0].json_content.contains("stone"));

        // stone and glass have the same length. This guards against caches
        // that only compare path, length, or coarse filesystem timestamps.
        std::fs::write(&path, minebench_test_building("glass").to_string()).unwrap();
        let second = parse_minebench_buildings(path.to_str().unwrap());
        assert!(second[0].json_content.contains("glass"));
        assert!(!second[0].json_content.contains("stone"));
        clear_minebench_building_cache();
    }

    #[test]
    fn minebench_result_reads_all_nested_metadata_artifacts() {
        clear_minebench_building_cache();
        let temp = tempfile::tempdir().unwrap();
        let castle = temp.path().join("model-minebench-castle.json");
        let dragon = temp.path().join("model-minebench-dragon.json");
        std::fs::write(&castle, minebench_test_building("stone").to_string()).unwrap();
        std::fs::write(&dragon, minebench_test_building("glass").to_string()).unwrap();
        let castle = castle.to_string_lossy().into_owned();
        let dragon = dragon.to_string_lossy().into_owned();
        let raw = serde_json::json!({"per_task": [
            {"passed": true, "categories": ["castle"], "metadata": {
                "building": "castle", "output_file": castle,
                "json_output": minebench_test_building("stone").to_string()
            }},
            {"passed": true, "categories": ["dragon"], "metadata": {
                "building": "dragon", "output_file": dragon,
                "json_output": minebench_test_building("glass").to_string()
            }}
        ]});
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw,
        };

        let result = to_minebench_result("model-A".to_string(), &input);
        assert_eq!(result.buildings.len(), 2);
        assert!(result.buildings.iter().all(|building| building.valid_json));
        assert!(
            result
                .buildings
                .iter()
                .any(|building| building.name == "castle")
        );
        assert!(
            result
                .buildings
                .iter()
                .any(|building| building.name == "dragon")
        );
        clear_minebench_building_cache();
    }

    /// Renders the report template with a minebench `json_content` payload that tries to
    /// break out of the `<template>` element and inject a script. Askama's default `{{ }}`
    /// HTML-escaping must prevent the raw breakout from appearing in the output.
    #[cfg(not(feature = "renderer-official"))]
    #[test]
    fn json_content_is_html_escaped_in_template() {
        let malicious = "{\"name\":\"</template><script>alert(1)</script>\"}";
        let building = Building {
            name: "b".into(),
            valid_json: true,
            json_content: malicious.to_string(),
        };
        let mr = MinebenchResult {
            model: "m".into(),
            buildings: vec![building],
            output_tokens: "0".into(),
            thinking_tokens: "0".into(),
        };
        let mut token_usage = HashMap::new();
        token_usage.insert("m".to_string(), mr);

        let tpl = ReportTemplate {
            generated_at: "2026-01-01",
            models: "m",
            models_list: &["m".to_string()],
            token_usage_results: &token_usage,
            summary: &["s".to_string()],
            category_data: vec![CategoryData {
                name: "Creative".into(),
                name_slug: "creative".into(),
                has_results: true,
                model_count: 1,
                benchmarks: vec![CategoryBenchmarkEntry {
                    name: "minebench".into(),
                    display_name: "Minebench".into(),
                    entry_type: BenchmarkEntryType::Minebench,
                    model_results: vec![],
                    breakdowns: vec![],
                    pairwise_rows: vec![],
                }],
            }],
        };
        let html = tpl.render().expect("render");

        // The breakout/injection sequence must NOT appear unescaped.
        assert!(
            !html.contains("</template><script>"),
            "template breakout was not escaped"
        );
        assert!(
            !html.contains("<script>alert(1)</script>"),
            "raw script tag was not escaped"
        );
        // The payload must be HTML-escaped so the browser treats the angle
        // brackets as text, not markup. Askama emits numeric character
        // references (&#60; = '<', &#62; = '>').
        assert!(
            html.contains("&#60;/template&#62;"),
            "template-close token was not HTML-escaped"
        );
        assert!(
            html.contains("&#60;script&#62;"),
            "script open tag was not HTML-escaped"
        );
    }

    /// Regression test for the report-JS stored-XSS fix (Sec M5 / Bug B11).
    ///
    /// The minebench viewer previously built its "no data" / "error loading"
    /// messages with `innerHTML = '...' + buildingName / e.message`, where both
    /// are model-derived strings. A model output reaching a DOM sink lets a
    /// shared static report execute script in the viewer's browser.
    ///
    /// This asserts the rendered template no longer concatenates those
    /// model-derived values into an `innerHTML` assignment, and instead builds
    /// the message with `document.createElement` + `textContent`.
    #[cfg(not(feature = "renderer-official"))]
    #[test]
    fn minebench_js_does_not_innerhtml_model_derived_strings() {
        // Render a minimal report that includes a minebench entry so the
        // viewer <script> block is present in the output.
        let building = Building {
            name: "b".into(),
            valid_json: true,
            json_content: "{}".to_string(),
        };
        let mr = MinebenchResult {
            model: "m".into(),
            buildings: vec![building],
            output_tokens: "0".into(),
            thinking_tokens: "0".into(),
        };
        let mut token_usage = HashMap::new();
        token_usage.insert("m".to_string(), mr);

        let tpl = ReportTemplate {
            generated_at: "2026-01-01",
            models: "m",
            models_list: &["m".to_string()],
            token_usage_results: &token_usage,
            summary: &["s".to_string()],
            category_data: vec![CategoryData {
                name: "Creative".into(),
                name_slug: "creative".into(),
                has_results: true,
                model_count: 1,
                benchmarks: vec![CategoryBenchmarkEntry {
                    name: "minebench".into(),
                    display_name: "Minebench".into(),
                    entry_type: BenchmarkEntryType::Minebench,
                    model_results: vec![],
                    breakdowns: vec![],
                    pairwise_rows: vec![],
                }],
            }],
        };
        let html = tpl.render().expect("render");

        // The model-derived values must never be concatenated into innerHTML.
        assert!(
            !html.contains(
                "innerHTML = '<p style=\"padding:20px;\">No valid build data for ' + buildingName"
            ),
            "buildingName still written via innerHTML"
        );
        assert!(
            !html.contains("+ e.message + '</p>'"),
            "e.message still written via innerHTML"
        );
        // The safe sink must be used instead: build the element, then set textContent.
        assert!(
            html.contains("p.textContent = 'No valid build data for ' + buildingName"),
            "expected textContent sink for buildingName"
        );
        assert!(
            html.contains("p.textContent = 'Error loading build: ' + e.message"),
            "expected textContent sink for e.message"
        );
    }

    #[test]
    fn minebench_token_usage_map_has_one_entry_per_model() {
        // H1 regression: token_usage_results must be a flat
        // HashMap<model, MinebenchResult>. It used to be
        // HashMap<model, HashMap<model, MinebenchResult>> where every outer
        // key mapped to the SAME full inner map, so the template triple-loop
        // produced N² rows and N duplicate DOM ids.
        let input = make_test_report_input(
            "minebench",
            "Minebench",
            BenchmarkCategory::Creative,
            vec![("model-A", 1.0), ("model-B", 2.0)],
        );

        // The same transformation used by HtmlReportGenerator::generate
        let td = input
            .tests
            .get(&TestName::new_unchecked("minebench"))
            .unwrap();
        let token_usage_results: HashMap<String, MinebenchResult> = td
            .model_results
            .iter()
            .map(|(m, br)| (m.clone(), to_minebench_result(m.clone(), br)))
            .collect();

        assert_eq!(
            token_usage_results.len(),
            2,
            "flat map must have exactly one entry per model, got {}",
            token_usage_results.len()
        );
        assert!(token_usage_results.contains_key("model-A"));
        assert!(token_usage_results.contains_key("model-B"));

        // The category entry itself must appear exactly once
        let cat_data = build_category_data_for_cat(&BenchmarkCategory::Creative, &input);
        let minebench_entries: Vec<_> = cat_data
            .benchmarks
            .iter()
            .filter(|b| b.name == "minebench")
            .collect();
        assert_eq!(
            minebench_entries.len(),
            1,
            "minebench entry must appear once"
        );
        assert_eq!(
            minebench_entries[0].model_results.len(),
            2,
            "each model must appear exactly once in the entry"
        );
    }

    // ---- CategoryData tests ----

    fn make_test_report_input(
        bench_name: &str,
        display_name: &str,
        category: BenchmarkCategory,
        models_scores: Vec<(&str, f64)>,
    ) -> ReportInput {
        let mut tests = BTreeMap::new();
        let mut model_results = BTreeMap::new();
        for (model, score) in &models_scores {
            model_results.insert(
                model.to_string(),
                BenchmarkResult {
                    scores: std::collections::BTreeMap::from([(
                        "pass_rate".to_string(),
                        crate::shared::Score::float(*score, ScoreUnit::Percent)
                            .primary(true)
                            .higher_is_better(true),
                    )]),
                    breakdowns: std::collections::BTreeMap::new(),
                    error_classification: std::collections::BTreeMap::new(),
                    artifacts: vec![],
                    diagnostics: vec![],
                    raw: serde_json::json!({}),
                },
            );
        }
        tests.insert(
            TestName::new_unchecked(bench_name),
            TestReportData {
                name: TestName::new_unchecked(bench_name),
                display_name: display_name.to_string(),
                category: category.clone(),
                model_results,
                aggregate: None,
            },
        );
        ReportInput {
            generated_at: "2026-01-01".to_string(),
            models: models_scores.iter().map(|(m, _)| m.to_string()).collect(),
            tests,
            summary: vec![],
            raw_results: serde_json::json!({}),
        }
    }

    #[test]
    fn category_with_results_has_results_true() {
        // Place a benchmark in the Reasoning category
        let input = make_test_report_input(
            "reasoning_bench",
            "Reasoning Bench",
            BenchmarkCategory::Reasoning,
            vec![("model-A", 80.0), ("model-B", 90.0)],
        );

        let cat_data = build_category_data_for_cat(&BenchmarkCategory::Reasoning, &input);

        assert!(
            cat_data.has_results,
            "category with benchmarks should have has_results=true"
        );
        assert!(
            !cat_data.benchmarks.is_empty(),
            "should populate benchmarks list"
        );
        assert_eq!(cat_data.benchmarks.len(), 1);
        assert_eq!(cat_data.benchmarks[0].name, "reasoning_bench");
        assert_eq!(cat_data.benchmarks[0].display_name, "Reasoning Bench");
        assert_eq!(cat_data.benchmarks[0].model_results.len(), 2);
    }

    #[test]
    fn category_with_no_results_has_results_false() {
        // An empty ReportInput has no tests for any category
        let input = ReportInput {
            generated_at: "2026-01-01".to_string(),
            models: vec![],
            tests: BTreeMap::new(),
            summary: vec![],
            raw_results: serde_json::json!({}),
        };

        let cat_data = build_category_data_for_cat(&BenchmarkCategory::Creative, &input);

        assert!(
            !cat_data.has_results,
            "category with no results should have has_results=false"
        );
        assert!(cat_data.benchmarks.is_empty(), "benchmarks should be empty");
    }

    #[test]
    fn kld_not_duplicated_in_similarity_category() {
        // Build a ReportInput with a kld test in the Similarity category
        let mut input = ReportInput {
            generated_at: "2026-01-01".to_string(),
            models: vec!["model-A".to_string(), "model-B".to_string()],
            tests: BTreeMap::new(),
            summary: vec![],
            raw_results: serde_json::json!({}),
        };

        // Create a minimal TestReportData for kld
        let mut model_results = BTreeMap::new();
        for model in &["model-A", "model-B"] {
            let mut scores = std::collections::BTreeMap::new();
            scores.insert(
                "avg_kld_to_others".to_string(),
                crate::shared::Score::float(0.5, crate::shared::ScoreUnit::Ratio),
            );
            model_results.insert(
                model.to_string(),
                crate::shared::BenchmarkResult {
                    scores,
                    breakdowns: std::collections::BTreeMap::new(),
                    error_classification: std::collections::BTreeMap::new(),
                    artifacts: vec![],
                    diagnostics: vec![],
                    raw: serde_json::json!({}),
                },
            );
        }
        let td = TestReportData {
            name: TestName::new_unchecked("kld"),
            display_name: "KLD".to_string(),
            category: BenchmarkCategory::Similarity,
            model_results,
            aggregate: None,
        };
        input.tests.insert(TestName::new_unchecked("kld"), td);

        let cat_data = build_category_data_for_cat(&BenchmarkCategory::Similarity, &input);

        // KLD should produce exactly 1 entry (kld_avg only, since aggregate is None).
        // Before the C1 fix, the trailing `if *cat == Similarity` block would call
        // build_kld_entries a SECOND time, producing 2 kld_avg entries.
        let kld_entries: Vec<_> = cat_data
            .benchmarks
            .iter()
            .filter(|b| b.name.starts_with("kld"))
            .collect();
        assert_eq!(
            kld_entries.len(),
            1,
            "KLD should produce exactly 1 entry (no duplicate), got {}",
            kld_entries.len()
        );
    }

    // ---- P5.3: Structural HTML renderer tests ----

    /// Helper: render a minimal ReportTemplate with a single category containing
    /// the given benchmark entries and return the HTML string.
    #[cfg(not(feature = "renderer-official"))]
    fn render_with_entries(
        entries: Vec<CategoryBenchmarkEntry>,
        category: &BenchmarkCategory,
    ) -> String {
        let mut token_usage = HashMap::new();
        // For minebench, populate token_usage_results with the models from entries
        for entry in &entries {
            if entry.entry_type == BenchmarkEntryType::Minebench {
                for mr in &entry.model_results {
                    token_usage
                        .entry(mr.model.clone())
                        .or_insert_with(|| MinebenchResult {
                            model: mr.model.clone(),
                            buildings: vec![Building {
                                name: "castle".into(),
                                valid_json: true,
                                json_content: "{}".into(),
                            }],
                            output_tokens: "10".into(),
                            thinking_tokens: "5".into(),
                        });
                }
            }
        }
        let models: Vec<String> = entries
            .first()
            .map(|e| e.model_results.iter().map(|m| m.model.clone()).collect())
            .unwrap_or_default();
        let models_str = models.join(", ");

        let tpl = ReportTemplate {
            generated_at: "2026-01-01",
            models: &models_str,
            models_list: &models,
            token_usage_results: &token_usage,
            summary: &[],
            category_data: vec![CategoryData {
                name: category.display().to_string(),
                name_slug: slugify_name(category.display()),
                has_results: !entries.is_empty(),
                model_count: entries
                    .iter()
                    .map(|e| e.model_results.len())
                    .max()
                    .unwrap_or(0),
                benchmarks: entries,
            }],
        };
        tpl.render().expect("render")
    }

    #[cfg(not(feature = "renderer-official"))]
    #[test]
    fn html_standard_entry_produces_expected_dom() {
        let entries = vec![CategoryBenchmarkEntry {
            name: "trivia_qa".to_string(),
            display_name: "TriviaQA".to_string(),
            entry_type: BenchmarkEntryType::Standard,
            model_results: vec![
                CategoryModelResult {
                    model: "model-A".into(),
                    primary_score: "80.0%".into(),
                    primary_score_raw: 80.0,
                    output_tokens: "100".into(),
                    thinking_tokens: "50".into(),
                    breakdown_rows: vec![],
                    best: false,
                },
                CategoryModelResult {
                    model: "model-B".into(),
                    primary_score: "92.0%".into(),
                    primary_score_raw: 92.0,
                    output_tokens: "200".into(),
                    thinking_tokens: "100".into(),
                    breakdown_rows: vec![],
                    best: true,
                },
            ],
            breakdowns: vec![],
            pairwise_rows: vec![],
        }];
        let html = render_with_entries(entries, &BenchmarkCategory::Knowledge);
        // Standard entry DOM markers
        assert!(html.contains("<h3>TriviaQA</h3>"), "display name in h3");
        assert!(html.contains("<th>Model</th>"), "Model header");
        assert!(html.contains("<th>Score</th>"), "Score header");
        assert!(
            html.contains("<th>Output Tokens</th>"),
            "Output Tokens header"
        );
        assert!(
            html.contains("<th>Thinking Tokens</th>"),
            "Thinking Tokens header"
        );
        assert!(
            html.contains("<span class=\"best\">92.0%</span>"),
            "best model marker"
        );
        assert!(html.contains("model-A"), "model-A present");
        assert!(html.contains("model-B"), "model-B present");
    }

    #[cfg(not(feature = "renderer-official"))]
    #[test]
    fn html_kld_pairwise_produces_expected_dom() {
        let entries = vec![CategoryBenchmarkEntry {
            name: "kld_pairwise".to_string(),
            display_name: "KLD Pairwise Comparison".to_string(),
            entry_type: BenchmarkEntryType::KldPairwise,
            model_results: vec![],
            breakdowns: vec![],
            pairwise_rows: vec![CategoryPairwiseRow {
                pair_name: "model-A_vs_model-B".into(),
                avg_kld: 0.5,
                avg_kld_str: "0.500".into(),
            }],
        }];
        let html = render_with_entries(entries, &BenchmarkCategory::Similarity);
        assert!(
            html.contains("<h3>KLD Pairwise Comparison</h3>"),
            "display name"
        );
        assert!(html.contains("<th>Pair</th>"), "Pair header");
        assert!(html.contains("<th>Avg KLD</th>"), "Avg KLD header");
        assert!(html.contains("model-A_vs_model-B"), "pair name present");
        assert!(html.contains("0.500"), "avg KLD value present");
    }

    #[cfg(not(feature = "renderer-official"))]
    #[test]
    fn html_kld_avg_produces_expected_dom() {
        let entries = vec![CategoryBenchmarkEntry {
            name: "kld_avg".to_string(),
            display_name: "KLD Average to Others".to_string(),
            entry_type: BenchmarkEntryType::KldAvg,
            model_results: vec![
                CategoryModelResult {
                    model: "model-A".into(),
                    primary_score: "0.500".into(),
                    primary_score_raw: 0.5,
                    output_tokens: "100".into(),
                    thinking_tokens: "50".into(),
                    breakdown_rows: vec![],
                    best: true, // lower is better for KLD
                },
                CategoryModelResult {
                    model: "model-B".into(),
                    primary_score: "0.700".into(),
                    primary_score_raw: 0.7,
                    output_tokens: "200".into(),
                    thinking_tokens: "100".into(),
                    breakdown_rows: vec![],
                    best: false,
                },
            ],
            breakdowns: vec![],
            pairwise_rows: vec![],
        }];
        let html = render_with_entries(entries, &BenchmarkCategory::Similarity);
        assert!(
            html.contains("<h3>KLD Average to Others</h3>"),
            "display name"
        );
        assert!(html.contains("<th>Model</th>"), "Model header");
        assert!(html.contains("<th>Avg KLD</th>"), "Avg KLD header");
        assert!(
            html.contains("<span class=\"best\">0.500</span>"),
            "best (lowest) model"
        );
    }

    #[cfg(not(feature = "renderer-official"))]
    #[test]
    fn html_minebench_produces_expected_dom() {
        let entries = vec![CategoryBenchmarkEntry {
            name: "minebench".to_string(),
            display_name: "Minebench".to_string(),
            entry_type: BenchmarkEntryType::Minebench,
            model_results: vec![CategoryModelResult {
                model: "model-A".into(),
                primary_score: "\u{2013}".into(),
                primary_score_raw: 0.0,
                output_tokens: "500".into(),
                thinking_tokens: "100".into(),
                breakdown_rows: vec![],
                best: false,
            }],
            breakdowns: vec![],
            pairwise_rows: vec![],
        }];
        let html = render_with_entries(entries, &BenchmarkCategory::Creative);
        // Minebench-specific DOM markers
        assert!(
            html.contains("<h3>Minebench Voxel Builds</h3>"),
            "minebench h3"
        );
        assert!(html.contains("id=\"minebench-table-tab\""), "table tab");
        assert!(html.contains("id=\"minebench-compare-tab\""), "compare tab");
        assert!(html.contains("view-3d-btn"), "3D viewer button");
        assert!(
            html.contains("id=\"single-model-viewer\""),
            "single model viewer"
        );
        assert!(
            html.contains("id=\"viewer-a-container\""),
            "viewer A container"
        );
        assert!(
            html.contains("id=\"viewer-b-container\""),
            "viewer B container"
        );
    }

    #[cfg(not(feature = "renderer-official"))]
    #[test]
    fn html_swebench_produces_expected_dom() {
        let entries = vec![CategoryBenchmarkEntry {
            name: "swe_bench".to_string(),
            display_name: "SWE-Bench Verified".to_string(),
            entry_type: BenchmarkEntryType::SweBench,
            model_results: vec![CategoryModelResult {
                model: "model-A".into(),
                primary_score: "45.0%".into(),
                primary_score_raw: 45.0,
                output_tokens: "5000".into(),
                thinking_tokens: "2000".into(),
                breakdown_rows: vec![],
                best: true,
            }],
            breakdowns: vec![],
            pairwise_rows: vec![],
        }];
        let html = render_with_entries(entries, &BenchmarkCategory::ShortContextCoding);
        assert!(html.contains("<h3>SWE-Bench Verified</h3>"), "display name");
        assert!(html.contains("<th>Model</th>"), "Model header");
        assert!(html.contains("<th>Score</th>"), "Score header");
        assert!(
            html.contains("<th>Output Tokens</th>"),
            "Output Tokens header"
        );
        assert!(
            html.contains("<th>Thinking Tokens</th>"),
            "Thinking Tokens header"
        );
        assert!(
            html.contains("<span class=\"best\">45.0%</span>"),
            "best model marker"
        );
    }

    #[test]
    fn swebench_registry_name_uses_swe_bench_dispatch() {
        for name in [
            "swe_bench",
            "swebench",
            "swebench_verified",
            "swebench_pro",
            "swebench_multilingual",
        ] {
            assert!(
                matches!(entry_type_for(name), BenchmarkEntryType::SweBench),
                "{name} should use the SWE-Bench report path"
            );
        }

        let input = make_test_report_input(
            "swebench",
            "SWE-Bench",
            BenchmarkCategory::LongContextCoding,
            vec![("model-A", 45.0)],
        );
        let category = build_category_data_for_cat(&BenchmarkCategory::LongContextCoding, &input);
        let entry = category
            .benchmarks
            .iter()
            .find(|entry| entry.name == "swebench")
            .expect("swebench entry should be projected");
        assert!(entry.entry_type == BenchmarkEntryType::SweBench);
    }

    #[cfg(not(feature = "renderer-official"))]
    #[test]
    fn html_standard_with_breakdown_produces_breakdown_table() {
        let entries = vec![CategoryBenchmarkEntry {
            name: "mmlu_pro".to_string(),
            display_name: "MMLU-Pro".to_string(),
            entry_type: BenchmarkEntryType::Standard,
            model_results: vec![CategoryModelResult {
                model: "model-A".into(),
                primary_score: "75.0%".into(),
                primary_score_raw: 75.0,
                output_tokens: "100".into(),
                thinking_tokens: "50".into(),
                breakdown_rows: vec![
                    ("Physics".into(), "60.0%".into()),
                    ("Mathematics".into(), "80.0%".into()),
                ],
                best: true,
            }],
            breakdowns: vec![BreakdownTableEntry {
                title: "By Subject".to_string(),
                metric_columns: vec!["accuracy".into(), "instances".into()],
                show_model: true,
                rows: vec![
                    BreakdownTableRow {
                        model: "model-A".into(),
                        row_key: "Physics".into(),
                        values: vec!["60.0%".into(), "1/1".into()],
                    },
                    BreakdownTableRow {
                        model: "model-A".into(),
                        row_key: "Mathematics".into(),
                        values: vec!["80.0%".into(), "2/2".into()],
                    },
                ],
            }],
            pairwise_rows: vec![],
        }];
        let html = render_with_entries(entries, &BenchmarkCategory::Knowledge);
        assert!(html.contains("<h3>MMLU-Pro</h3>"), "display name");
        assert!(html.contains("<h4>By Subject</h4>"), "breakdown title");
        assert!(
            html.contains("<div class=\"breakdown-table\">"),
            "breakdown container"
        );
        assert!(html.contains("Physics"), "Physics category");
        assert!(html.contains("Mathematics"), "Mathematics category");
    }
}
