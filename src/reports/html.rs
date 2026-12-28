use super::categories::{get_category_order, slugify_name};
use super::generator::{HtmlReport, ReportContext, ReportGenerator};
use super::model::*;
use anyhow::Result;
use askama::Template;
use serde::Serialize;
use std::collections::HashMap;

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

/// A breakdown table (e.g., "By Subject") for a single benchmark.
#[derive(Serialize, Clone)]
pub struct BreakdownTableEntry {
    pub title: String,
    /// Per-model rows in this table.
    pub rows: Vec<BreakdownTableRow>,
}

/// A single row in a breakdown table for a specific model.
#[derive(Serialize, Clone)]
pub struct BreakdownTableRow {
    pub model: String,
    /// Per-category values (e.g., "Mathematics: 65.0%").
    pub categories: Vec<(String, String)>,
}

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
    let best_score = if higher_is_better {
        results
            .iter()
            .map(|r| r.primary_score_raw)
            .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
    } else {
        results
            .iter()
            .map(|r| r.primary_score_raw)
            .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
    };
    let Some(best_score) = best_score else {
        return;
    };
    for r in results {
        r.best = (r.primary_score_raw - best_score).abs() < 1e-9;
    }
}

pub struct HtmlReportGenerator;

impl ReportGenerator for HtmlReportGenerator {
    type Output = String;

    fn generate(&self, ctx: &ReportContext<'_>) -> Result<Self::Output> {
        let input = ctx.input;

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
        "swe_bench" | "swebench_verified" | "swebench_pro" | "swebench_multilingual" => {
            BenchmarkEntryType::SweBench
        }
        _ => BenchmarkEntryType::Standard,
    }
}

/// Build per-model results from a TestReportData for standard benchmarks.
fn build_standard_model_results(td: &TestReportData) -> Vec<CategoryModelResult> {
    let mut results: Vec<CategoryModelResult> = td
        .model_results
        .iter()
        .map(|(model, br)| {
            let (primary_score, primary_raw, _) = br
                .scores
                .iter()
                .find(|(_, s)| s.primary)
                .map(|(_, s)| {
                    let raw = match &s.value {
                        ScoreValue::Float(f) => *f,
                        ScoreValue::Integer(i) => *i as f64,
                        _ => 0.0,
                    };
                    (s.display_value(), raw, s.higher_is_better.unwrap_or(true))
                })
                .unwrap_or_else(|| ("–".to_string(), 0.0, true));

            let output_tokens = br
                .scores
                .get("output_tokens")
                .map(|s| s.display_value())
                .unwrap_or_else(|| "–".into());
            let thinking_tokens = br
                .scores
                .get("thinking_tokens")
                .map(|s| s.display_value())
                .unwrap_or_else(|| "–".into());

            // Extract per-category breakdown rows from breakdowns
            let mut breakdown_rows = Vec::new();
            for table in br.breakdowns.values() {
                for (cat, metrics) in &table.rows {
                    let primary = metrics
                        .iter()
                        .find(|(_, s)| s.primary)
                        .map(|(_, s)| s.display_value());
                    let val = primary.unwrap_or_else(|| {
                        metrics
                            .values()
                            .map(|s| s.display_value())
                            .next()
                            .unwrap_or("–".into())
                    });
                    breakdown_rows.push((cat.clone(), val));
                }
            }

            CategoryModelResult {
                model: model.clone(),
                primary_score,
                primary_score_raw: primary_raw,
                output_tokens,
                thinking_tokens,
                breakdown_rows,
                best: false,
            }
        })
        .collect();

    // Mark best
    let higher = td
        .model_results
        .values()
        .next()
        .and_then(|br| {
            br.scores
                .iter()
                .find(|(_, s)| s.primary)
                .map(|(_, s)| s.higher_is_better.unwrap_or(true))
        })
        .unwrap_or(true);
    mark_best(&mut results, higher);
    results
}

/// Build breakdown table entries from a TestReportData.
fn build_breakdown_tables(td: &TestReportData) -> Vec<BreakdownTableEntry> {
    let mut tables = Vec::new();

    // Collect unique breakdown keys across all models
    let mut all_keys: HashMap<String, String> = HashMap::new(); // key → title
    for br in td.model_results.values() {
        for (bk, table) in &br.breakdowns {
            all_keys
                .entry(bk.clone())
                .or_insert_with(|| table.title.clone());
        }
    }

    for (bk, title) in &all_keys {
        let mut table_entry = BreakdownTableEntry {
            title: title.clone(),
            rows: Vec::new(),
        };

        for (model, br) in &td.model_results {
            if let Some(table) = br.breakdowns.get(bk) {
                let categories: Vec<(String, String)> = table
                    .rows
                    .iter()
                    .map(|(cat, metrics)| {
                        let val = metrics
                            .values()
                            .map(|s| s.display_value())
                            .next()
                            .unwrap_or("–".into());
                        (cat.clone(), val)
                    })
                    .collect();
                table_entry.rows.push(BreakdownTableRow {
                    model: model.clone(),
                    categories,
                });
            }
        }

        if !table_entry.rows.is_empty() {
            tables.push(table_entry);
        }
    }

    tables
}

/// Build KLD-specific entries.
fn build_kld_entries(kld_td: Option<&TestReportData>) -> Vec<CategoryBenchmarkEntry> {
    let mut entries = Vec::new();

    // KLD pairwise
    if let Some(td) = kld_td
        && let Some(agg) = &td.aggregate
        && let Some(table) = agg.breakdowns.get("pairwise_kld")
    {
        let mut pairwise_rows = Vec::new();
        for (row, metrics) in &table.rows {
            if let Some(kld_score) = metrics.get("avg_kld") {
                pairwise_rows.push(CategoryPairwiseRow {
                    pair_name: row.clone(),
                    avg_kld: match &kld_score.value {
                        ScoreValue::Float(f) => *f,
                        _ => 0.0,
                    },
                    avg_kld_str: kld_score.display_value(),
                });
            }
        }
        if !pairwise_rows.is_empty() {
            entries.push(CategoryBenchmarkEntry {
                name: "kld_pairwise".to_string(),
                display_name: "KLD Pairwise Comparison".to_string(),
                entry_type: BenchmarkEntryType::KldPairwise,
                model_results: vec![],
                breakdowns: vec![],
                pairwise_rows,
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
                            .map(|s| s.display_value())
                            .unwrap_or_else(|| "–".into()),
                        thinking_tokens: br
                            .scores
                            .get("thinking_tokens")
                            .map(|s| s.display_value())
                            .unwrap_or_else(|| "–".into()),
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
                            .map(|s| s.display_value())
                            .unwrap_or_else(|| "–".into());
                        let thinking_tokens = br
                            .scores
                            .get("thinking_tokens")
                            .map(|s| s.display_value())
                            .unwrap_or_else(|| "–".into());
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
                    breakdowns: vec![],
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
                        breakdowns: vec![],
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
        name: cat.display().to_string(),
        name_slug: slugify_name(cat.display()),
        has_results,
        benchmarks,
        model_count,
    }
}

// ─── Minebench-specific helper (kept for template compat) ───────────────────

/// Cache of parsed Minebench building data, keyed by file path (P4.5c).
/// Avoids re-reading and re-parsing the same file across multiple report renders.
static MINEBENCH_BUILDING_CACHE: std::sync::OnceLock<
    std::sync::Mutex<HashMap<String, Vec<Building>>>,
> = std::sync::OnceLock::new();

fn minebench_cache() -> &'static std::sync::Mutex<HashMap<String, Vec<Building>>> {
    MINEBENCH_BUILDING_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Parse minebench building data from a JSON file, using a per-path cache.
fn parse_minebench_buildings(output_file: &str) -> Vec<Building> {
    // Check cache first
    if let Ok(guard) = minebench_cache().lock()
        && let Some(cached) = guard.get(output_file)
    {
        return cached.clone();
    }

    let result = if std::path::Path::new(output_file).exists() {
        let raw = std::fs::read_to_string(output_file).unwrap_or_default();
        if let Ok(root) = serde_json::from_str::<serde_json::Value>(&raw) {
            root.get("models")
                .and_then(|m| m.as_object())
                .unwrap_or(&serde_json::Map::new())
                .values()
                .filter_map(|model_data| model_data["buildings"].as_object())
                .flat_map(|buildings| {
                    buildings.iter().map(|(name, building_data)| Building {
                        name: name.clone(),
                        valid_json: building_data["version"].is_string()
                            && building_data["blocks"].is_array(),
                        json_content: building_data.to_string(),
                    })
                })
                .collect()
        } else {
            vec![Building {
                name: "invalid".to_string(),
                valid_json: false,
                json_content: String::new(),
            }]
        }
    } else {
        vec![Building {
            name: "missing".to_string(),
            valid_json: false,
            json_content: String::new(),
        }]
    };

    // Store in cache
    if let Ok(mut guard) = minebench_cache().lock() {
        guard.insert(output_file.to_string(), result.clone());
    }

    result
}

fn to_minebench_result(model: String, br: &BenchmarkResult) -> MinebenchResult {
    let output_tokens = br
        .scores
        .get("output_tokens")
        .map(|s| s.display_value())
        .unwrap_or_else(|| "–".into());
    let thinking_tokens = br
        .scores
        .get("thinking_tokens")
        .map(|s| s.display_value())
        .unwrap_or_else(|| "–".into());
    let output_file = br
        .artifacts
        .iter()
        .find(|a| a.label == "Output")
        .map(|a| a.path.clone())
        .unwrap_or_default();

    let buildings = if output_file.is_empty() {
        vec![Building {
            name: "missing".to_string(),
            valid_json: false,
            json_content: String::new(),
        }]
    } else {
        parse_minebench_buildings(&output_file)
    };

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

impl HtmlReport for HtmlReportGenerator {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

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
                rows: vec![BreakdownTableRow {
                    model: "model-A".into(),
                    categories: vec![
                        ("Physics".into(), "60.0%".into()),
                        ("Mathematics".into(), "80.0%".into()),
                    ],
                }],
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
