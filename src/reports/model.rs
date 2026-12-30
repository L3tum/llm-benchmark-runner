//! Report-specific data types.
//!
//! Shared types (`BenchmarkResult`, `TaskResult`, Score, etc.) are defined in
//! `crate::shared` and re-exported here for backward compatibility.
//! New code should import from `crate::shared` directly.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

// Backward-compatible re-exports — prefer `crate::shared::*` for new code.
pub use crate::shared::{
    Artifact, BenchmarkCategory, BenchmarkResult, BreakdownTable, Diagnostic, Score, ScoreUnit,
    ScoreValue, TaskResult, TestAggregate, TestName,
};

#[derive(Clone, Debug)]
struct MetricDefinition {
    unit: ScoreUnit,
    higher_is_better: Option<bool>,
}

/// Explicit metric schema shared by report projections.
///
/// A benchmark may have at most one primary metric, and every model must use
/// the same primary metric name. Metric definitions are also checked for
/// consistent units and directionality so projections never have to guess by
/// map position.
#[derive(Clone, Debug, Default)]
pub struct MetricSchema {
    definitions: BTreeMap<String, MetricDefinition>,
    primary_metric: Option<String>,
}

impl MetricSchema {
    pub fn for_model_results(model_results: &BTreeMap<String, BenchmarkResult>) -> Result<Self> {
        Self::from_score_maps(
            model_results
                .iter()
                .map(|(model, result)| (model.as_str(), &result.scores)),
        )
    }

    pub fn from_score_maps<'a>(
        score_maps: impl IntoIterator<Item = (&'a str, &'a BTreeMap<String, Score>)>,
    ) -> Result<Self> {
        let mut schema = Self::default();
        let mut primary_metrics = BTreeSet::new();

        for (label, scores) in score_maps {
            let mut local_primary_metrics = BTreeSet::new();
            for (name, score) in scores {
                if score.primary {
                    local_primary_metrics.insert(name.clone());
                }

                if let Some(definition) = schema.definitions.get_mut(name) {
                    if definition.unit != score.unit {
                        bail!(
                            "metric '{name}' for '{label}' has inconsistent units: {:?} vs {:?}",
                            definition.unit,
                            score.unit
                        );
                    }
                    if let (Some(existing), Some(incoming)) =
                        (definition.higher_is_better, score.higher_is_better)
                        && existing != incoming
                    {
                        bail!("metric '{name}' for '{label}' has inconsistent directionality");
                    }
                    if definition.higher_is_better.is_none() {
                        definition.higher_is_better = score.higher_is_better;
                    }
                } else {
                    schema.definitions.insert(
                        name.clone(),
                        MetricDefinition {
                            unit: score.unit.clone(),
                            higher_is_better: score.higher_is_better,
                        },
                    );
                }
            }

            if local_primary_metrics.len() > 1 {
                bail!(
                    "benchmark '{label}' has multiple primary metrics: {}",
                    local_primary_metrics
                        .into_iter()
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            primary_metrics.extend(local_primary_metrics);
        }

        if primary_metrics.len() > 1 {
            bail!(
                "models use conflicting primary metrics: {}",
                primary_metrics.into_iter().collect::<Vec<_>>().join(", ")
            );
        }
        schema.primary_metric = primary_metrics.into_iter().next();
        Ok(schema)
    }

    #[must_use]
    pub fn primary_metric(&self) -> Option<&str> {
        self.primary_metric.as_deref()
    }

    /// Metric names with the primary metric first, followed by sorted names.
    pub fn metric_names(&self) -> impl Iterator<Item = &str> {
        let primary = self.primary_metric.as_deref();
        self.primary_metric.iter().map(String::as_str).chain(
            self.definitions
                .keys()
                .map(String::as_str)
                .filter(move |name| Some(*name) != primary),
        )
    }

    #[must_use]
    pub fn primary_higher_is_better(&self) -> Option<bool> {
        self.primary_metric
            .as_ref()
            .and_then(|name| self.definitions.get(name))
            .and_then(|definition| definition.higher_is_better)
    }

    #[must_use]
    pub fn primary_score<'a>(
        &self,
        scores: &'a BTreeMap<String, Score>,
    ) -> Option<(&'a str, &'a Score)> {
        let primary = self.primary_metric.as_deref()?;
        let (name, score) = scores.get_key_value(primary)?;
        score.primary.then_some((name.as_str(), score))
    }
}

/// Resolve the primary metric for a converted result.
///
/// Most benchmarks are unambiguous when exactly one score is marked primary.
/// Minebench historically also retained its generic accuracy score, so its
/// explicit schema selects `valid_json`; KLD explicitly selects its execution
/// count. Ambiguous generic results are rejected rather than silently projected
/// by `BTreeMap` order.
pub fn normalize_primary_metrics(benchmark_name: &str, result: &mut BenchmarkResult) -> Result<()> {
    let explicit_primary = match benchmark_name {
        "minebench" => Some("valid_json"),
        crate::benchmarks::BENCHMARK_KLD => Some("num_prompts_evaluated"),
        _ => None,
    };

    if let Some(primary) = explicit_primary {
        if !result.scores.contains_key(primary) {
            bail!("benchmark '{benchmark_name}' is missing explicit primary metric '{primary}'");
        }
        for (name, score) in &mut result.scores {
            score.primary = name == primary;
        }
        return Ok(());
    }

    let primary_metrics: Vec<&String> = result
        .scores
        .iter()
        .filter(|(_, score)| score.primary)
        .map(|(name, _)| name)
        .collect();
    if primary_metrics.len() > 1 {
        bail!(
            "benchmark '{benchmark_name}' has multiple primary metrics: {}",
            primary_metrics
                .into_iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    Ok(())
}

/// Lightweight, owned display projection for a breakdown or aggregate table.
/// Values are looked up by row and metric name; no positional zipping is used.
#[derive(Clone, Debug, Serialize)]
pub struct ReportTable {
    pub title: String,
    pub metric_columns: Vec<String>,
    pub show_model: bool,
    pub rows: Vec<ReportTableRow>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReportTableRow {
    pub model: String,
    pub row_key: String,
    pub values: Vec<String>,
}

fn project_report_table<'a>(
    table_key: &str,
    tables: Vec<(Option<&'a str>, Option<&'a BreakdownTable>)>,
    show_model: bool,
) -> Option<ReportTable> {
    let mut metric_columns = BTreeSet::new();
    let mut row_keys = BTreeSet::new();
    let mut title = None;

    for (_, table) in &tables {
        let Some(table) = table else {
            continue;
        };
        title.get_or_insert_with(|| table.title.clone());
        row_keys.extend(table.rows.keys().cloned());
        for metrics in table.rows.values() {
            metric_columns.extend(metrics.keys().cloned());
        }
    }

    if row_keys.is_empty() || metric_columns.is_empty() {
        return None;
    }

    let metric_columns: Vec<String> = metric_columns.into_iter().collect();
    let mut rows = Vec::new();
    for (model, table) in tables {
        for row_key in &row_keys {
            let values = metric_columns
                .iter()
                .map(|metric| {
                    table
                        .and_then(|table| table.rows.get(row_key))
                        .and_then(|metrics| metrics.get(metric))
                        .map_or_else(|| "–".to_string(), Score::display_value)
                })
                .collect();
            rows.push(ReportTableRow {
                model: model.unwrap_or_default().to_string(),
                row_key: row_key.clone(),
                values,
            });
        }
    }

    Some(ReportTable {
        title: title.unwrap_or_else(|| table_key.to_string()),
        metric_columns,
        show_model,
        rows,
    })
}

/// Project every model's breakdowns into aligned tables with the union of row
/// keys and metric keys. Missing tables/rows/metrics are rendered as dashes.
#[must_use]
pub fn project_model_breakdown_tables(
    model_results: &BTreeMap<String, BenchmarkResult>,
) -> Vec<ReportTable> {
    let table_keys: BTreeSet<String> = model_results
        .values()
        .flat_map(|result| result.breakdowns.keys().cloned())
        .collect();

    table_keys
        .into_iter()
        .filter_map(|table_key| {
            let tables = model_results
                .iter()
                .map(|(model, result)| (Some(model.as_str()), result.breakdowns.get(&table_key)))
                .collect();
            project_report_table(&table_key, tables, true)
        })
        .collect()
}

/// Project aggregate scores as a single-row table using the same explicit
/// metric schema as model scores.
pub fn project_aggregate_score_table(aggregate: &TestAggregate) -> Result<Option<ReportTable>> {
    if aggregate.scores.is_empty() {
        return Ok(None);
    }
    let schema = MetricSchema::from_score_maps([("aggregate", &aggregate.scores)])?;
    let metric_columns: Vec<String> = schema.metric_names().map(ToOwned::to_owned).collect();
    let values = metric_columns
        .iter()
        .map(|metric| aggregate.scores[metric].display_value())
        .collect();
    Ok(Some(ReportTable {
        title: "Aggregate Metrics".to_string(),
        metric_columns,
        show_model: false,
        rows: vec![ReportTableRow {
            model: String::new(),
            row_key: "Aggregate".to_string(),
            values,
        }],
    }))
}

/// Project aggregate breakdowns directly, without a per-model intermediate.
#[must_use]
pub fn project_aggregate_tables(aggregate: &TestAggregate) -> Vec<ReportTable> {
    aggregate
        .breakdowns
        .iter()
        .filter_map(|(table_key, table)| {
            project_report_table(table_key, vec![(None, Some(table))], false)
        })
        .collect()
}

/// Full report data for a single benchmark.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TestReportData {
    pub name: TestName,
    pub display_name: String,
    pub category: BenchmarkCategory,
    pub model_results: BTreeMap<String, BenchmarkResult>,
    pub aggregate: Option<TestAggregate>,
}

/// Top-level report input containing all benchmark results.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReportInput {
    pub generated_at: String,
    pub models: Vec<String>,
    pub tests: BTreeMap<TestName, TestReportData>,
    pub summary: Vec<String>,
    /// Raw JSON for backwards compatibility and custom renderers.
    pub raw_results: Value,
}
