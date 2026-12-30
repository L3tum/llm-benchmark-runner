use super::categories::get_category_order;
use super::generator::{ReportContext, ReportGenerator};
#[cfg(test)]
use super::model::{BenchmarkCategory, BenchmarkResult, ReportInput};
use super::model::{
    MetricSchema, ReportTable, Score, TestReportData, project_aggregate_score_table,
    project_aggregate_tables, project_model_breakdown_tables,
};
use anyhow::Result;

pub struct MarkdownReportGenerator;

impl ReportGenerator for MarkdownReportGenerator {
    type Output = String;

    fn generate(&self, ctx: &ReportContext<'_>) -> Result<Self::Output> {
        let input = ctx.input;
        let mut md = String::new();

        // Header
        md.push_str(&format!(
            "# Benchmark Report — {}\n\n**Models:** {}\n",
            input.generated_at,
            input.models.join(", ")
        ));

        // Token usage summary
        // (currently token_usage is not in ReportInput — we'll add it later)

        // Per-category tables
        let categories = get_category_order();
        for cat in categories {
            // Collect tests in this category
            let tests_in_cat: Vec<_> = input
                .tests
                .values()
                .filter(|td| &td.category == cat)
                .collect();
            if tests_in_cat.is_empty() {
                continue;
            }
            md.push_str(&format!("## {}\n", cat.display()));
            for test_data in tests_in_cat {
                render_test_md(&mut md, test_data)?;
            }
        }

        // Summary
        if !input.summary.is_empty() {
            md.push_str("\n## Summary\n\n");
            for line in &input.summary {
                md.push_str(&format!("- {line}\n"));
            }
        }

        Ok(md)
    }
}

fn md_cell(value: &str) -> String {
    value.replace('|', "\\|").replace('\n', " ")
}

fn render_model_scores_md(md: &mut String, schema: &MetricSchema, test_data: &TestReportData) {
    let metric_columns: Vec<&str> = schema.metric_names().collect();
    if metric_columns.is_empty() {
        md.push_str("**Score:** N/A\n\n");
        return;
    }
    if schema.primary_metric().is_none() {
        md.push_str("**Score:** N/A\n\n");
    }

    md.push_str("| Model | ");
    md.push_str(
        &metric_columns
            .iter()
            .map(|name| md_cell(name))
            .collect::<Vec<_>>()
            .join(" | "),
    );
    md.push_str(" |\n");
    md.push_str(&format!(
        "| {} |\n",
        vec!["---"; metric_columns.len() + 1].join(" | ")
    ));

    for (model, result) in &test_data.model_results {
        md.push_str(&format!("| {} |", md_cell(model)));
        for metric in &metric_columns {
            let value = result
                .scores
                .get(*metric)
                .map_or_else(|| "–".to_string(), Score::display_value);
            md.push_str(&format!(" {} |", md_cell(&value)));
        }
        md.push('\n');
    }
    md.push('\n');
}

fn render_report_table_md(md: &mut String, table: &ReportTable) {
    md.push_str(&format!(
        "\n**{}{}**\n\n",
        table.title,
        if table.show_model { "" } else { " (aggregate)" }
    ));
    if table.show_model {
        md.push_str("| Model | Row | ");
    } else {
        md.push_str("| Row | ");
    }
    md.push_str(
        &table
            .metric_columns
            .iter()
            .map(|name| md_cell(name))
            .collect::<Vec<_>>()
            .join(" | "),
    );
    md.push_str(" |\n");
    let column_count = table.metric_columns.len() + usize::from(table.show_model) + 1;
    md.push_str(&format!("| {} |\n", vec!["---"; column_count].join(" | ")));

    for row in &table.rows {
        if table.show_model {
            md.push_str(&format!("| {} |", md_cell(&row.model)));
        } else {
            md.push('|');
        }
        md.push_str(&format!(" {} |", md_cell(&row.row_key)));
        for value in &row.values {
            md.push_str(&format!(" {} |", md_cell(value)));
        }
        md.push('\n');
    }
    md.push('\n');
}

fn render_test_md(md: &mut String, test_data: &TestReportData) -> Result<()> {
    md.push_str(&format!("\n### {}\n\n", test_data.display_name));

    let schema = MetricSchema::for_model_results(&test_data.model_results)?;
    render_model_scores_md(md, &schema, test_data);

    let has_token_metrics = test_data.model_results.values().any(|result| {
        result.scores.contains_key("output_tokens") || result.scores.contains_key("thinking_tokens")
    });
    if has_token_metrics {
        md.push_str("\n**Token usage:**\n\n");
        md.push_str("| Model | Output tokens | Thinking tokens |\n");
        md.push_str("| --- | --- | --- |\n");
        for (model, result) in &test_data.model_results {
            let output = result
                .scores
                .get("output_tokens")
                .map_or_else(|| "–".into(), Score::display_value);
            let thinking = result
                .scores
                .get("thinking_tokens")
                .map_or_else(|| "–".into(), Score::display_value);
            md.push_str(&format!(
                "| {} | {} | {} |\n",
                md_cell(model),
                md_cell(&output),
                md_cell(&thinking)
            ));
        }
        md.push('\n');
    }

    for table in project_model_breakdown_tables(&test_data.model_results) {
        render_report_table_md(md, &table);
    }

    if let Some(aggregate) = &test_data.aggregate {
        if let Some(table) = project_aggregate_score_table(aggregate)? {
            render_report_table_md(md, &table);
        }
        for table in project_aggregate_tables(aggregate) {
            render_report_table_md(md, &table);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::{Score, ScoreUnit, TestName};
    use std::collections::BTreeMap;

    fn sample_report_input() -> ReportInput {
        let mut scores = BTreeMap::new();
        scores.insert(
            "accuracy".to_string(),
            Score::float(85.0, ScoreUnit::Percent).primary(true),
        );
        scores.insert(
            "output_tokens".to_string(),
            Score::integer(1200, ScoreUnit::Tokens),
        );

        let mut model_results = BTreeMap::new();
        model_results.insert(
            "model-a".to_string(),
            BenchmarkResult {
                scores,
                breakdowns: BTreeMap::new(),
                error_classification: BTreeMap::new(),
                artifacts: vec![],
                diagnostics: vec![],
                raw: serde_json::json!({}),
            },
        );

        let mut tests = BTreeMap::new();
        let name = TestName::new_unchecked("math500".to_string());
        tests.insert(
            name,
            TestReportData {
                name: TestName::new_unchecked("math500".to_string()),
                display_name: "MATH-500".to_string(),
                category: BenchmarkCategory::Math,
                model_results,
                aggregate: None,
            },
        );

        ReportInput {
            generated_at: "2025-01-01T00:00:00Z".to_string(),
            models: vec!["model-a".to_string()],
            tests,
            summary: vec!["Overall: 85% accuracy".to_string()],
            raw_results: serde_json::json!({}),
        }
    }

    fn empty_report_input() -> ReportInput {
        ReportInput {
            generated_at: "2025-01-01T00:00:00Z".to_string(),
            models: vec![],
            tests: BTreeMap::new(),
            summary: vec![],
            raw_results: serde_json::json!({}),
        }
    }

    #[test]
    fn test_markdown_populated_snapshot() {
        let input = sample_report_input();
        let generator = MarkdownReportGenerator;
        let output = generator
            .generate(&ReportContext { input: &input })
            .unwrap();

        assert!(output.starts_with("# Benchmark Report — 2025-01-01T00:00:00Z"));
        assert!(output.contains("**Models:** model-a"));
        assert!(output.contains("## Math"));
        assert!(output.contains("### MATH-500"));
        assert!(output.contains("| Model | accuracy | output_tokens |"));
        assert!(output.contains("| model-a | 85.0 |"));
        assert!(output.contains("**Token usage:**"));
        assert!(output.contains("## Summary"));
        assert!(output.contains("- Overall: 85% accuracy"));
    }

    #[test]
    fn test_markdown_empty_snapshot() {
        let input = empty_report_input();
        let generator = MarkdownReportGenerator;
        let output = generator
            .generate(&ReportContext { input: &input })
            .unwrap();

        assert!(output.starts_with("# Benchmark Report — 2025-01-01T00:00:00Z"));
        assert!(output.contains("**Models:**"));
        // No categories, no summary
        assert!(!output.contains("## Math"));
        assert!(!output.contains("## Summary"));
    }

    #[test]
    fn test_markdown_no_primary_score() {
        let mut input = sample_report_input();
        // Remove primary flag
        let name = TestName::new_unchecked("math500".to_string());
        if let Some(td) = input.tests.get_mut(&name)
            && let Some(br) = td.model_results.get_mut("model-a")
        {
            for s in br.scores.values_mut() {
                s.primary = false;
            }
        }
        let generator = MarkdownReportGenerator;
        let output = generator
            .generate(&ReportContext { input: &input })
            .unwrap();
        assert!(output.contains("**Score:** N/A"));
    }
}
