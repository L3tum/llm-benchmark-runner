use super::categories::get_category_order;
use super::generator::{ReportContext, ReportGenerator};
use super::model::*;
use anyhow::Result;
use std::collections::BTreeMap;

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
                render_test_md(&mut md, test_data);
            }
        }

        // Summary
        if !input.summary.is_empty() {
            md.push_str("\n## Summary\n\n");
            for line in &input.summary {
                md.push_str(&format!("- {}\n", line));
            }
        }

        Ok(md)
    }
}

fn render_test_md(md: &mut String, test_data: &TestReportData) {
    md.push_str(&format!("\n### {}\n\n", test_data.display_name));

    // Generic scores table
    let _models: Vec<String> = test_data.model_results.keys().cloned().collect();
    let primary_scores: Vec<String> = test_data
        .model_results
        .values()
        .filter_map(|br| {
            br.scores
                .values()
                .find(|s| s.primary)
                .map(|s| s.display_value())
        })
        .collect();

    if primary_scores.is_empty() {
        md.push_str("**Score:** N/A\n\n");
    } else {
        // Header row
        md.push_str("| Model | Score |\n");
        md.push_str("| --- | --- |\n");
        md.push('\n');

        // Per-model row
        for (model, br) in &test_data.model_results {
            let score = br
                .scores
                .values()
                .find(|s| s.primary)
                .map(|s| s.display_value())
                .unwrap_or_else(|| "–".into());
            md.push_str(&format!("| {} | {} |\n", model, score));
        }
    }

    // Token usage if available
    let token_metrics = br_token_metrics(&test_data.model_results);
    if !token_metrics.is_empty() {
        md.push_str("\n**Token usage:**\n\n");
        md.push_str("| Model | Output tokens | Thinking tokens |\n");
        md.push_str("| --- | --- | --- |\n");
        for (model, output, thinking) in &token_metrics {
            md.push_str(&format!("| {} | {} | {} |\n", model, output, thinking));
        }
        md.push('\n');
    }

    // Breakdown tables
    if let Some(first_br) = test_data.model_results.values().next() {
        for table in first_br.breakdowns.values() {
            md.push_str(&format!("\n**{}**\n\n", table.title));
            if let Some(first_row_metrics) = table.rows.values().next() {
                let metric_cols: Vec<String> = first_row_metrics.keys().cloned().collect();
                // Header
                md.push_str("| | ");
                md.push_str(&metric_cols.join(" | "));
                md.push_str(" |\n");
                md.push_str("| --- | ");
                md.push_str(
                    &metric_cols
                        .iter()
                        .map(|_| "---")
                        .collect::<Vec<_>>()
                        .join(" | "),
                );
                md.push_str(" |\n");
                // Rows per model
                for model in test_data.model_results.keys() {
                    md.push_str(&format!("| {} |", model));
                    for metrics in table.rows.values() {
                        for (_metric, score) in metric_cols.iter().zip(metrics.values()) {
                            md.push_str(&format!(" {} |", score.display_value()));
                        }
                    }
                    md.push('\n');
                }
            }
            md.push('\n');
        }
    }
}

fn br_token_metrics(
    model_results: &BTreeMap<String, BenchmarkResult>,
) -> Vec<(String, String, String)> {
    model_results
        .iter()
        .map(|(model, br)| {
            let output = br
                .scores
                .get("output_tokens")
                .map(|s| s.display_value())
                .unwrap_or_else(|| "–".into());
            let thinking = br
                .scores
                .get("thinking_tokens")
                .map(|s| s.display_value())
                .unwrap_or_else(|| "–".into());
            (model.clone(), output, thinking)
        })
        .collect()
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
        assert!(output.contains("| Model | Score |"));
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
