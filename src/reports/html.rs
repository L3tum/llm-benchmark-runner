use super::categories::{get_category_order, slugify_name};
use super::generator::{HtmlReport, ReportContext, ReportGenerator};
use super::model::*;
use anyhow::Result;
use askama::Template;
use serde::Serialize;
use std::collections::HashMap;

mod filters;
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
        let minebench_data = input.tests.get(&TestName::new_unchecked("minebench"));
        let minebench_map: HashMap<String, MinebenchResult> = minebench_data
            .map(|td| {
                td.model_results
                    .iter()
                    .map(|(m, br)| (m.clone(), to_minebench_result(m.clone(), br)))
                    .collect()
            })
            .unwrap_or_default();
        // Build 2D token usage matrix (model x model)
        let token_usage_results: HashMap<String, HashMap<String, MinebenchResult>> = models_list
            .iter()
            .map(|model| {
                let inner = minebench_map
                    .iter()
                    .map(|(m, d)| (m.clone(), d.clone()))
                    .collect();
                (model.clone(), inner)
            })
            .collect();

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

fn build_category_data_for_cat(cat: &BenchmarkCategory, input: &ReportInput) -> CategoryData {
    // Extract per-benchmark test data
    let mmlu_pro_data = input.tests.get(&TestName::new_unchecked("mmlu_pro"));
    let gpqa_data = input.tests.get(&TestName::new_unchecked("gpqa"));
    let aime_data = input.tests.get(&TestName::new_unchecked("aime"));
    let math500_data = input.tests.get(&TestName::new_unchecked("math500"));
    let minebench_data = input.tests.get(&TestName::new_unchecked("minebench"));
    let supergpqa_data = input.tests.get(&TestName::new_unchecked("supergpqa"));
    let coding_eval_data = input.tests.get(&TestName::new_unchecked("coding_eval"));
    let swe_bench_data = input.tests.get(&TestName::new_unchecked("swe_bench"));
    let kld_data = input.tests.get(&TestName::new_unchecked("kld"));

    // Helper: convert generic model results into MMLU-Pro results
    let mmlu_results: Option<Vec<(String, MmluProResult)>> = mmlu_pro_data.map(|td| {
        let mut all_results: Vec<(String, MmluProResult)> = td
            .model_results
            .iter()
            .map(|(m, br)| (m.clone(), to_mmlu_result(br)))
            .collect();
        if let Some((_, best)) = all_results.iter().max_by(|a, b| {
            a.1.accuracy
                .partial_cmp(&b.1.accuracy)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let best_accuracy = best.accuracy;
            for (_, r) in &mut all_results {
                r.best = r.accuracy == best_accuracy;
            }
        }
        all_results
    });
    // GPQA — build with best=false, then mark the best
    let gpqa_results: Option<Vec<(String, GpqaResult)>> = gpqa_data.map(|td| {
        let mut all_results: Vec<(String, GpqaResult)> = td
            .model_results
            .iter()
            .map(|(m, br)| {
                let mut r = to_gpqa_result(br);
                r.best = false;
                (m.clone(), r)
            })
            .collect();
        if let Some((_, best)) = all_results.iter().max_by(|a, b| {
            a.1.accuracy
                .partial_cmp(&b.1.accuracy)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let best_accuracy = best.accuracy;
            for (_, r) in &mut all_results {
                r.best = r.accuracy == best_accuracy;
            }
        }
        all_results
    });
    // SuperGPQA — same logic
    let supergpqa_results: Option<Vec<(String, SuperGpqaResult)>> = supergpqa_data.map(|td| {
        let mut all_results: Vec<(String, SuperGpqaResult)> = td
            .model_results
            .iter()
            .map(|(m, br)| {
                let mut r = to_supergpqa_result(br);
                r.best = false;
                (m.clone(), r)
            })
            .collect();
        if let Some((_, best)) = all_results.iter().max_by(|a, b| {
            a.1.accuracy
                .partial_cmp(&b.1.accuracy)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let best_accuracy = best.accuracy;
            for (_, r) in &mut all_results {
                r.best = r.accuracy == best_accuracy;
            }
        }
        all_results
    });
    // AIME — mark the best
    let aime_results: Option<Vec<(String, AimeResult)>> = aime_data.map(|td| {
        let mut all_results: Vec<(String, AimeResult)> = td
            .model_results
            .iter()
            .map(|(m, br)| (m.clone(), to_aime_result(br)))
            .collect();
        if let Some((_, best)) = all_results.iter().max_by(|a, b| {
            a.1.accuracy
                .partial_cmp(&b.1.accuracy)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let best_accuracy = best.accuracy;
            for (_, r) in &mut all_results {
                r.best = r.accuracy == best_accuracy;
            }
        }
        all_results
    });
    // MATH-500 — mark the best
    let math500_results: Option<Vec<(String, Math500Result)>> = math500_data.map(|td| {
        let mut all_results: Vec<(String, Math500Result)> = td
            .model_results
            .iter()
            .map(|(m, br)| (m.clone(), to_math500_result(br)))
            .collect();
        if let Some((_, best)) = all_results.iter().max_by(|a, b| {
            a.1.accuracy
                .partial_cmp(&b.1.accuracy)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let best_accuracy = best.accuracy;
            for (_, r) in &mut all_results {
                r.best = r.accuracy == best_accuracy;
            }
        }
        all_results
    });
    // Minebench
    let minebench_results: Option<Vec<(String, MinebenchResult)>> = minebench_data.map(|td| {
        td.model_results
            .iter()
            .map(|(m, br)| (m.clone(), to_minebench_result(m.clone(), br)))
            .collect()
    });
    // Coding Eval
    let coding_eval_results: Option<Vec<(String, CodingEvalResult)>> = coding_eval_data.map(|td| {
        let mut all_results: Vec<(String, CodingEvalResult)> = td
            .model_results
            .iter()
            .map(|(m, br)| (m.clone(), to_coding_eval_result(m.clone(), br)))
            .collect();
        if let Some((_, best)) = all_results.iter().max_by(|a, b| {
            a.1.pass_score
                .partial_cmp(&b.1.pass_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let best_score = best.pass_score;
            for (_, r) in &mut all_results {
                r.best = r.pass_score == best_score;
            }
        }
        all_results
    });
    // SWE-Bench
    let swe_bench_results: Option<Vec<(String, SweBenchResult)>> = swe_bench_data.map(|td| {
        let mut all_results: Vec<(String, SweBenchResult)> = td
            .model_results
            .iter()
            .map(|(m, br)| (m.clone(), to_swe_bench_result(m.clone(), br)))
            .collect();
        if let Some((_, best)) = all_results.iter().max_by(|a, b| {
            a.1.resolution_rate
                .partial_cmp(&b.1.resolution_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let best_rate = best.resolution_rate;
            for (_, r) in &mut all_results {
                r.best = r.resolution_rate == best_rate;
            }
        }
        all_results
    });
    // KLD: pairwise + avg
    let kld_pairwise: HashMap<String, KldPairResult> = if let Some(td) = kld_data {
        td.aggregate
            .as_ref()
            .and_then(|agg| agg.breakdowns.get("pairwise_kld"))
            .map(|table| {
                let mut pairs = HashMap::new();
                for (row, metrics) in &table.rows {
                    if let Some(kld_score) = metrics.get("avg_kld") {
                        pairs.insert(
                            row.clone(),
                            KldPairResult {
                                models: vec!["Model A".into(), "Model B".into()],
                                avg_kld: match &kld_score.value {
                                    ScoreValue::Float(f) => *f,
                                    _ => 0.0,
                                },
                                avg_kld_str: kld_score.display_value(),
                                num_prompts_evaluated: 0,
                            },
                        );
                    }
                }
                pairs
            })
            .unwrap_or_default()
    } else {
        HashMap::new()
    };
    let kld_avg_results: Vec<KldAvgResult> = if let Some(td) = kld_data {
        let mut all_results: Vec<KldAvgResult> = td
            .model_results
            .iter()
            .filter_map(|(m, br)| {
                br.scores.get("avg_kld_to_others").map(|score| {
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
                    let avg_kld = match &score.value {
                        ScoreValue::Float(f) => *f,
                        _ => 0.0,
                    };
                    KldAvgResult {
                        model: m.clone(),
                        klds: vec![],
                        avg_kld_to_others: avg_kld,
                        avg_kld_to_others_str: score.display_value(),
                        output_tokens,
                        thinking_tokens,
                        best: false, // will be marked below
                    }
                })
            })
            .collect();
        // For KLD, lower is better — mark the minimum
        if let Some(best) = all_results.iter().min_by(|a, b| {
            a.avg_kld_to_others
                .partial_cmp(&b.avg_kld_to_others)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            let best_kld = best.avg_kld_to_others;
            for r in &mut all_results {
                r.best = r.avg_kld_to_others == best_kld;
            }
        }
        all_results
    } else {
        vec![]
    };

    // Collect dynamic generic benchmarks for this category (any test whose category
    // matches but is not handled by the special-case types above).
    let generic_benchmarks: Vec<CategoryGenericBenchmark> = input
        .tests
        .values()
        .filter_map(|td| {
            if td.category == *cat {
                let name = td.name.0.clone();
                // Skip benchmarks that have their own dedicated struct
                if matches!(
                    name.as_str(),
                    "mmlu_pro"
                        | "gpqa"
                        | "supergpqa"
                        | "aime"
                        | "math500"
                        | "minebench"
                        | "coding_eval"
                        | "swe_bench"
                        | "kld"
                ) {
                    return None;
                }
                let scores = td
                    .model_results
                    .iter()
                    .map(|(model, br)| {
                        let primary = br
                            .scores
                            .iter()
                            .find(|(_, s)| s.primary)
                            .map(|(_, s)| s.display_value());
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
                        CategoryGenericScore {
                            model: model.clone(),
                            primary,
                            output_tokens,
                            thinking_tokens,
                        }
                    })
                    .collect();
                Some(CategoryGenericBenchmark {
                    name,
                    display_name: td.display_name.clone(),
                    scores,
                })
            } else {
                None
            }
        })
        .collect();

    match cat {
        BenchmarkCategory::Knowledge => {
            let has_results = mmlu_results.is_some()
                || gpqa_results.is_some()
                || supergpqa_results.is_some()
                || !generic_benchmarks.is_empty();
            let model_count = mmlu_results
                .as_ref()
                .map(|v: &Vec<(String, MmluProResult)>| v.len())
                .unwrap_or(0)
                .max(
                    gpqa_results
                        .as_ref()
                        .map(|v: &Vec<(String, GpqaResult)>| v.len())
                        .unwrap_or(0),
                )
                .max(supergpqa_results.as_ref().map(|v| v.len()).unwrap_or(0))
                .max(
                    generic_benchmarks
                        .iter()
                        .map(|b| b.scores.len())
                        .max()
                        .unwrap_or(0),
                );
            CategoryData {
                name: cat.display().to_string(),
                name_slug: slugify_name(cat.display()),
                has_results,
                mmlu_pro_results: mmlu_results.unwrap_or_default(),
                gpqa_results: gpqa_results.unwrap_or_default(),
                supergpqa_results: supergpqa_results.unwrap_or_default(),
                aime_results: vec![],
                math500_results: vec![],
                minebench_results: vec![],
                coding_eval_results: vec![],
                swe_bench_results: vec![],
                kld_results: HashMap::new(),
                kld_avg_results: vec![],
                model_count,
                generic_benchmarks,
            }
        }
        BenchmarkCategory::Math => {
            let has_results = aime_results.is_some()
                || math500_results.is_some()
                || !generic_benchmarks.is_empty();
            let model_count = aime_results
                .as_ref()
                .map(|v: &Vec<(String, AimeResult)>| v.len())
                .unwrap_or(0)
                .max(
                    math500_results
                        .as_ref()
                        .map(|v: &Vec<(String, Math500Result)>| v.len())
                        .unwrap_or(0),
                )
                .max(
                    generic_benchmarks
                        .iter()
                        .map(|b| b.scores.len())
                        .max()
                        .unwrap_or(0),
                );
            CategoryData {
                name: cat.display().to_string(),
                name_slug: slugify_name(cat.display()),
                has_results,
                mmlu_pro_results: vec![],
                gpqa_results: vec![],
                supergpqa_results: vec![],
                aime_results: aime_results.unwrap_or_default(),
                math500_results: math500_results.unwrap_or_default(),
                minebench_results: vec![],
                coding_eval_results: vec![],
                swe_bench_results: vec![],
                kld_results: HashMap::new(),
                kld_avg_results: vec![],
                model_count,
                generic_benchmarks,
            }
        }
        BenchmarkCategory::ShortContextCoding => {
            let has_results = coding_eval_results.is_some() || !generic_benchmarks.is_empty();
            let model_count = coding_eval_results
                .as_ref()
                .map(|v| v.len())
                .unwrap_or(0)
                .max(
                    generic_benchmarks
                        .iter()
                        .map(|b| b.scores.len())
                        .max()
                        .unwrap_or(0),
                );
            CategoryData {
                name: cat.display().to_string(),
                name_slug: slugify_name(cat.display()),
                has_results,
                mmlu_pro_results: vec![],
                gpqa_results: vec![],
                supergpqa_results: vec![],
                aime_results: vec![],
                math500_results: vec![],
                minebench_results: vec![],
                coding_eval_results: coding_eval_results.unwrap_or_default(),
                swe_bench_results: vec![],
                kld_results: HashMap::new(),
                kld_avg_results: vec![],
                model_count,
                generic_benchmarks,
            }
        }
        BenchmarkCategory::LongContextCoding => {
            let has_results = swe_bench_results.is_some() || !generic_benchmarks.is_empty();
            let model_count = swe_bench_results
                .as_ref()
                .map(|v| v.len())
                .unwrap_or(0)
                .max(
                    generic_benchmarks
                        .iter()
                        .map(|b| b.scores.len())
                        .max()
                        .unwrap_or(0),
                );
            CategoryData {
                name: cat.display().to_string(),
                name_slug: slugify_name(cat.display()),
                has_results,
                mmlu_pro_results: vec![],
                gpqa_results: vec![],
                supergpqa_results: vec![],
                aime_results: vec![],
                math500_results: vec![],
                minebench_results: vec![],
                coding_eval_results: vec![],
                swe_bench_results: swe_bench_results
                    .map(|v| v.into_iter().map(|(_, r)| r).collect())
                    .unwrap_or_default(),
                kld_results: HashMap::new(),
                kld_avg_results: vec![],
                model_count,
                generic_benchmarks,
            }
        }
        BenchmarkCategory::Creative => {
            let has_results = minebench_results.is_some() || !generic_benchmarks.is_empty();
            let model_count = minebench_results
                .as_ref()
                .map(|v| v.len())
                .unwrap_or(0)
                .max(
                    generic_benchmarks
                        .iter()
                        .map(|b| b.scores.len())
                        .max()
                        .unwrap_or(0),
                );
            CategoryData {
                name: cat.display().to_string(),
                name_slug: slugify_name(cat.display()),
                has_results,
                mmlu_pro_results: vec![],
                gpqa_results: vec![],
                supergpqa_results: vec![],
                aime_results: vec![],
                math500_results: vec![],
                minebench_results: minebench_results.unwrap_or_default(),
                coding_eval_results: vec![],
                swe_bench_results: vec![],
                kld_results: HashMap::new(),
                kld_avg_results: vec![],
                model_count,
                generic_benchmarks,
            }
        }
        BenchmarkCategory::Similarity => {
            let has_results = !kld_pairwise.is_empty()
                || !kld_avg_results.is_empty()
                || !generic_benchmarks.is_empty();
            let model_count = kld_avg_results.len().max(
                generic_benchmarks
                    .iter()
                    .map(|b| b.scores.len())
                    .max()
                    .unwrap_or(0),
            );
            CategoryData {
                name: cat.display().to_string(),
                name_slug: slugify_name(cat.display()),
                has_results,
                mmlu_pro_results: vec![],
                gpqa_results: vec![],
                supergpqa_results: vec![],
                aime_results: vec![],
                math500_results: vec![],
                minebench_results: vec![],
                coding_eval_results: vec![],
                swe_bench_results: vec![],
                kld_results: kld_pairwise,
                kld_avg_results,
                model_count,
                generic_benchmarks,
            }
        }
        BenchmarkCategory::Reasoning
        | BenchmarkCategory::Research
        | BenchmarkCategory::InstructionFollowing
        | BenchmarkCategory::Hallucination
        | BenchmarkCategory::Translation
        | BenchmarkCategory::Safety
        | BenchmarkCategory::Security
        | BenchmarkCategory::ToolUse
        | BenchmarkCategory::StringManipulation => CategoryData {
            name: cat.display().to_string(),
            name_slug: slugify_name(cat.display()),
            has_results: !generic_benchmarks.is_empty(),
            mmlu_pro_results: vec![],
            gpqa_results: vec![],
            supergpqa_results: vec![],
            aime_results: vec![],
            math500_results: vec![],
            minebench_results: vec![],
            coding_eval_results: vec![],
            swe_bench_results: vec![],
            kld_results: HashMap::new(),
            kld_avg_results: vec![],
            model_count: generic_benchmarks
                .iter()
                .map(|b| b.scores.len())
                .max()
                .unwrap_or(0),
            generic_benchmarks,
        },
        BenchmarkCategory::Other(_) => CategoryData {
            name: cat.display().to_string(),
            name_slug: slugify_name(cat.display()),
            has_results: !generic_benchmarks.is_empty(),
            mmlu_pro_results: vec![],
            gpqa_results: vec![],
            supergpqa_results: vec![],
            aime_results: vec![],
            math500_results: vec![],
            minebench_results: vec![],
            coding_eval_results: vec![],
            swe_bench_results: vec![],
            kld_results: HashMap::new(),
            kld_avg_results: vec![],
            model_count: generic_benchmarks
                .iter()
                .map(|b| b.scores.len())
                .max()
                .unwrap_or(0),
            generic_benchmarks,
        },
    }
}

// Conversion helpers

fn to_mmlu_result(br: &BenchmarkResult) -> MmluProResult {
    let accuracy = br
        .scores
        .get("accuracy")
        .map(|s| match &s.value {
            ScoreValue::Float(f) => *f,
            _ => 0.0,
        })
        .unwrap_or(0.0);
    let total_questions = br
        .scores
        .get("total_questions")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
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
    let results_by_subject = br
        .breakdowns
        .get("subjects")
        .map(|table| {
            table
                .rows
                .iter()
                .map(|(name, metrics)| {
                    let acc = metrics
                        .get("accuracy")
                        .map(|s| match &s.value {
                            ScoreValue::Float(f) => *f,
                            _ => 0.0,
                        })
                        .unwrap_or(0.0);
                    let correct = metrics
                        .get("correct")
                        .map(|s| match &s.value {
                            ScoreValue::Integer(i) => *i,
                            _ => 0,
                        })
                        .unwrap_or(0);
                    let wrong = metrics
                        .get("wrong")
                        .map(|s| match &s.value {
                            ScoreValue::Integer(i) => *i,
                            _ => 0,
                        })
                        .unwrap_or(0);
                    (
                        name.clone(),
                        SubjectResult {
                            acc,
                            acc_pct: format!("{:.2}", acc),
                            correct,
                            wrong,
                        },
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    MmluProResult {
        accuracy,
        accuracy_pct: format!("{:.2}", accuracy),
        total_questions,
        output_tokens,
        thinking_tokens,
        results_by_subject,
        best: false,
    }
}

fn to_gpqa_result(br: &BenchmarkResult) -> GpqaResult {
    let accuracy = br
        .scores
        .get("accuracy")
        .map(|s| match &s.value {
            ScoreValue::Float(f) => *f,
            _ => 0.0,
        })
        .unwrap_or(0.0);
    let total_questions = br
        .scores
        .get("total_questions")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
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
    let results_by_subject = br
        .breakdowns
        .get("subjects")
        .map(|table| {
            table
                .rows
                .iter()
                .map(|(name, metrics)| {
                    let acc = metrics
                        .get("accuracy")
                        .map(|s| match &s.value {
                            ScoreValue::Float(f) => *f,
                            _ => 0.0,
                        })
                        .unwrap_or(0.0);
                    let correct = metrics
                        .get("correct")
                        .map(|s| match &s.value {
                            ScoreValue::Integer(i) => *i,
                            _ => 0,
                        })
                        .unwrap_or(0);
                    let wrong = metrics
                        .get("wrong")
                        .map(|s| match &s.value {
                            ScoreValue::Integer(i) => *i,
                            _ => 0,
                        })
                        .unwrap_or(0);
                    (
                        name.clone(),
                        SubjectResult {
                            acc,
                            acc_pct: format!("{:.2}", acc),
                            correct,
                            wrong,
                        },
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    GpqaResult {
        accuracy,
        accuracy_pct: format!("{:.2}", accuracy),
        total_questions,
        output_tokens,
        thinking_tokens,
        results_by_subject,
        best: false,
    }
}

fn to_supergpqa_result(br: &BenchmarkResult) -> SuperGpqaResult {
    let accuracy = br
        .scores
        .get("accuracy")
        .map(|s| match &s.value {
            ScoreValue::Float(f) => *f,
            _ => 0.0,
        })
        .unwrap_or(0.0);
    let total_questions = br
        .scores
        .get("total_questions")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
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

    // Extract all four breakdown tables
    let build_table = |table_opt: Option<&BreakdownTable>| {
        table_opt
            .map(|table| {
                table
                    .rows
                    .iter()
                    .map(|(name, metrics)| {
                        let acc = metrics
                            .get("accuracy")
                            .map(|s| match &s.value {
                                ScoreValue::Float(f) => *f,
                                _ => 0.0,
                            })
                            .unwrap_or(0.0);
                        let correct = metrics
                            .get("correct")
                            .map(|s| match &s.value {
                                ScoreValue::Integer(i) => *i,
                                _ => 0,
                            })
                            .unwrap_or(0);
                        let wrong = metrics
                            .get("wrong")
                            .map(|s| match &s.value {
                                ScoreValue::Integer(i) => *i,
                                _ => 0,
                            })
                            .unwrap_or(0);
                        (
                            name.clone(),
                            SubjectResult {
                                acc,
                                acc_pct: format!("{:.2}", acc),
                                correct,
                                wrong,
                            },
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    let results_by_discipline = build_table(br.breakdowns.get("discipline"));
    let results_by_field = build_table(br.breakdowns.get("field"));
    let results_by_subfield = build_table(br.breakdowns.get("subfield"));
    let results_by_difficulty = build_table(br.breakdowns.get("difficulty"));

    SuperGpqaResult {
        accuracy,
        accuracy_pct: format!("{:.2}", accuracy),
        total_questions,
        output_tokens,
        thinking_tokens,
        results_by_discipline,
        results_by_field,
        results_by_subfield,
        results_by_difficulty,
        best: false,
    }
}

fn to_aime_result(br: &BenchmarkResult) -> AimeResult {
    let accuracy = br
        .scores
        .get("accuracy")
        .map(|s| match &s.value {
            ScoreValue::Float(f) => *f,
            _ => 0.0,
        })
        .unwrap_or(0.0);
    let total_questions = br
        .scores
        .get("total_questions")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
    let correct = br
        .scores
        .get("correct")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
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
    AimeResult {
        accuracy,
        accuracy_pct: format!("{:.2}", accuracy),
        total_questions,
        output_tokens,
        thinking_tokens,
        correct,
        best: false,
    }
}

fn to_math500_result(br: &BenchmarkResult) -> Math500Result {
    let accuracy = br
        .scores
        .get("accuracy")
        .map(|s| match &s.value {
            ScoreValue::Float(f) => *f,
            _ => 0.0,
        })
        .unwrap_or(0.0);
    let total_questions = br
        .scores
        .get("total_questions")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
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
    let results_by_subject = br
        .breakdowns
        .get("subjects")
        .map(|table| {
            table
                .rows
                .iter()
                .map(|(name, metrics)| {
                    let acc = metrics
                        .get("accuracy")
                        .map(|s| match &s.value {
                            ScoreValue::Float(f) => *f,
                            _ => 0.0,
                        })
                        .unwrap_or(0.0);
                    let correct = metrics
                        .get("correct")
                        .map(|s| match &s.value {
                            ScoreValue::Integer(i) => *i,
                            _ => 0,
                        })
                        .unwrap_or(0);
                    let wrong = metrics
                        .get("wrong")
                        .map(|s| match &s.value {
                            ScoreValue::Integer(i) => *i,
                            _ => 0,
                        })
                        .unwrap_or(0);
                    (
                        name.clone(),
                        SubjectResult {
                            acc,
                            acc_pct: format!("{:.2}", acc),
                            correct,
                            wrong,
                        },
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    Math500Result {
        accuracy,
        accuracy_pct: format!("{:.2}", accuracy),
        total_questions,
        output_tokens,
        thinking_tokens,
        results_by_subject,
        best: false,
    }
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

    // Read and parse multi-building output
    let buildings = if !output_file.is_empty() && std::path::Path::new(&output_file).exists() {
        let raw = std::fs::read_to_string(&output_file).unwrap_or_default();
        if let Ok(root) = serde_json::from_str::<serde_json::Value>(&raw) {
            // Expected structure: models -> model_name -> buildings -> building_name -> {version, blocks}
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
            // Invalid JSON — one building with nothing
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

    MinebenchResult {
        model,
        buildings,
        output_tokens,
        thinking_tokens,
    }
}

fn to_coding_eval_result(model: String, br: &BenchmarkResult) -> CodingEvalResult {
    let pass_score = br
        .scores
        .get("pass_at_1")
        .map(|s| match &s.value {
            ScoreValue::Float(f) => *f,
            _ => 0.0,
        })
        .unwrap_or(0.0);
    let passed = br
        .scores
        .get("passed")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
    let total_questions = br
        .scores
        .get("total_questions")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
    let timeout_count = br
        .scores
        .get("timeout_count")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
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
    let results_by_taskset = br
        .breakdowns
        .get("tasksets")
        .map(|table| {
            table
                .rows
                .iter()
                .map(|(taskset, metrics)| {
                    let pass_at_1 = metrics
                        .get("pass@1")
                        .map(|s| s.display_value())
                        .unwrap_or_else(|| "–".into());
                    let pass_at_2 = metrics
                        .get("pass@2")
                        .map(|s| s.display_value())
                        .unwrap_or_else(|| "–".into());
                    let pass_at_3 = metrics
                        .get("pass@3")
                        .map(|s| s.display_value())
                        .unwrap_or_else(|| "–".into());
                    let passed = metrics
                        .get("passed")
                        .map(|s| match &s.value {
                            ScoreValue::Integer(i) => *i,
                            _ => 0,
                        })
                        .unwrap_or(0);
                    let total = metrics
                        .get("total")
                        .map(|s| match &s.value {
                            ScoreValue::Integer(i) => *i,
                            _ => 0,
                        })
                        .unwrap_or(0);
                    (
                        taskset.clone(),
                        CodingEvalTasksetResult {
                            pass_at_1_pct: pass_at_1,
                            pass_at_2_pct: pass_at_2,
                            pass_at_3_pct: pass_at_3,
                            passed,
                            total,
                            timeout_count: 0,
                            skipped_later_attempts: 0,
                        },
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    let failures: Vec<FailureResult> = br
        .diagnostics
        .iter()
        .map(|d| {
            let mut parts = d.message.split(": ");
            let (taskset, rest) = (
                parts.next().unwrap_or("").to_string(),
                parts.next().unwrap_or("").to_string(),
            );
            let (task_id, error) = if let Some(idx) = rest.find(" (") {
                (rest[..idx].to_string(), rest[idx..].to_string())
            } else {
                (rest.clone(), rest)
            };
            FailureResult {
                taskset,
                task_id: task_id.trim().to_string(),
                entry_point: String::new(),
                error_summary: error.trim().to_string(),
            }
        })
        .collect();
    CodingEvalResult {
        model,
        pass_score,
        pass_at_1_pct: format!("{:.2}", pass_score * 100.0),
        pass_at_2_pct: String::new(),
        pass_at_3_pct: String::new(),
        passed,
        total_questions,
        timeout_count,
        skipped_later_attempts: 0,
        output_tokens,
        thinking_tokens,
        results_by_taskset,
        failures,
        best: false,
    }
}

fn to_swe_bench_result(model: String, br: &BenchmarkResult) -> SweBenchResult {
    let resolution_rate = br
        .scores
        .get("resolution_rate")
        .map(|s| match &s.value {
            ScoreValue::Float(f) => *f,
            _ => 0.0,
        })
        .unwrap_or(0.0);
    let resolved = br
        .scores
        .get("resolved")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
    let total_questions = br
        .scores
        .get("total_questions")
        .map(|s| match &s.value {
            ScoreValue::Integer(i) => *i,
            _ => 0,
        })
        .unwrap_or(0);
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
    let error_summary = br
        .diagnostics
        .iter()
        .map(|d| d.message.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    SweBenchResult {
        model,
        dataset: String::new(), // not available from generic model
        resolved,
        total_questions,
        resolution_rate,
        resolution_rate_pct: format!("{:.2}", resolution_rate),
        output_tokens,
        thinking_tokens,
        harness_passed: true,
        error_summary,
        best: false,
    }
}

// Struct definitions below

/// Per-subject result breakdown
#[derive(Serialize, Clone)]
struct SubjectResult {
    acc: f64,
    acc_pct: String,
    correct: i64,
    wrong: i64,
}

/// Strongly-typed MMLU-Pro result for template
#[derive(Serialize, Clone)]
struct MmluProResult {
    accuracy: f64,
    accuracy_pct: String,
    total_questions: i64,
    output_tokens: String,
    thinking_tokens: String,
    results_by_subject: HashMap<String, SubjectResult>,
    best: bool,
}

/// Strongly-typed GPQA result
#[derive(Serialize, Clone)]
struct GpqaResult {
    accuracy: f64,
    accuracy_pct: String,
    total_questions: i64,
    output_tokens: String,
    thinking_tokens: String,
    results_by_subject: HashMap<String, SubjectResult>,
    best: bool,
}

/// Strongly-typed SuperGPQA result with multiple breakdown tables
#[derive(Serialize, Clone)]
struct SuperGpqaResult {
    accuracy: f64,
    accuracy_pct: String,
    total_questions: i64,
    output_tokens: String,
    thinking_tokens: String,
    results_by_discipline: HashMap<String, SubjectResult>,
    results_by_field: HashMap<String, SubjectResult>,
    results_by_subfield: HashMap<String, SubjectResult>,
    results_by_difficulty: HashMap<String, SubjectResult>,
    best: bool,
}

/// Strongly-typed AIME result
#[derive(Serialize, Clone)]
struct AimeResult {
    accuracy: f64,
    accuracy_pct: String,
    total_questions: i64,
    output_tokens: String,
    thinking_tokens: String,
    correct: i64,
    best: bool,
}

/// Strongly-typed MATH-500 result
#[derive(Serialize, Clone)]
struct Math500Result {
    accuracy: f64,
    accuracy_pct: String,
    total_questions: i64,
    output_tokens: String,
    thinking_tokens: String,
    results_by_subject: HashMap<String, SubjectResult>,
    best: bool,
}

/// KLD pairwise result
#[derive(Serialize, Clone)]
struct KldPairResult {
    models: Vec<String>,
    avg_kld: f64,
    avg_kld_str: String,
    num_prompts_evaluated: i64,
}

/// KLD average-to-others result
#[derive(Serialize, Clone)]
struct KldAvgResult {
    model: String,
    klds: Vec<f64>,
    avg_kld_to_others: f64,
    avg_kld_to_others_str: String,
    output_tokens: String,
    thinking_tokens: String,
    best: bool,
}

/// Single building within a minebench result
#[derive(Serialize, Clone)]
struct Building {
    name: String,
    valid_json: bool,
    json_content: String,
}

/// Strongly-typed Minebench result
#[derive(Serialize, Clone)]
struct MinebenchResult {
    model: String,
    buildings: Vec<Building>,
    output_tokens: String,
    thinking_tokens: String,
}

/// Coding eval taskset-level result
#[derive(Serialize, Clone)]
struct CodingEvalTasksetResult {
    pass_at_1_pct: String,
    pass_at_2_pct: String,
    pass_at_3_pct: String,
    passed: i64,
    total: i64,
    timeout_count: i64,
    skipped_later_attempts: i64,
}

/// Strongly-typed Coding Eval result
#[derive(Serialize, Clone)]
struct CodingEvalResult {
    model: String,
    pass_score: f64,
    pass_at_1_pct: String,
    pass_at_2_pct: String,
    pass_at_3_pct: String,
    passed: i64,
    total_questions: i64,
    timeout_count: i64,
    skipped_later_attempts: i64,
    output_tokens: String,
    thinking_tokens: String,
    results_by_taskset: HashMap<String, CodingEvalTasksetResult>,
    failures: Vec<FailureResult>,
    best: bool,
}

/// Failure summary
#[derive(Serialize, Clone)]
struct FailureResult {
    taskset: String,
    task_id: String,
    entry_point: String,
    error_summary: String,
}

/// SWE-Bench result
#[derive(Serialize, Clone)]
struct SweBenchResult {
    model: String,
    dataset: String,
    resolved: i64,
    total_questions: i64,
    resolution_rate: f64,
    resolution_rate_pct: String,
    output_tokens: String,
    thinking_tokens: String,
    harness_passed: bool,
    error_summary: String,
    best: bool,
}

/// Per-category data for the template.
#[derive(Serialize)]
struct CategoryData {
    name: String,
    name_slug: String,
    has_results: bool,
    model_count: usize,
    mmlu_pro_results: Vec<(String, MmluProResult)>,
    gpqa_results: Vec<(String, GpqaResult)>,
    supergpqa_results: Vec<(String, SuperGpqaResult)>,
    aime_results: Vec<(String, AimeResult)>,
    math500_results: Vec<(String, Math500Result)>,
    minebench_results: Vec<(String, MinebenchResult)>,
    coding_eval_results: Vec<(String, CodingEvalResult)>,
    swe_bench_results: Vec<SweBenchResult>,
    kld_results: HashMap<String, KldPairResult>,
    kld_avg_results: Vec<KldAvgResult>,
    /// Dynamically-discovered benchmarks that don't have dedicated template structs.
    generic_benchmarks: Vec<CategoryGenericBenchmark>,
}

/// Generic benchmark entry for categories without a dedicated template struct.
#[derive(Serialize, Clone)]
struct CategoryGenericBenchmark {
    name: String,
    display_name: String,
    scores: Vec<CategoryGenericScore>,
}

/// Generic per-model score for dynamically-discovered benchmarks.
#[derive(Serialize, Clone)]
struct CategoryGenericScore {
    model: String,
    primary: Option<String>,
    output_tokens: String,
    thinking_tokens: String,
}

/// Report template with category data.
#[cfg(not(feature = "renderer-official"))]
#[derive(Template)]
#[template(path = "report.html")]
struct ReportTemplate<'a> {
    generated_at: &'a str,
    models: &'a str,
    models_list: &'a [String],
    token_usage_results: &'a HashMap<String, HashMap<String, MinebenchResult>>,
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
    token_usage_results: &'a HashMap<String, HashMap<String, MinebenchResult>>,
    summary: &'a [String],
    category_data: Vec<CategoryData>,
    atlas_data_uri: &'a str,
}

impl HtmlReport for HtmlReportGenerator {}

#[cfg(all(test, not(feature = "renderer-official")))]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Renders the report template with a minebench `json_content` payload that tries to
    /// break out of the `<template>` element and inject a script. Askama's default `{{ }}`
    /// HTML-escaping must prevent the raw breakout from appearing in the output.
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
        let token_usage = HashMap::new();

        let tpl = ReportTemplate {
            generated_at: "2026-01-01",
            models: "m",
            models_list: &["m".to_string()],
            token_usage_results: &token_usage,
            summary: &["s".to_string()],
            category_data: vec![CategoryData {
                name: "minebench".into(),
                name_slug: "minebench".into(),
                has_results: true,
                model_count: 1,
                mmlu_pro_results: vec![],
                gpqa_results: vec![],
                supergpqa_results: vec![],
                aime_results: vec![],
                math500_results: vec![],
                minebench_results: vec![("m".to_string(), mr)],
                coding_eval_results: vec![],
                swe_bench_results: vec![],
                kld_results: HashMap::new(),
                kld_avg_results: vec![],
                generic_benchmarks: vec![],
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
        // Place a benchmark in the Reasoning category (uses generic path only)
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
            !cat_data.generic_benchmarks.is_empty(),
            "should populate generic benchmarks list"
        );
        assert_eq!(cat_data.generic_benchmarks.len(), 1);
        assert_eq!(cat_data.generic_benchmarks[0].name, "reasoning_bench");
        assert_eq!(
            cat_data.generic_benchmarks[0].display_name,
            "Reasoning Bench"
        );
        assert_eq!(cat_data.generic_benchmarks[0].scores.len(), 2);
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
        assert!(
            cat_data.generic_benchmarks.is_empty(),
            "generic benchmarks should be empty"
        );
    }
}
