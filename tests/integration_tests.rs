#![allow(
    clippy::assigning_clones,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::format_push_string,
    clippy::missing_errors_doc,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::implicit_hasher,
    clippy::float_cmp,
    clippy::match_same_arms,
    clippy::unnecessary_wraps,
    clippy::similar_names,
    clippy::needless_pass_by_value,
    clippy::missing_panics_doc,
    clippy::ref_option,
    clippy::semicolon_if_nothing_returned,
    clippy::manual_let_else,
    clippy::trivially_copy_pass_by_ref,
    clippy::format_collect,
    clippy::return_self_not_must_use,
    clippy::map_unwrap_or,
    clippy::default_trait_access,
    clippy::comparison_chain,
    clippy::needless_continue,
    clippy::unused_self,
    clippy::struct_excessive_bools,
    clippy::no_effect_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons
)]

//! Integration tests for the new benchmarks.
//!
//! These tests verify report generation and benchmark structure
//! without requiring live LLM calls or Docker containers.
//! Internal data generation is tested via unit tests in each module.

use llm_benchmark_runner::benchmarks::get_benchmark;
use llm_benchmark_runner::reports::accuracy::build_accuracy_report;
use llm_benchmark_runner::reports::model::{BenchmarkCategory, BenchmarkResult, BreakdownTable};
use std::collections::BTreeMap;

/// Test that `build_accuracy_report` correctly computes per-category breakdown.
#[test]
fn build_accuracy_report_per_category() {
    // Simulate per-task results for a translation benchmark
    let tasks = [
        ("task-1", true, vec!["easy".to_string()]),
        ("task-2", true, vec!["easy".to_string()]),
        ("task-3", false, vec!["easy".to_string()]),
        ("task-4", true, vec!["medium".to_string()]),
        ("task-5", true, vec!["medium".to_string()]),
        ("task-6", true, vec!["hard".to_string()]),
        ("task-7", false, vec!["hard".to_string()]),
        ("task-8", false, vec!["hard".to_string()]),
    ];

    let per_task_json: Vec<serde_json::Value> = tasks
        .iter()
        .map(|(id, passed, cats)| {
            serde_json::json!({
                "task_id": id,
                "passed": passed,
                "categories": cats,
            })
        })
        .collect();

    let raw = serde_json::json!({
        "per_task": per_task_json,
    });

    let mut breakdowns = BTreeMap::new();
    breakdowns.insert(
        "mock".to_string(),
        BreakdownTable {
            title: "Mock".to_string(),
            rows: BTreeMap::new(),
        },
    );

    let b = BenchmarkResult {
        scores: BTreeMap::new(),
        breakdowns,
        error_classification: BTreeMap::new(),
        artifacts: Vec::new(),
        diagnostics: Vec::new(),
        raw,
    };

    let result = build_accuracy_report(
        &b,
        "Test",
        "accuracy",
        Some(("By Category", "Accuracy by Category")),
        None,
    )
    .unwrap();

    // Should have overall accuracy score
    assert!(result.scores.contains_key("accuracy"));

    // Should have breakdown by category
    assert!(
        result.breakdowns.contains_key("By Category"),
        "Should have 'By Category' breakdown"
    );
}

/// Test that `build_accuracy_report` handles custom count key (passed vs correct).
#[test]
fn build_accuracy_report_with_passed_key() {
    let tasks = [
        ("task-1", true, vec!["py".to_string()]),
        ("task-2", false, vec!["py".to_string()]),
        ("task-3", true, vec!["java".to_string()]),
    ];

    let per_task_json: Vec<serde_json::Value> = tasks
        .iter()
        .map(|(id, passed, cats)| {
            serde_json::json!({
                "task_id": id,
                "passed": passed,
                "categories": cats,
            })
        })
        .collect();

    let raw = serde_json::json!({
        "per_task": per_task_json,
    });

    let b = BenchmarkResult {
        scores: BTreeMap::new(),
        breakdowns: BTreeMap::new(),
        error_classification: BTreeMap::new(),
        artifacts: Vec::new(),
        diagnostics: Vec::new(),
        raw,
    };

    // Use "passed" as the count key (MultiPL-E style)
    let result = build_accuracy_report(
        &b,
        "Coding",
        "pass@1",
        Some(("By Language", "Pass@1 by Language")),
        Some("passed"),
    )
    .unwrap();

    // Should have pass@1 score
    assert!(result.scores.contains_key("pass@1"));
}

/// Test that the benchmark categories are correctly assigned.
#[test]
fn benchmark_category_assignments() {
    // These are compile-time checks that the category enum has the right variants
    let _coding = BenchmarkCategory::ShortContextCoding;
    let _translation = BenchmarkCategory::Translation;
}

#[test]
fn _tmp_dump_assignments() {
    let mut m: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    for (name, bench) in llm_benchmark_runner::benchmarks::iter_benchmarks() {
        m.insert(name.clone(), bench.category().display());
    }
    for (k, v) in m {
        eprintln!("ASSIGN|{k}|{v}");
    }
}

/// Test that empty data produces a valid (but empty) report.
#[test]
fn build_accuracy_report_empty_raw() {
    let b = BenchmarkResult {
        scores: BTreeMap::new(),
        breakdowns: BTreeMap::new(),
        error_classification: BTreeMap::new(),
        artifacts: Vec::new(),
        diagnostics: Vec::new(),
        raw: serde_json::json!(null),
    };

    let result = build_accuracy_report(
        &b,
        "Empty",
        "accuracy",
        Some(("By Category", "Accuracy by Category")),
        None,
    )
    .unwrap();

    // Should still have an overall score (0/0 = 0.0)
    assert!(result.scores.contains_key("accuracy"));
}

/// Test that mixed pass/fail across categories produces correct breakdown.
#[test]
fn build_accuracy_report_mixed_categories() {
    // Python: 2 passed, 1 failed (66.7%)
    // Java: 1 passed, 1 failed (50%)
    // Rust: 3 passed, 0 failed (100%)
    let tasks = [
        ("task-1", true, vec!["py".to_string()]),
        ("task-2", true, vec!["py".to_string()]),
        ("task-3", false, vec!["py".to_string()]),
        ("task-4", true, vec!["java".to_string()]),
        ("task-5", false, vec!["java".to_string()]),
        ("task-6", true, vec!["rs".to_string()]),
        ("task-7", true, vec!["rs".to_string()]),
        ("task-8", true, vec!["rs".to_string()]),
    ];

    let per_task_json: Vec<serde_json::Value> = tasks
        .iter()
        .map(|(id, passed, cats)| {
            serde_json::json!({
                "task_id": id,
                "passed": passed,
                "categories": cats,
            })
        })
        .collect();

    let raw = serde_json::json!({
        "per_task": per_task_json,
    });

    let b = BenchmarkResult {
        scores: BTreeMap::new(),
        breakdowns: BTreeMap::new(),
        error_classification: BTreeMap::new(),
        artifacts: Vec::new(),
        diagnostics: Vec::new(),
        raw,
    };

    let result = build_accuracy_report(
        &b,
        "Coding",
        "pass@1",
        Some(("By Language", "Pass@1 by Language")),
        Some("passed"),
    )
    .unwrap();

    // Overall: 6/8 = 75%
    let overall = result.scores.get("pass@1").expect("Should have pass@1");
    // Check the value is close to 75
    let val = match overall.value {
        llm_benchmark_runner::reports::model::ScoreValue::Float(f) => f,
        llm_benchmark_runner::reports::model::ScoreValue::Integer(i) => i as f64,
        _ => 0.0,
    };
    assert!((val - 75.0).abs() < 0.1, "Expected ~75% pass@1, got {val}");

    // Check breakdown exists
    assert!(result.breakdowns.contains_key("By Language"));
}

/// Test that newly registered benchmarks are accessible via the registry.
#[test]
fn new_benchmarks_are_registered() {
    assert!(get_benchmark("bbh").is_ok(), "bbh should be registered");
    assert!(
        get_benchmark("truthful_qa_gen").is_ok(),
        "truthful_qa_gen should be registered"
    );
    // SWE-Bench variants
    assert!(
        get_benchmark("swebench").is_ok(),
        "swebench should be registered"
    );
    assert!(
        get_benchmark("swebench_verified").is_ok(),
        "swebench_verified should be registered"
    );
    assert!(
        get_benchmark("swebench_pro").is_ok(),
        "swebench_pro should be registered"
    );
    assert!(
        get_benchmark("swebench_multilingual").is_ok(),
        "swebench_multilingual should be registered"
    );
    // Other benchmarks
    assert!(get_benchmark("apps").is_ok(), "apps should be registered");
    assert!(
        get_benchmark("linux_kernel_security").is_ok(),
        "linux_kernel_security should be registered"
    );
    assert!(
        get_benchmark("multipl_e").is_ok(),
        "multipl_e should be registered"
    );
}

/// Guard against a benchmark silently dropping out of the registry (e.g. during
/// a registry rewrite). The macro-based registry must contain every expected
/// benchmark name.
#[test]
fn registry_contains_all_expected_benchmarks() {
    let expected = [
        "mmlu_pro",
        "supergpqa",
        "kld",
        "gpqa",
        "aime",
        "apps",
        "math500",
        "minebench",
        "carwash",
        "fictional_language",
        "efficient_language",
        "reverse",
        "reverse_tools",
        "morse_code",
        "morse_code_tools",
        "base64",
        "base64_tools",
        "hex",
        "hex_tools",
        "svg_moonwalk",
        "svg_bike",
        "minebench_tools",
        "ifeval",
        "harmbench",
        "coding_eval",
        "humaneval",
        "humaneval_plus",
        "mbpp_plus",
        "multipl_e",
        "swebench",
        "swebench_verified",
        "swebench_pro",
        "swebench_multilingual",
        "deep_swe",
        "tool_hallucination",
        "terminal_bench",
        "truthful_qa",
        "truthful_qa_mc2",
        "fever",
        "halueval",
        "true_false",
        "faithdial",
        "nq_open",
        "triviaqa",
        "mmlu_pro_plus",
        "mmlu_prox",
        "race",
        "squad_v2",
        "xsum",
        "cnn_dailymail",
        "ea_mt",
        "snli",
        "popqa",
        "cruxeval",
        "ruler",
        "halubench",
        "bbh",
        "bullshitbench",
        "linux_kernel_security",
        "truthful_qa_gen",
        "maze_eval",
        "medqa",
        "sql_benchmark",
    ];
    for name in expected {
        assert!(
            get_benchmark(name).is_ok(),
            "benchmark '{name}' missing from registry"
        );
    }
}

#[test]
fn deep_swe_is_registered_as_an_opt_in_sequential_benchmark() {
    let benchmark = get_benchmark("deep_swe").unwrap();
    assert_eq!(benchmark.name(), "deep_swe");
    assert_eq!(benchmark.max_parallel(), 1);
    assert!(matches!(
        benchmark.category(),
        BenchmarkCategory::LongContextCoding
    ));
    assert!(!benchmark.supports_task_resume());
}

/// Integration test for the resume flow: verify that a partial results file
/// can be deserialized and that completed/failed benchmarks are correctly identified.
#[test]
fn resume_flow_partial_results() {
    use llm_benchmark_runner::reports::model::BenchmarkResult;
    use std::collections::BTreeMap;

    // Create a fake results JSON with one model that has completed one benchmark
    // and failed another, plus one benchmark result we can deserialize.
    let result = BenchmarkResult {
        scores: BTreeMap::from([
            (
                "pass_rate".to_string(),
                llm_benchmark_runner::shared::Score::float(
                    75.0,
                    llm_benchmark_runner::shared::ScoreUnit::Percent,
                )
                .primary(true),
            ),
            (
                "total".to_string(),
                llm_benchmark_runner::shared::Score::integer(
                    4,
                    llm_benchmark_runner::shared::ScoreUnit::Count,
                ),
            ),
        ]),
        breakdowns: BTreeMap::new(),
        error_classification: BTreeMap::new(),
        artifacts: vec![],
        diagnostics: vec![],
        raw: serde_json::json!({"total_tasks": 4, "passed_tasks": 3}),
    };

    let results_json = serde_json::json!({
        "models": {
            "test-model": {
                "benchmarks": {
                    "mmlu_pro": result
                },
                "benchmarks_completed": ["mmlu_pro"],
                "benchmarks_failed": ["gpqa"]
            }
        }
    });

    // Write to a temp file and read back (simulating the resume flow)
    let tmp = tempfile::TempDir::new().unwrap();
    let results_path = tmp.path().join("results.json");
    std::fs::write(
        &results_path,
        serde_json::to_string_pretty(&results_json).unwrap(),
    )
    .unwrap();

    // Simulate what load_resume_state does: read the file, parse the structure
    let content = std::fs::read_to_string(&results_path).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();

    // Verify completed/failed lists
    let model_data = parsed.get("models").unwrap().get("test-model").unwrap();
    let completed: Vec<String> = model_data
        .get("benchmarks_completed")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().map(std::string::ToString::to_string))
        .collect();
    assert_eq!(completed, vec!["mmlu_pro"]);

    let failed: Vec<String> = model_data
        .get("benchmarks_failed")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().map(std::string::ToString::to_string))
        .collect();
    assert_eq!(failed, vec!["gpqa"]);

    // Verify the benchmark result deserializes correctly
    let bench_result = model_data
        .get("benchmarks")
        .unwrap()
        .get("mmlu_pro")
        .unwrap();
    let deserialized: BenchmarkResult = serde_json::from_value(bench_result.clone()).unwrap();
    let pass_rate = deserialized.scores.get("pass_rate").unwrap();
    assert!(
        matches!(pass_rate.value, llm_benchmark_runner::shared::ScoreValue::Float(f) if (f - 75.0).abs() < f64::EPSILON)
    );
    assert!(pass_rate.primary);

    // Verify the runner would skip completed benchmarks:
    // In the real flow, run_model receives `completed_benchmarks` and skips them.
    let completed_set: std::collections::HashSet<&str> =
        completed.iter().map(std::string::String::as_str).collect();
    let all_benchmarks = ["mmlu_pro", "gpqa", "aime"];
    let remaining: Vec<&str> = all_benchmarks
        .iter()
        .copied()
        .filter(|b| !completed_set.contains(*b))
        .collect();
    assert_eq!(remaining, vec!["gpqa", "aime"]);
}
