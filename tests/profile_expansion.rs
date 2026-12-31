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

use llm_benchmark_runner::{
    benchmarks::get_benchmark,
    config::{Config, macro_expansion::expand_config},
};
const SHIPPED_CONFIG: &str = include_str!("../models_config.yaml");

// These benchmarks execute generated code or agent tasks through DockerRunner.
// Keep this list tied to the implementations so the no-Docker profile cannot
// silently re-introduce a container-backed benchmark.
const DOCKER_BACKED_BENCHMARKS: &[&str] = &[
    "coding_eval",
    "humaneval",
    "humaneval_plus",
    "mbpp_plus",
    "multipl_e",
    "swebench",
    "swebench_verified",
    "swebench_pro",
    "swebench_multilingual",
    "terminal_bench",
    "deep_swe",
    "cruxeval",
];

fn expand_shipped_profile(profile: &str) -> Config {
    // Change only the profile variable, then run the shipped config through
    // the same public expansion and deserialization path as the runner.
    let mut found_profile = false;
    let selected = SHIPPED_CONFIG
        .lines()
        .map(|line| {
            if line.starts_with("  profile:") {
                found_profile = true;
                format!("  profile: \"{profile}\"")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        found_profile,
        "shipped config should have a profile variable"
    );

    let expanded = expand_config(&selected)
        .unwrap_or_else(|error| panic!("failed to expand profile {profile}: {error}"));
    yaml_serde::from_value(expanded)
        .unwrap_or_else(|error| panic!("failed to deserialize profile {profile}: {error}"))
}

#[test]
fn shipped_profiles_only_expand_registered_benchmarks() {
    for profile in ["all", "all_no_docker", "quick"] {
        let config = expand_shipped_profile(profile);
        assert!(
            !config.benchmarks.is_empty(),
            "profile {profile} expanded to an empty benchmark list"
        );

        for name in &config.benchmarks {
            assert!(
                get_benchmark(name).is_ok(),
                "profile {profile} references unregistered benchmark '{name}'"
            );
        }
    }
}

#[test]
fn quick_profile_retains_all_no_docker_and_samples_each_benchmark() {
    let all = expand_shipped_profile("all");
    let no_docker = expand_shipped_profile("all_no_docker");
    let quick = expand_shipped_profile("quick");

    assert_eq!(quick.benchmarks, no_docker.benchmarks);
    assert_eq!(quick.sample_percent, 10);
    assert_eq!(all.sample_percent, 100);
    assert_eq!(no_docker.sample_percent, 100);

    for name in &quick.benchmarks {
        let benchmark = get_benchmark(name).unwrap();
        assert!(
            benchmark.task_count().is_some(),
            "quick benchmark '{name}' does not expose a task count"
        );
    }
}

#[test]
fn deep_swe_example_is_present_but_opt_in() {
    let config = expand_shipped_profile("all");
    assert!(!config.benchmarks.iter().any(|name| name == "deep_swe"));
    let deep_swe = config
        .benchmark
        .get("deep_swe")
        .expect("shipped config should contain the DeepSWE example");
    let object = deep_swe
        .as_mapping()
        .expect("DeepSWE config must be a mapping");
    assert_eq!(object.len(), 3);
    assert!(object.get("dataset_revision").is_some());
    assert!(object.get("adapter_path").is_some());
    assert!(object.get("task_ids").is_some());
}

#[test]
fn shipped_coding_eval_tasksets_use_sequence_schema() {
    let config = expand_shipped_profile("all");
    let coding = config
        .benchmark
        .get("coding_eval")
        .expect("shipped config should configure coding_eval");
    let tasksets = coding
        .get("tasksets")
        .and_then(|value| value.as_sequence())
        .expect("shipped coding_eval tasksets must use a sequence");
    assert!(!tasksets.is_empty());

    for entry in tasksets {
        let name = entry.get("name").and_then(|value| value.as_str());
        assert!(
            name.is_some_and(|name| !name.trim().is_empty()),
            "each shipped taskset needs a non-empty name"
        );
        let task_type = entry.get("task_type").and_then(|value| value.as_str());
        assert!(
            task_type.is_some_and(|key| {
                matches!(
                    key,
                    "human_eval" | "humaneval" | "humaneval_plus" | "mbpp" | "mbpp_plus"
                )
            }),
            "each shipped taskset needs a valid task_type"
        );
    }
}

#[test]
fn all_no_docker_is_all_without_docker_backed_benchmarks() {
    let all = expand_shipped_profile("all").benchmarks;
    let no_docker = expand_shipped_profile("all_no_docker").benchmarks;
    let expected = all
        .into_iter()
        .filter(|name| !DOCKER_BACKED_BENCHMARKS.contains(&name.as_str()))
        .collect::<Vec<_>>();

    assert_eq!(
        no_docker, expected,
        "all_no_docker must remove only Docker-backed benchmarks"
    );
    for name in &no_docker {
        assert!(
            !DOCKER_BACKED_BENCHMARKS.contains(&name.as_str()),
            "Docker-backed benchmark '{name}' leaked into all_no_docker"
        );
    }
    for retained in [
        "mmlu_pro",
        "ifeval",
        "base64",
        "tool_hallucination",
        "truthful_qa_gen",
    ] {
        assert!(
            no_docker.iter().any(|name| name == retained),
            "valid non-Docker benchmark '{retained}' was removed"
        );
    }
}
