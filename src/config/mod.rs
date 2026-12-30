pub mod macro_expansion;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;

#[derive(Debug, Deserialize)]
pub struct Config {
    pub models: Vec<Model>,
    pub benchmarks: Vec<String>,
    pub benchmark: HashMap<String, yaml_serde::Value>,
    #[serde(default)]
    pub docker: DockerConfig,
    /// Optional list of model comparisons to generate filtered reports for.
    #[serde(default)]
    pub comparisons: Vec<Comparison>,
    /// Max number of tasks to run concurrently within a benchmark (default 1 =
    /// sequential). Only takes effect for benchmarks that opt in via
    /// `Benchmark::max_parallel`. Note: each worker gets its own HTTP session,
    /// so a per-model `rate_limit_ms` applies *per worker*, not in total.
    #[serde(default = "default_max_concurrency")]
    pub max_concurrency: usize,
    /// Percentage of each selected benchmark's armed tasks to execute.
    /// `100` disables sampling; values from 1 through 100 are accepted.
    #[serde(default = "default_sample_percent")]
    pub sample_percent: usize,
}

fn default_max_concurrency() -> usize {
    1
}

fn default_sample_percent() -> usize {
    100
}

/// Internal per-benchmark key used to propagate the run-wide sampling setting.
/// It is included in checkpoint identity so quick and full runs never resume
/// each other's results.
pub const SAMPLE_PERCENT_KEY: &str = "_sample_percent";

pub fn validate_sample_percent(percent: usize) -> Result<()> {
    if !(1..=100).contains(&percent) {
        anyhow::bail!("sample_percent must be between 1 and 100, got {percent}");
    }
    Ok(())
}

/// Calculate the number of tasks to run for a non-empty benchmark.
///
/// The result is rounded down to the requested percentage, with a minimum of
/// one task so small datasets still produce a useful quick evaluation.
pub fn sample_limit(total: usize, percent: usize) -> Result<usize> {
    validate_sample_percent(percent)?;
    if total == 0 {
        return Ok(0);
    }
    if percent == 100 {
        return Ok(total);
    }
    let sampled = ((total as u128 * percent as u128) / 100) as usize;
    Ok(sampled.clamp(1, total))
}

/// Attach the internal sampling setting to one benchmark configuration.
#[must_use]
pub fn attach_sample_percent(
    benchmark_config: yaml_serde::Value,
    percent: usize,
) -> yaml_serde::Value {
    let percent_value = yaml_serde::to_value(percent)
        .unwrap_or_else(|error| panic!("failed to serialize sample percent: {error}"));
    match benchmark_config {
        yaml_serde::Value::Mapping(mut map) => {
            map.insert(
                yaml_serde::Value::String(SAMPLE_PERCENT_KEY.to_string()),
                percent_value,
            );
            yaml_serde::Value::Mapping(map)
        }
        yaml_serde::Value::Null => {
            let mut map = yaml_serde::Mapping::new();
            map.insert(
                yaml_serde::Value::String(SAMPLE_PERCENT_KEY.to_string()),
                percent_value,
            );
            yaml_serde::Value::Mapping(map)
        }
        other => other,
    }
}

/// Propagate a run-wide sampling percentage to every selected benchmark.
/// A value of 100 removes the internal override, preserving the original
/// full-profile configuration and checkpoint identities.
pub fn with_sample_percent(
    mut benchmark_config: HashMap<String, yaml_serde::Value>,
    benchmarks: &[String],
    percent: usize,
) -> Result<HashMap<String, yaml_serde::Value>> {
    validate_sample_percent(percent)?;
    if percent == 100 {
        for bench_cfg in benchmark_config.values_mut() {
            if let yaml_serde::Value::Mapping(map) = bench_cfg {
                map.remove(yaml_serde::Value::String(SAMPLE_PERCENT_KEY.to_string()));
            }
        }
        return Ok(benchmark_config);
    }
    for bench_name in benchmarks {
        let bench_cfg = benchmark_config
            .remove(bench_name)
            .unwrap_or(yaml_serde::Value::Null);
        benchmark_config.insert(
            bench_name.clone(),
            attach_sample_percent(bench_cfg, percent),
        );
    }
    Ok(benchmark_config)
}

#[derive(Debug, Deserialize)]
pub struct Comparison {
    /// Human-readable title for the comparison group.
    pub title: String,
    /// Display names of models to include in this comparison report.
    pub models: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DockerConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub host_repo_path: Option<String>,
    #[serde(default = "default_docker_timeout_secs")]
    pub default_timeout_secs: u64,
    #[serde(default = "default_docker_images")]
    pub images: HashMap<String, String>,
    #[serde(default)]
    pub build_images: bool,
    #[serde(default = "default_max_workers")]
    pub max_workers: usize,
    #[serde(default = "default_docker_socket_path")]
    pub docker_socket_path: String,
    /// ⚠️ SECURITY WARNING: When `true`, the host Docker socket is mounted into
    /// benchmark containers. A container escape then grants **full host root
    /// access**. Only enable this in trusted environments (e.g. local dev where
    /// you own the host). Defaults to `false`.
    #[serde(default = "default_false")]
    pub mount_docker_socket: bool,
}

impl Default for DockerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            host_repo_path: None,
            default_timeout_secs: default_docker_timeout_secs(),
            images: default_docker_images(),
            build_images: false,
            max_workers: default_max_workers(),
            docker_socket_path: default_docker_socket_path(),
            mount_docker_socket: false,
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_false() -> bool {
    false
}

fn default_docker_timeout_secs() -> u64 {
    8
}

fn default_max_workers() -> usize {
    1
}

fn default_docker_socket_path() -> String {
    "/var/run/docker.sock".to_string()
}

fn default_docker_images() -> HashMap<String, String> {
    HashMap::from([
        ("python".to_string(), "python:3.12".to_string()),
        // SECURITY (H1): the SWE-Bench harness image default is a pinned
        // release tag, never `:latest` — see SWE_BENCH_HARNESS_IMAGE.
        (
            "swebench_harness".to_string(),
            crate::benchmarks::swe_bench::SWE_BENCH_HARNESS_IMAGE.to_string(),
        ),
    ])
}

#[derive(Debug, Deserialize)]
pub struct Model {
    #[serde(alias = "model")]
    pub model_name: String,
    pub display_name: String,
    /// Exact shell command used to start this model's server.
    ///
    /// SECURITY (M-SEC5): trusted host input by design — `cmd` is executed
    /// verbatim with the runner's user privileges (no sandbox, no allowlist).
    /// Only YAML config files you wrote or fully reviewed belong on this host
    /// (see the README "Security notes" section).
    pub cmd: String,
    pub proxy: String,
    #[serde(default)]
    pub cmd_stop: Option<String>,
    /// Optional model-level parameters to merge into every request.
    /// These override any benchmark-level parameters.
    #[serde(default)]
    pub set_params: Option<HashMap<String, serde_json::Value>>,
    /// Optional minimum interval (ms) between API requests to this model.
    /// Throttles request rate to avoid provider rate limits (0/None = no limit).
    #[serde(default)]
    pub rate_limit_ms: Option<u64>,
}

pub fn load_config(path: &str) -> Result<Config> {
    let content = fs::read_to_string(path).context("Failed to read config")?;
    let value = macro_expansion::expand_config_with_defaults(
        &content,
        HashMap::from([("profile".to_string(), "all_no_docker".to_string())]),
    )
    .context("Failed to expand config macros/variables")?;
    let config: Config = yaml_serde::from_value(value).context("Failed to parse config")?;
    validate_sample_percent(config.sample_percent).context("invalid sample_percent")?;

    // Benchmark-level Docker values use the same internal key as the injected
    // typed value. Validate them here so a malformed value cannot be hidden by
    // the compatibility extractor and replaced with defaults later.
    for (bench_name, benchmark_config) in &config.benchmark {
        try_extract_docker_config(benchmark_config).with_context(|| {
            format!("invalid Docker configuration for benchmark '{bench_name}'")
        })?;
    }
    Ok(config)
}

/// Internal key under which `attach_docker_config` stores the serialised
/// `DockerConfig` inside a per-benchmark YAML mapping. Benchmarks that need
/// Docker access retrieve it via `extract_docker_config` (typed) rather than
/// reading this key directly; new validated callers should use
/// `try_extract_docker_config`.
pub const DOCKER_KEY: &str = "docker";

#[must_use]
pub fn attach_docker_config(
    benchmark_config: yaml_serde::Value,
    docker: &DockerConfig,
) -> yaml_serde::Value {
    let docker_value = yaml_serde::to_value(docker)
        .unwrap_or_else(|error| panic!("failed to serialize Docker configuration: {error}"));
    match benchmark_config {
        yaml_serde::Value::Mapping(mut map) => {
            map.insert(
                yaml_serde::Value::String(DOCKER_KEY.to_string()),
                docker_value,
            );
            yaml_serde::Value::Mapping(map)
        }
        yaml_serde::Value::Null => {
            let mut map = yaml_serde::Mapping::new();
            map.insert(
                yaml_serde::Value::String(DOCKER_KEY.to_string()),
                docker_value,
            );
            yaml_serde::Value::Mapping(map)
        }
        other => other,
    }
}

// Helper functions for extracting values from benchmark config
#[must_use]
pub fn extract_usize(config: &yaml_serde::Value, key: &str) -> Option<usize> {
    if let yaml_serde::Value::Mapping(map) = config
        && let Some(val) = map.get(yaml_serde::Value::String(key.to_string()))
    {
        return val.as_f64().map(|v| v as usize);
    }
    None
}

#[must_use]
pub fn extract_u64(config: &yaml_serde::Value, key: &str) -> Option<u64> {
    if let yaml_serde::Value::Mapping(map) = config
        && let Some(val) = map.get(yaml_serde::Value::String(key.to_string()))
    {
        return val.as_f64().map(|v| v as u64);
    }
    None
}

#[must_use]
pub fn extract_string(config: &yaml_serde::Value, key: &str) -> Option<String> {
    if let yaml_serde::Value::Mapping(map) = config
        && let Some(yaml_serde::Value::String(s)) =
            map.get(yaml_serde::Value::String(key.to_string()))
    {
        return Some(s.clone());
    }
    None
}

#[must_use]
pub fn extract_string_vec(config: &yaml_serde::Value, key: &str) -> Option<Vec<String>> {
    if let yaml_serde::Value::Mapping(map) = config
        && let Some(val) = map.get(yaml_serde::Value::String(key.to_string()))
    {
        // Try as sequence first
        if let yaml_serde::Value::Sequence(arr) = val {
            return Some(
                arr.iter()
                    .filter_map(|v| {
                        if let yaml_serde::Value::String(s) = v {
                            Some(s.clone())
                        } else {
                            None
                        }
                    })
                    .collect(),
            );
        }
        // Try as comma-separated string
        if let yaml_serde::Value::String(s) = val {
            if s.is_empty() {
                return None;
            }
            return Some(s.split(',').map(|s| s.trim().to_string()).collect());
        }
    }
    None
}

#[must_use]
pub fn extract_bool(config: &yaml_serde::Value, key: &str) -> Option<bool> {
    if let yaml_serde::Value::Mapping(map) = config
        && let Some(val) = map.get(yaml_serde::Value::String(key.to_string()))
    {
        // yaml_serde may represent booleans as strings (case-insensitive)
        if let yaml_serde::Value::Bool(b) = val {
            return Some(*b);
        }
        if let yaml_serde::Value::String(s) = val {
            let lower = s.trim().to_lowercase();
            return Some(matches!(lower.as_str(), "true" | "yes" | "1" | "on"));
        }
        // Try number
        if let Some(n) = val.as_f64() {
            return Some(n != 0.0);
        }
    }
    None
}

/// Extract and validate the typed `DockerConfig` injected under [`DOCKER_KEY`].
///
/// A missing benchmark config (or a missing `docker` key) deliberately uses
/// `DockerConfig::default()`. If the key is present but malformed, the
/// deserialization error is returned instead of being hidden by a default.
pub fn try_extract_docker_config(config: &yaml_serde::Value) -> Result<DockerConfig> {
    let docker_val = match config {
        yaml_serde::Value::Mapping(map) => {
            map.get(yaml_serde::Value::String(DOCKER_KEY.to_string()))
        }
        // `Null` is how callers represent an absent benchmark config.
        yaml_serde::Value::Null => None,
        other => {
            return Err(anyhow::anyhow!(
                "invalid benchmark configuration for Docker extraction: expected a mapping or null, got {other:?}"
            ));
        }
    };

    match docker_val {
        Some(value) => {
            if matches!(value, yaml_serde::Value::Null) {
                return Err(anyhow::anyhow!(
                    "invalid Docker configuration: docker must be a mapping when present"
                ));
            }
            yaml_serde::from_value(value.clone())
                .context("invalid Docker configuration: could not deserialize docker settings")
        }
        None => Ok(DockerConfig::default()),
    }
}

/// Compatibility wrapper for benchmark modules that still use the original
/// infallible extractor. New callers should use [`try_extract_docker_config`]
/// so malformed configuration is returned as an error. Invalid input is loud
/// here rather than silently becoming `DockerConfig::default()`.
#[must_use]
pub fn extract_docker_config(config: &yaml_serde::Value) -> DockerConfig {
    try_extract_docker_config(config)
        .unwrap_or_else(|error| panic!("invalid Docker configuration: {error:#}"))
}

/// Deserialize a YAML value into a typed struct.
/// Returns `Some(T)` if deserialization succeeds, `None` otherwise.
/// Prefer this over manual `extract_*` helpers to avoid typos silently producing `None`.
#[must_use]
pub fn extract_typed<T: serde::de::DeserializeOwned>(value: &yaml_serde::Value) -> Option<T> {
    yaml_serde::from_value(value.clone()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_config(pairs: Vec<(&str, serde_json::Value)>) -> yaml_serde::Value {
        let json: serde_json::Map<String, serde_json::Value> =
            pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        yaml_serde::from_value(yaml_serde::to_value(json).unwrap()).unwrap()
    }

    #[test]
    fn extract_usize_from_number() {
        let cfg = make_config(vec![("n", serde_json::json!(42))]);
        assert_eq!(extract_usize(&cfg, "n"), Some(42));
    }

    #[test]
    fn extract_usize_missing_key() {
        let cfg = make_config(vec![]);
        assert_eq!(extract_usize(&cfg, "missing"), None);
    }

    #[test]
    fn extract_string_from_string() {
        let cfg = make_config(vec![("name", serde_json::json!("hello"))]);
        assert_eq!(extract_string(&cfg, "name"), Some("hello".to_string()));
    }

    #[test]
    fn extract_string_vec_from_sequence() {
        let cfg = make_config(vec![("tags", serde_json::json!(["a", "b"]))]);
        assert_eq!(
            extract_string_vec(&cfg, "tags"),
            Some(vec!["a".into(), "b".into()])
        );
    }

    #[test]
    fn extract_string_vec_from_csv() {
        let cfg = make_config(vec![("tags", serde_json::json!("x, y, z"))]);
        assert_eq!(
            extract_string_vec(&cfg, "tags"),
            Some(vec!["x".into(), "y".into(), "z".into()])
        );
    }

    #[test]
    fn extract_bool_true() {
        let cfg = make_config(vec![("on", serde_json::json!("true"))]);
        assert_eq!(extract_bool(&cfg, "on"), Some(true));
    }

    #[test]
    fn extract_bool_false() {
        let cfg = make_config(vec![("off", serde_json::json!("false"))]);
        assert_eq!(extract_bool(&cfg, "off"), Some(false));
    }

    #[test]
    fn extract_bool_native_yaml_bool() {
        // Unquoted YAML `true`/`false` deserialize to yaml_serde::Value::Bool,
        // not a string. This must be handled explicitly.
        let cfg = make_config(vec![("on", serde_json::json!(true))]);
        assert_eq!(extract_bool(&cfg, "on"), Some(true));
        let cfg = make_config(vec![("off", serde_json::json!(false))]);
        assert_eq!(extract_bool(&cfg, "off"), Some(false));
    }

    #[test]
    fn extract_bool_from_number() {
        let cfg = make_config(vec![("n", serde_json::json!(1))]);
        assert_eq!(extract_bool(&cfg, "n"), Some(true));
    }

    #[test]
    fn extract_bool_case_insensitive() {
        for s in ["True", "TRUE", "Yes", "YES", "1", "On"] {
            let cfg = make_config(vec![("on", serde_json::json!(s))]);
            assert_eq!(
                extract_bool(&cfg, "on"),
                Some(true),
                "expected true for {s:?}"
            );
        }
        for s in ["False", "FALSE", "No", "NO", "0", "Off"] {
            let cfg = make_config(vec![("off", serde_json::json!(s))]);
            assert_eq!(
                extract_bool(&cfg, "off"),
                Some(false),
                "expected false for {s:?}"
            );
        }
    }

    #[test]
    fn extract_u64_from_number() {
        let cfg = make_config(vec![("timeout", serde_json::json!(900))]);
        assert_eq!(extract_u64(&cfg, "timeout"), Some(900));
    }

    #[test]
    fn extract_docker_config_defaults() {
        let cfg = yaml_serde::Value::Null;
        let dc = try_extract_docker_config(&cfg).unwrap();
        assert!(dc.enabled);
        let empty = make_config(vec![]);
        assert!(try_extract_docker_config(&empty).unwrap().enabled);
    }

    #[test]
    fn try_extract_docker_config_preserves_valid_overrides() {
        let cfg = make_config(vec![(
            "docker",
            serde_json::json!({"enabled": false, "max_workers": 3}),
        )]);
        let dc = try_extract_docker_config(&cfg).unwrap();
        assert!(!dc.enabled);
        assert_eq!(dc.max_workers, 3);
    }

    #[test]
    fn try_extract_docker_config_rejects_invalid_present_values() {
        let invalid = make_config(vec![(
            "docker",
            serde_json::json!({"default_timeout_secs": "eight"}),
        )]);
        let error = try_extract_docker_config(&invalid).unwrap_err();
        assert!(format!("{error:#}").contains("could not deserialize"));

        let null = make_config(vec![("docker", serde_json::Value::Null)]);
        assert!(try_extract_docker_config(&null).is_err());
        let unknown = make_config(vec![(
            "docker",
            serde_json::json!({"default_timeout_sec": 10}),
        )]);
        assert!(try_extract_docker_config(&unknown).is_err());
        let scalar = yaml_serde::to_value("not-a-mapping").unwrap();
        assert!(try_extract_docker_config(&scalar).is_err());
    }

    #[test]
    fn load_config_rejects_invalid_benchmark_docker_config() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("invalid.yaml");
        std::fs::write(
            &path,
            "models: []\nbenchmarks: []\nbenchmark:\n  bad:\n    docker:\n      default_timeout_secs: eight\n",
        )
        .unwrap();
        let error = load_config(path.to_str().unwrap()).unwrap_err();
        assert!(format!("{error:#}").contains("bad"));
    }

    #[test]
    fn load_config_defaults_only_absent_docker_config() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("defaults.yaml");
        std::fs::write(&path, "models: []\nbenchmarks: []\nbenchmark: {}\n").unwrap();
        let config = load_config(path.to_str().unwrap()).unwrap();
        assert!(config.docker.enabled);
    }

    #[test]
    fn load_config_rejects_null_top_level_docker_config() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("invalid-top-level.yaml");
        std::fs::write(&path, "models: []\nbenchmarks: []\ndocker: null\n").unwrap();
        assert!(load_config(path.to_str().unwrap()).is_err());
    }

    #[test]
    #[should_panic(expected = "invalid Docker configuration")]
    fn legacy_extractor_rejects_invalid_config_instead_of_defaulting() {
        let invalid = make_config(vec![("docker", serde_json::json!("bad"))]);
        let _ = extract_docker_config(&invalid);
    }

    #[test]
    fn extract_typed_valid_value() {
        // extract_typed deserializes the entire yaml_serde::Value, so pass a scalar:
        let scalar = yaml_serde::to_value("hello").unwrap();
        let result = extract_typed::<String>(&scalar);
        assert_eq!(result, Some("hello".to_string()));
    }

    #[test]
    fn extract_typed_wrong_type_returns_none() {
        // A String value cannot be deserialized as i32
        let scalar = yaml_serde::to_value("not-a-number").unwrap();
        let result = extract_typed::<i32>(&scalar);
        assert_eq!(result, None);
    }

    #[test]
    fn extract_typed_struct() {
        #[derive(serde::Deserialize, PartialEq, Debug)]
        struct TestStruct {
            name: String,
            count: i32,
        }
        let val = make_config(vec![
            ("name", serde_json::json!("test")),
            ("count", serde_json::json!(42)),
        ]);
        let result = extract_typed::<TestStruct>(&val);
        assert_eq!(
            result,
            Some(TestStruct {
                name: "test".to_string(),
                count: 42,
            })
        );
    }

    #[test]
    fn load_config_defaults_profile_for_explicit_benchmark_lists() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("explicit-list.yaml");
        std::fs::write(
            &path,
            r#"models: []
benchmarks: [reverse]
benchmark: {}
macros:
  all_no_docker_sample_percent: 100
sample_percent: !macro ["{{profile}}_sample_percent", {}]
"#,
        )
        .unwrap();
        let config = load_config(path.to_str().unwrap()).unwrap();
        assert_eq!(config.sample_percent, 100);
    }

    #[test]
    fn sample_limit_rounds_down_and_preserves_non_empty_benchmarks() {
        assert_eq!(sample_limit(100, 10).unwrap(), 10);
        assert_eq!(sample_limit(25, 10).unwrap(), 2);
        assert_eq!(sample_limit(9, 10).unwrap(), 1);
        assert_eq!(sample_limit(0, 10).unwrap(), 0);
        assert_eq!(sample_limit(usize::MAX, 100).unwrap(), usize::MAX);
    }

    #[test]
    fn sample_percent_rejects_values_outside_one_hundred() {
        for invalid in [0, 101, usize::MAX] {
            assert!(validate_sample_percent(invalid).is_err());
            assert!(sample_limit(10, invalid).is_err());
        }
    }

    #[test]
    fn with_sample_percent_adds_internal_config_only_to_selected_benchmarks() {
        let selected = vec!["selected".to_string()];
        let configs = HashMap::from([
            ("selected".to_string(), yaml_serde::Value::Null),
            ("other".to_string(), yaml_serde::Value::Null),
        ]);
        let sampled = with_sample_percent(configs, &selected, 10).unwrap();
        assert_eq!(
            extract_usize(&sampled["selected"], SAMPLE_PERCENT_KEY),
            Some(10)
        );
        assert_eq!(extract_usize(&sampled["other"], SAMPLE_PERCENT_KEY), None);

        let full = with_sample_percent(sampled, &selected, 100).unwrap();
        assert_eq!(
            extract_usize(&full["selected"], SAMPLE_PERCENT_KEY),
            None,
            "100 percent removes a previously attached sampling override"
        );
    }
}
