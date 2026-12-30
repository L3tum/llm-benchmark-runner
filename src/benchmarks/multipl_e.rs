use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::docker_runner::{DockerMount, DockerRunConfig, DockerRunner};
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult, build_accuracy_report};
use crate::token_tracker::TokenTracker;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// MultiPL-E benchmark: `HumanEval` translated to multiple programming languages.
/// Downloads prompts from `HuggingFace` (nuprl/MultiPL-E) and evaluates via Docker.
pub struct MultiPLEBenchmark {
    state: Mutex<MultiPLEState>,
}

struct MultiPLEState {
    items: Vec<MultiPLEInstance>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
    config: Option<MultiPLEConfig>,
    /// Generated code per task, populated during `execute_one` for batch evaluation
    generated_code: HashMap<String, String>,
}

impl Default for MultiPLEBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(MultiPLEState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
                config: None,
                generated_code: HashMap::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct MultiPLEInstance {
    // The live MultiPL-E Hub schema calls the stable task identifier `name`.
    // Keep `task_id` as an alias so existing local caches remain readable.
    #[serde(rename = "name", alias = "task_id")]
    task_id: String,
    prompt: String,
    // `original` is the Hub field (currently a path to the Python source).
    // It is not needed for generation, but retaining it preserves the cache
    // schema and old `canonical_solution` caches can still be read.
    #[serde(default, rename = "original", alias = "canonical_solution")]
    canonical_solution: String,
    // The live schema calls the test payload `tests` (plural).
    #[serde(default, rename = "tests", alias = "test")]
    test: String,
    #[serde(default)]
    code_v: String,
    #[serde(default)]
    language: String,
}

#[derive(Debug, Clone)]
struct MultiPLEConfig {
    languages: Vec<String>,
    num_samples: Option<usize>,
    timeout_secs: u64,
    eval_image: String,
}

const MULTIPLE_DATASET: &str = "nuprl/MultiPL-E";
const MULTIPLE_DEFAULT_IMAGE: &str = "ghcr.io/nuprl/multipl-e-evaluation";

fn runner_task_id(idx: usize) -> String {
    format!("task-{idx}")
}

fn runner_task_index(task_id: &str) -> Option<usize> {
    task_id.strip_prefix("task-")?.parse().ok()
}

fn dataset_config_name(lang: &str) -> String {
    format!("humaneval-{lang}")
}

/// Pair generated code with dataset items using runner task IDs, not the
/// Hub's `name` field and not the position of a result in the input vector.
fn collect_code_pairs(
    items: &[MultiPLEInstance],
    generated_code: &HashMap<String, String>,
    task_results: &[TaskResult],
) -> Vec<(MultiPLEInstance, String, String)> {
    let items_by_runner_id: HashMap<String, &MultiPLEInstance> = items
        .iter()
        .enumerate()
        .map(|(idx, item)| (runner_task_id(idx), item))
        .collect();
    let items_by_dataset_id: HashMap<(String, String), &MultiPLEInstance> = items
        .iter()
        .map(|item| ((item.language.clone(), item.task_id.clone()), item))
        .collect();
    let mut pairs = Vec::new();
    for result in task_results {
        let metadata = result.metadata.as_ref();
        let dataset_id = metadata
            .and_then(|metadata| metadata.get("task_id"))
            .and_then(|value| value.as_str());
        let language = metadata
            .and_then(|metadata| metadata.get("language"))
            .and_then(|value| value.as_str());
        let item = dataset_id
            .and_then(|dataset_id| {
                if let Some(language) = language {
                    items_by_dataset_id
                        .get(&(language.to_string(), dataset_id.to_string()))
                        .copied()
                } else {
                    items.iter().find(|item| item.task_id == dataset_id)
                }
            })
            .or_else(|| {
                let idx = runner_task_index(&result.task_id);
                items_by_runner_id
                    .get(&result.task_id)
                    .copied()
                    .or_else(|| idx.and_then(|idx| items.get(idx)))
            });
        let Some(item) = item else {
            continue;
        };

        let runner_id = metadata
            .and_then(|metadata| metadata.get("runner_task_id"))
            .and_then(|value| value.as_str())
            .unwrap_or(result.task_id.as_str());
        let idx = runner_task_index(runner_id);
        let code = generated_code
            .get(runner_id)
            .or_else(|| generated_code.get(&result.task_id))
            .or_else(|| idx.and_then(|idx| generated_code.get(&runner_task_id(idx))));
        if let Some(code) = code {
            pairs.push((item.clone(), code.clone(), result.task_id.clone()));
        }
    }
    pairs.sort_by(|a, b| {
        a.0.language
            .cmp(&b.0.language)
            .then_with(|| a.0.task_id.cmp(&b.0.task_id))
            .then_with(|| a.2.cmp(&b.2))
    });
    pairs
}

/// Language codes used by the live MultiPL-E `HumanEval` Hub configs.
/// The config name is `humaneval-<code>` (there is no `-reworded` suffix).
/// This list intentionally reflects the configs currently published by
/// `nuprl/MultiPL-E`; requesting another language is an error rather than a
/// silently skipped, empty language batch.
const LANGUAGE_CODES: &[&str] = &[
    "adb", "clj", "cpp", "cs", "d", "dart", "elixir", "go", "hs", "java", "jl", "js", "lua", "ml",
    "php", "pl", "r", "rb", "rkt", "rs", "scala", "sh", "swift", "ts",
];

impl Benchmark for MultiPLEBenchmark {
    fn name(&self) -> &'static str {
        "multipl_e"
    }

    fn display_name(&self) -> &'static str {
        "MultiPL-E (HumanEval Multilingual)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::ShortContextCoding
    }

    fn supports_task_resume(&self) -> bool {
        // execute_one returns provisional zero-score results and the runner
        // checkpoints them before batch_evaluate runs Docker.  Without a
        // persisted/generated-code rehydration format, resuming those rows
        // would incorrectly credit tasks whose Docker evaluation never ran.
        false
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let cfg = parse_config(config)?;
        let items = download_and_filter(&cfg)?;
        println!(
            "MultiPL-E: {} instances across {} languages",
            items.len(),
            cfg.languages.len()
        );

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.items = items;
        state.current_idx = 0;
        state.completed_ids.clear();
        // Generated artifacts belong to one model run only.  In particular,
        // do not pair a later model's placeholders with the previous model's
        // code when pre_execute re-arms the shared benchmark singleton.
        state.generated_code.clear();
        state.config = Some(cfg);
        drop(state);

        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (instance, task_id) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.config.is_none() {
                return Err(anyhow::anyhow!(
                    "MultiPL-E config not initialized, did pre_execute run?"
                ));
            }
            loop {
                if state.current_idx >= state.items.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&runner_task_id(idx)) {
                    state.current_idx += 1;
                    continue;
                }
                let item = state.items[idx].clone();
                state.current_idx += 1;
                break (item, runner_task_id(idx));
            }
        };

        // Build the prompt — send the translated HumanEval prompt to the model
        let system_prompt = "You are a coding assistant. Complete the function body based on the docstring and function signature. \
            Return ONLY the completed function code. Do not include any explanation or markdown fences.";

        let response =
            tracker.chat_completion(&model.model_name, system_prompt, &instance.prompt)?;

        // Extract code from the response
        let generated_code = extract_code(&response);

        // Store generated code for batch evaluation
        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state
                .generated_code
                .insert(task_id.clone(), generated_code.clone());
        }

        // Return placeholder result; batch_evaluate will re-evaluate all tasks grouped by language
        let runner_task_id = task_id.clone();
        Ok(Some(
            TaskResult::new(task_id, false, 0.0, vec![instance.language.clone()]).with_metadata(
                Some(serde_json::json!({
                    "task_id": instance.task_id,
                    "runner_task_id": runner_task_id,
                    "language": instance.language,
                    "prompt": instance.prompt,
                })),
            ),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        build_accuracy_report(
            b,
            "MultiPL-E",
            "pass@1",
            Some(("By Language", "Pass@1 by Programming Language")),
            Some("passed"),
        )
    }

    fn batch_evaluate(
        &self,
        task_results: &[TaskResult],
        _config: &yaml_serde::Value,
    ) -> Result<Option<Vec<TaskResult>>> {
        let (items, generated_code, cfg) = {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.generated_code.is_empty() {
                return Ok(None);
            }
            let cfg = state.config.clone().ok_or_else(|| {
                anyhow::anyhow!("MultiPL-E config not available for batch evaluation")
            })?;
            (state.items.clone(), state.generated_code.clone(), cfg)
        };

        let code_pairs = collect_code_pairs(&items, &generated_code, task_results);
        if code_pairs.is_empty() {
            return Ok(None);
        }

        // Group task results by language, pairing with generated code.  The
        // state lock is released before any Docker calls.
        let mut lang_batches: HashMap<String, Vec<(MultiPLEInstance, String, String)>> =
            HashMap::new();
        for (item, code, task_id) in code_pairs {
            lang_batches
                .entry(item.language.clone())
                .or_default()
                .push((item, code, task_id));
        }

        // Evaluate each language batch in a single Docker container
        let mut result_map: HashMap<String, bool> = HashMap::new();

        for (_lang, batch_items) in lang_batches {
            let instance_code_pairs: Vec<(MultiPLEInstance, String)> = batch_items
                .iter()
                .cloned()
                .map(|(inst, code, _)| (inst, code))
                .collect();

            let results = evaluate_batch_in_docker(&instance_code_pairs, &cfg)?;
            if results.len() != batch_items.len() {
                return Err(anyhow::anyhow!(
                    "Docker returned {} results for {} MultiPL-E tasks",
                    results.len(),
                    batch_items.len()
                ));
            }

            for ((_, _, task_id), passed) in batch_items.iter().zip(results.iter()) {
                result_map.insert(task_id.clone(), *passed);
            }
        }

        // Merge results: update passed/score, preserving token counts from runner
        let updated: Vec<TaskResult> = task_results
            .iter()
            .map(|tr| {
                if let Some(&passed) = result_map.get(&tr.task_id) {
                    let mut updated = tr.clone();
                    updated.passed = passed;
                    updated.score = if passed { 1.0 } else { 0.0 };
                    updated
                } else {
                    tr.clone()
                }
            })
            .collect();

        Ok(Some(updated))
    }
}

fn parse_config(config: &yaml_serde::Value) -> Result<MultiPLEConfig> {
    let docker = crate::config::extract_docker_config(config);

    let languages = match config.get("languages") {
        Some(value) => {
            let seq = value
                .as_sequence()
                .ok_or_else(|| anyhow::anyhow!("MultiPL-E languages must be a sequence"))?;
            if seq.is_empty() {
                return Err(anyhow::anyhow!("MultiPL-E requires at least one language"));
            }
            seq.iter()
                .map(|value| {
                    value
                        .as_str()
                        .map(|language| language.trim().to_lowercase())
                        .filter(|language| !language.is_empty())
                        .ok_or_else(|| {
                            anyhow::anyhow!("MultiPL-E language entries must be non-empty strings")
                        })
                })
                .collect::<Result<Vec<String>>>()?
        }
        None => {
            // Default to the configs published by the live Hub dataset.
            LANGUAGE_CODES
                .iter()
                .map(|code| (*code).to_string())
                .collect()
        }
    };

    let num_samples = config
        .get("num_samples")
        .and_then(yaml_serde::Value::as_i64)
        .filter(|&n| n > 0 && n <= 10_000) // 164 tasks * 24 live configs ≈ 3936; 10K gives headroom
        .map(|n| n as usize);

    let timeout_secs = config
        .get("timeout_secs")
        .and_then(yaml_serde::Value::as_i64)
        .unwrap_or(30)
        .clamp(1, 600) as u64; // cap at 10 minutes

    let eval_image = docker
        .images
        .get("multipl_e_eval")
        .map_or(MULTIPLE_DEFAULT_IMAGE, std::string::String::as_str)
        .to_string();

    Ok(MultiPLEConfig {
        languages,
        num_samples,
        timeout_secs,
        eval_image,
    })
}

fn download_and_filter(cfg: &MultiPLEConfig) -> Result<Vec<MultiPLEInstance>> {
    use std::thread;

    const MAX_CONCURRENT_DOWNLOADS: usize = 8;
    let languages: Vec<String> = cfg.languages.clone();
    let num_samples = cfg.num_samples;

    if languages.is_empty() {
        return Err(anyhow::anyhow!("MultiPL-E requires at least one language"));
    }
    for lang in &languages {
        if !LANGUAGE_CODES.contains(&lang.as_str()) {
            return Err(anyhow::anyhow!(
                "required MultiPL-E language '{lang}' is not published as humaneval-{lang}"
            ));
        }
    }

    // Download datasets in parallel using chunked batched thread scopes (rate limiting).
    // A failed required language is fatal; silently dropping it would make the
    // reported pass@1 describe only a subset of the requested benchmark.
    let mut all_items: Vec<MultiPLEInstance> = Vec::new();
    for chunk in languages.chunks(MAX_CONCURRENT_DOWNLOADS) {
        thread::scope(|s| -> Result<()> {
            let mut handles = Vec::new();
            for lang in chunk {
                let lang = lang.clone();
                let config_name = dataset_config_name(&lang);
                println!("  MultiPL-E: downloading {config_name} for language '{lang}'");
                handles.push(s.spawn(move || -> Result<Vec<MultiPLEInstance>> {
                    let mut items =
                        download_language_dataset(&lang, &config_name).with_context(|| {
                            format!("required MultiPL-E language '{lang}' failed to load")
                        })?;
                    items.sort_by(|a, b| a.task_id.cmp(&b.task_id));
                    if let Some(n) = num_samples
                        && n < items.len()
                    {
                        items.truncate(n);
                    }
                    for item in &mut items {
                        item.language = lang.clone();
                    }
                    Ok(items)
                }));
            }
            for handle in handles {
                let items = handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("MultiPL-E dataset download thread panicked"))??;
                all_items.extend(items);
            }
            Ok(())
        })?;
    }

    if all_items.is_empty() {
        return Err(anyhow::anyhow!("MultiPL-E downloaded no instances"));
    }
    // Hub pagination and thread completion order must not change runner IDs
    // between runs or models.
    all_items.sort_by(|a, b| {
        a.language
            .cmp(&b.language)
            .then_with(|| a.task_id.cmp(&b.task_id))
    });
    Ok(all_items)
}

fn validate_instances(instances: &[MultiPLEInstance]) -> Result<()> {
    if instances.is_empty() {
        return Err(anyhow::anyhow!("MultiPL-E dataset returned no rows"));
    }

    // Validate field sizes to prevent resource exhaustion and require a
    // stable, unique dataset identifier for every row.
    const MAX_FIELD_SIZE: usize = 128 * 1024;
    let mut ids = std::collections::HashSet::new();
    for instance in instances {
        if instance.task_id.trim().is_empty() {
            return Err(anyhow::anyhow!("MultiPL-E row has an empty name/task_id"));
        }
        if !ids.insert(instance.task_id.clone()) {
            return Err(anyhow::anyhow!(
                "MultiPL-E dataset contains duplicate task id {:?}",
                instance.task_id
            ));
        }
        for (field, value) in [
            ("prompt", &instance.prompt),
            ("tests", &instance.test),
            ("original", &instance.canonical_solution),
            ("code_v", &instance.code_v),
        ] {
            if value.len() > MAX_FIELD_SIZE {
                return Err(anyhow::anyhow!(
                    "Instance {field} exceeds max size ({} > {} bytes) for task {}",
                    value.len(),
                    MAX_FIELD_SIZE,
                    instance.task_id
                ));
            }
        }
    }
    Ok(())
}

fn download_language_dataset(lang: &str, config_name: &str) -> Result<Vec<MultiPLEInstance>> {
    // Include the live-schema version in the filename.  The old downloader
    // cached `humaneval-<lang>-reworded` rows under `humaneval-<lang>.jsonl`;
    // those rows must not be reused for the corrected config/field contract.
    let cache_path = if config_name == dataset_config_name(lang) {
        dataset_cache_path(lang)
    } else {
        dataset_cache_path_for_config(config_name)
    };
    load_language_dataset_with(&cache_path, || download_language_rows(config_name))
}

fn download_language_rows(config_name: &str) -> Result<Vec<MultiPLEInstance>> {
    let client = reqwest::blocking::Client::builder().build()?;
    download_language_rows_from(&client, crate::datasets::HF_DATASETS_API, config_name)
}

fn download_language_rows_from(
    client: &reqwest::blocking::Client,
    api_url: &str,
    config_name: &str,
) -> Result<Vec<MultiPLEInstance>> {
    const PAGE_SIZE: usize = 100;
    let mut instances = Vec::new();
    let mut offset = 0usize;
    let mut expected_total: Option<usize> = None;

    loop {
        let url = reqwest::Url::parse_with_params(
            api_url,
            &[
                ("dataset", MULTIPLE_DATASET),
                ("config", config_name),
                ("split", "test"),
                ("offset", &offset.to_string()),
                ("length", &PAGE_SIZE.to_string()),
            ],
        )?;
        let response: JsonValue = client
            .get(url)
            .send()?
            .error_for_status()?
            .json()
            .with_context(|| format!("invalid MultiPL-E response for {config_name}"))?;
        let rows = response
            .get("rows")
            .and_then(|value| value.as_array())
            .ok_or_else(|| {
                anyhow::anyhow!("MultiPL-E response for {config_name} has no rows array")
            })?;
        if let Some(total) = response
            .get("num_rows_total")
            .and_then(serde_json::Value::as_u64)
            .map(usize::try_from)
            .transpose()
            .map_err(|_| anyhow::anyhow!("MultiPL-E row total is too large"))?
        {
            if let Some(expected) = expected_total
                && expected != total
            {
                anyhow::bail!("MultiPL-E row total changed during pagination");
            }
            expected_total = Some(total);
        }

        let page_len = rows.len();
        if page_len == 0 {
            if instances.is_empty() {
                anyhow::bail!("MultiPL-E dataset returned no rows");
            }
            break;
        }
        for row_value in rows {
            let row = row_value
                .get("row")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing row in MultiPL-E dataset response"))?;
            instances.push(
                serde_json::from_value::<MultiPLEInstance>(row)
                    .with_context(|| format!("invalid MultiPL-E row in {config_name}"))?,
            );
        }

        if let Some(total) = expected_total {
            if instances.len() > total {
                anyhow::bail!("MultiPL-E download exceeded its declared row count");
            }
            if instances.len() == total {
                break;
            }
            if page_len < PAGE_SIZE {
                anyhow::bail!(
                    "MultiPL-E download ended at {} of {} rows",
                    instances.len(),
                    total
                );
            }
        } else if page_len < PAGE_SIZE {
            break;
        }
        offset += page_len;
    }

    if expected_total.is_some_and(|total| instances.len() != total) {
        anyhow::bail!("MultiPL-E download is incomplete");
    }
    validate_instances(&instances)?;
    instances.sort_by(|a, b| a.task_id.cmp(&b.task_id));
    Ok(instances)
}

fn language_cache_marker(path: &Path) -> PathBuf {
    path.with_extension("complete")
}

fn load_language_dataset_with<F>(cache_path: &Path, mut fetch: F) -> Result<Vec<MultiPLEInstance>>
where
    F: FnMut() -> Result<Vec<MultiPLEInstance>>,
{
    let marker_path = language_cache_marker(cache_path);
    if cache_path.exists() && marker_path.exists() {
        let expected_count = fs::read_to_string(&marker_path)
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok());
        match read_cached_dataset(cache_path) {
            Ok(instances) if expected_count == Some(instances.len()) && !instances.is_empty() => {
                return Ok(instances);
            }
            Ok(_) => eprintln!("  Warning: MultiPL-E cache is partial; downloading again"),
            Err(error) => {
                eprintln!("  Warning: MultiPL-E cache is invalid, downloading again ({error:#})");
            }
        }
    }

    let instances = fetch()?;
    validate_instances(&instances)?;
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = cache_path.with_extension(format!("jsonl.tmp.{}", std::process::id()));
    let marker_tmp = marker_path.with_extension(format!("complete.tmp.{}", std::process::id()));
    let write_result = (|| -> Result<()> {
        let mut file = fs::File::create(&tmp_path)?;
        for instance in &instances {
            writeln!(file, "{}", serde_json::to_string(instance)?)?;
        }
        file.sync_all()?;
        fs::write(&marker_tmp, format!("{}\n", instances.len()))?;
        fs::rename(&tmp_path, cache_path)?;
        fs::rename(&marker_tmp, &marker_path)?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
        let _ = fs::remove_file(&marker_tmp);
    }
    write_result?;
    Ok(instances)
}

fn dataset_cache_path(lang: &str) -> PathBuf {
    dataset_cache_path_for_config(&dataset_config_name(lang))
}

fn dataset_cache_path_for_config(config_name: &str) -> PathBuf {
    let safe_config: String = config_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("multipl_e")
        .join(format!("{safe_config}-live.jsonl"))
}

fn read_cached_dataset(path: &Path) -> Result<Vec<MultiPLEInstance>> {
    let content = fs::read_to_string(path)?;
    let mut instances = content
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            serde_json::from_str(line)
                .with_context(|| format!("invalid MultiPL-E cache row in {}", path.display()))
        })
        .collect::<Result<Vec<MultiPLEInstance>>>()?;
    instances.sort_by(|a, b| a.task_id.cmp(&b.task_id));
    validate_instances(&instances)?;
    Ok(instances)
}

/// Extract code from the model response, stripping markdown fences and explanations.
fn extract_code(response: &str) -> String {
    let trimmed = response.trim();

    // Try to extract from markdown code fences first
    if let Some(first_fence) = trimmed.find("```") {
        let after_first = &trimmed[first_fence + 3..];

        // Check if there's a language identifier on the first line (e.g., ```python)
        let (content_start, rest) = if let Some(newline_pos) = after_first.find('\n') {
            let first_line = after_first[..newline_pos].trim();
            if first_line.is_empty()
                || first_line
                    .chars()
                    .all(|c| c.is_ascii_alphabetic() || c == '#' || c == '-' || c.is_ascii_digit())
            {
                // Language identifier line
                (
                    &after_first[newline_pos + 1..],
                    &after_first[newline_pos + 1..],
                )
            } else {
                // Content starts immediately after ```
                (after_first, after_first)
            }
        } else {
            // No newline, all content is on one line after ```
            (after_first, after_first)
        };

        if let Some(second_fence) = rest.find("```") {
            return content_start[..second_fence].trim().to_string();
        }
        // Unclosed fence: return content_start (already stripped opening fence + lang id)
        return content_start.trim().to_string();
    }

    trimmed.to_string()
}

/// Evaluate multiple instances of the same language in a single Docker container call.
/// This dramatically reduces container launch overhead compared to evaluating one at a time.
///
/// # Arguments
/// * `instances` - Vector of (instance, `generated_code`) pairs, all for the same language
/// * `cfg` - The MultiPL-E config with Docker settings
///
/// # Returns
/// A vector of booleans indicating whether each instance passed, in the same order as input.
fn evaluate_batch_in_docker(
    batch: &[(MultiPLEInstance, String)],
    cfg: &MultiPLEConfig,
) -> Result<Vec<bool>> {
    // All instances in the batch must be the same language
    let language = batch
        .first()
        .map(|(inst, _)| inst.language.as_str())
        .ok_or_else(|| anyhow::anyhow!("Empty batch"))?;

    // Validate generated code sizes
    const MAX_CODE_SIZE: usize = 64 * 1024;
    for (inst, code) in batch {
        if code.len() > MAX_CODE_SIZE {
            return Err(anyhow::anyhow!(
                "Generated code exceeds maximum size ({}/{} bytes) for task {}",
                code.len(),
                MAX_CODE_SIZE,
                inst.task_id
            ));
        }
    }

    // Create a temporary directory for this batch
    let run_dir = tempfile::tempdir_in(
        dirs::cache_dir()
            .unwrap_or_default()
            .join("llm-benchmark-runner")
            .join("multipl_e_runs"),
    )
    .context("failed to create temp dir for MultiPL-E batch evaluation")?;

    // Write each program to a separate file
    for (i, (instance, generated_code)) in batch.iter().enumerate() {
        let program = if instance.language == "py" {
            format!(
                "{}{}",
                replace_python_pass(&instance.prompt, generated_code),
                instance.test
            )
        } else {
            format!("{}{}{}", instance.prompt, generated_code, instance.test)
        };
        fs::write(run_dir.path().join(format!("program_{i}")), &program)?;
    }

    // Write a batch evaluation script that processes all programs
    let batch_script = r#"
import json
import sys
from containerized_eval import eval_string_script

language = sys.argv[1]
num_tasks = int(sys.argv[2])

results = []
for i in range(num_tasks):
    program = open(f"/work/program_{i}").read()
    try:
        result = eval_string_script(language, program)
        passed = result["status"] == "OK"
    except Exception as e:
        passed = False
    results.append({"index": i, "passed": passed})

print(json.dumps(results))
"#;
    fs::write(run_dir.path().join("batch_eval.py"), batch_script)?;

    // Run batch evaluation in Docker
    let mut docker = DockerRunConfig::new(
        &cfg.eval_image,
        vec![
            "python3".to_string(),
            "/work/batch_eval.py".to_string(),
            language.to_string(),
            batch.len().to_string(),
        ],
        // Scale timeout with batch size, capped at 4 hours to prevent runaway execution
        cfg.timeout_secs
            .max(1)
            .saturating_mul(batch.len() as u64)
            .min(14400),
    );
    docker
        .mounts
        .push(DockerMount::readwrite(run_dir.path(), "/work"));
    docker.workdir = Some("/work".to_string());
    docker.network_none = true;
    docker.read_only_root = true;
    docker.name_prefix = "llm-benchmark-runner-multipl-e-batch".to_string();

    let output = DockerRunner::run(&docker)
        .with_context(|| format!("Docker batch evaluation failed for {} tasks", batch.len()))?;

    if !output.success() {
        return Err(anyhow::anyhow!(
            "Docker batch evaluation did not complete: {}",
            output.error_message()
        ));
    }

    let stdout = output.stdout.trim();
    let results = serde_json::from_str::<Vec<serde_json::Value>>(stdout).with_context(|| {
        format!(
            "unexpected MultiPL-E batch eval output: {}",
            stdout.chars().take(200).collect::<String>()
        )
    })?;
    let mut passed_map = std::collections::HashMap::new();
    for result in &results {
        let idx = result
            .get("index")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("batch eval row is missing index"))?;
        let passed = result
            .get("passed")
            .and_then(serde_json::Value::as_bool)
            .ok_or_else(|| anyhow::anyhow!("batch eval row is missing passed"))?;
        passed_map.insert(idx, passed);
    }
    batch
        .iter()
        .enumerate()
        .map(|(idx, _)| {
            passed_map
                .get(&(idx as u64))
                .copied()
                .ok_or_else(|| anyhow::anyhow!("batch eval omitted task index {idx}"))
        })
        .collect()
}

/// Replace the first Python `pass` keyword with generated code, using word-boundary awareness
/// to avoid replacing substrings like `password`, `passenger`, `bypass`, etc.
fn replace_python_pass(prompt: &str, generated_code: &str) -> String {
    let mut replaced = false;
    prompt
        .lines()
        .map(|line| {
            if !replaced {
                let trimmed = line.trim();
                if trimmed == "pass" {
                    replaced = true;
                    let indent = line.len() - trimmed.len();
                    let indent_str = " ".repeat(indent);
                    return generated_code
                        .lines()
                        .map(|code_line| format!("{}{}", indent_str, code_line.trim_start()))
                        .collect::<Vec<_>>()
                        .join("\n");
                }
            }
            line.to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_instance(language: &str, id: &str) -> MultiPLEInstance {
        MultiPLEInstance {
            task_id: id.to_string(),
            prompt: "prompt".to_string(),
            canonical_solution: "original.py".to_string(),
            test: "tests".to_string(),
            code_v: String::new(),
            language: language.to_string(),
        }
    }

    #[test]
    fn extract_code_from_markdown_fence() {
        let response = "Here's the code:\n\n```python\ndef foo():\n    return 42\n```";
        let code = extract_code(response);
        assert!(code.contains("def foo()"));
        assert!(code.contains("return 42"));
        assert!(!code.contains("```"));
    }

    #[test]
    fn extract_code_without_fence() {
        let response = "def foo():\n    return 42";
        let code = extract_code(response);
        assert_eq!(code, "def foo():\n    return 42");
    }

    #[test]
    fn extract_code_empty_response() {
        let code = extract_code("");
        assert_eq!(code, "");
    }

    #[test]
    fn extract_code_whitespace_only() {
        let code = extract_code("   \n  ");
        assert_eq!(code, "");
    }

    #[test]
    fn replace_python_pass_preserves_password() {
        let prompt = "def login(password, bypass=True):\n    pass\n";
        let code = "    return True";
        let result = replace_python_pass(prompt, code);
        assert!(result.contains("password"));
        assert!(result.contains("bypass"));
        assert!(result.contains("return True"));
        assert!(!result.contains("    pass"));
    }

    #[test]
    fn replace_python_pass_simple() {
        let prompt = "def foo():\n    pass\n";
        let code = "    return 42";
        let result = replace_python_pass(prompt, code);
        assert_eq!(result, "def foo():\n    return 42");
    }

    #[test]
    fn replace_python_pass_replaces_only_first() {
        let prompt = "class Foo:\n    pass\n\nclass Bar:\n    pass\n";
        let code = "    return 42";
        let result = replace_python_pass(prompt, code);
        assert!(
            result.contains("return 42"),
            "First pass should be replaced"
        );
        // Second `pass` should remain
        let lines: Vec<&str> = result.lines().collect();
        assert!(
            lines.iter().any(|l| l.trim() == "pass"),
            "Second pass should remain"
        );
    }

    #[test]
    fn language_codes_contain_cs_and_rs() {
        let cs = LANGUAGE_CODES.contains(&"cs");
        let rs = LANGUAGE_CODES.contains(&"rs");
        assert!(cs, "C# should be in language codes");
        assert!(rs, "Rust should be in language codes");
    }

    #[test]
    fn default_config_uses_all_languages() {
        let config = yaml_serde::Value::Null;
        let parsed = parse_config(&config).unwrap();
        let all_codes: Vec<_> = LANGUAGE_CODES
            .iter()
            .map(|code| (*code).to_string())
            .collect();
        for code in &all_codes {
            assert!(
                parsed.languages.contains(code),
                "default should include '{code}'"
            );
        }
    }

    #[test]
    fn timeout_secs_capped_at_600() {
        let config: yaml_serde::Value = yaml_serde::from_str(
            r"
            languages: [python]
            timeout_secs: 999999
            ",
        )
        .unwrap();
        let parsed = parse_config(&config).unwrap();
        assert!(
            parsed.timeout_secs <= 600,
            "timeout_secs should be capped at 600"
        );
    }

    #[test]
    fn malformed_extract_code() {
        assert_eq!(extract_code(""), "");
        assert_eq!(extract_code("   "), "");
        assert_eq!(extract_code("just text"), "just text");
    }

    #[test]
    fn config_language_filter() {
        let config: yaml_serde::Value = yaml_serde::from_str(
            r"
            languages: [go, java]
            num_samples: 10
            timeout_secs: 60
            ",
        )
        .unwrap();
        let parsed = parse_config(&config).unwrap();
        assert_eq!(parsed.languages, vec!["go".to_string(), "java".to_string()]);
        assert_eq!(parsed.num_samples, Some(10));
        assert_eq!(parsed.timeout_secs, 60);
    }

    #[test]
    fn extract_code_nested_fences() {
        // A code block containing a fence line inside should stop at the first closing fence
        let response = "```python\ndef foo():\n    print('```')\n    return 42\n```";
        let code = extract_code(response);
        // Should extract up to the first closing fence
        assert!(code.contains("def foo()"));
    }

    #[test]
    fn extract_code_unclosed_fence() {
        // When there's an opening fence but no closing fence,
        // should strip the opening fence and return the code content
        let response = "```python\ndef foo():\n    return 42";
        let code = extract_code(response);
        // Opening fence and language identifier should be stripped
        assert!(!code.contains("```"));
        assert!(code.contains("def foo()"));
        assert!(code.contains("return 42"));
    }

    #[test]
    fn num_samples_bounds_check() {
        // Negative values should be filtered out
        let config: yaml_serde::Value = yaml_serde::from_str(
            r"
            num_samples: -5
            ",
        )
        .unwrap();
        let parsed = parse_config(&config).unwrap();
        assert_eq!(parsed.num_samples, None);

        // Valid values should pass through
        let config: yaml_serde::Value = yaml_serde::from_str(
            r"
            num_samples: 10
            ",
        )
        .unwrap();
        let parsed = parse_config(&config).unwrap();
        assert_eq!(parsed.num_samples, Some(10));

        // Values above 10K should be rejected
        let config: yaml_serde::Value = yaml_serde::from_str(
            r"
            num_samples: 10001
            ",
        )
        .unwrap();
        let parsed = parse_config(&config).unwrap();
        assert_eq!(parsed.num_samples, None, "10001 should exceed cap");
    }

    #[test]
    fn live_hub_row_uses_name_original_and_tests_fields() {
        let row = serde_json::json!({
            "name": "HumanEval_0_example",
            "language": "js",
            "prompt": "function example() {\n",
            "doctests": "transform",
            "original": "/tmp/originals/HumanEval_0_example.py",
            "prompt_terminology": "reworded",
            "tests": "}\nfunction test() {}\n",
            "stop_tokens": ["\\n}"]
        });
        let instance: MultiPLEInstance = serde_json::from_value(row).unwrap();
        assert_eq!(instance.task_id, "HumanEval_0_example");
        assert_eq!(
            instance.canonical_solution,
            "/tmp/originals/HumanEval_0_example.py"
        );
        assert!(instance.test.starts_with('}'));
        assert_eq!(dataset_config_name("js"), "humaneval-js");
    }

    #[test]
    fn legacy_cache_fields_remain_readable() {
        let row = serde_json::json!({
            "task_id": "HumanEval_1_legacy",
            "prompt": "prompt",
            "canonical_solution": "solution",
            "test": "test",
            "code_v": "code",
            "language": "rs"
        });
        let instance: MultiPLEInstance = serde_json::from_value(row).unwrap();
        assert_eq!(instance.task_id, "HumanEval_1_legacy");
        assert_eq!(instance.canonical_solution, "solution");
        assert_eq!(instance.test, "test");
    }

    #[test]
    fn hub_download_paginates_and_rejects_partial_pages() {
        let mut server = mockito::Server::new();
        let row = |index: usize| {
            serde_json::json!({"row": {
                "name": format!("task-{index:03}"),
                "prompt": "prompt",
                "original": "original.py",
                "tests": "tests"
            }})
        };
        let first_rows: Vec<JsonValue> = (0..100).map(&row).collect();
        let first = server
            .mock("GET", "/rows")
            .match_query(mockito::Matcher::UrlEncoded("offset".into(), "0".into()))
            .with_status(200)
            .with_body(serde_json::json!({"num_rows_total": 101, "rows": first_rows}).to_string())
            .create();
        let second = server
            .mock("GET", "/rows")
            .match_query(mockito::Matcher::UrlEncoded("offset".into(), "100".into()))
            .with_status(200)
            .with_body(serde_json::json!({"num_rows_total": 101, "rows": [row(100)]}).to_string())
            .create();
        let client = reqwest::blocking::Client::new();
        let rows =
            download_language_rows_from(&client, &format!("{}/rows", server.url()), "humaneval-js")
                .unwrap();
        assert_eq!(rows.len(), 101);
        first.assert();
        second.assert();

        let mut partial_server = mockito::Server::new();
        let partial = partial_server
            .mock("GET", "/rows")
            .match_query(mockito::Matcher::Any)
            .with_status(200)
            .with_body(serde_json::json!({"num_rows_total": 2, "rows": [row(0)]}).to_string())
            .create();
        assert!(
            download_language_rows_from(
                &client,
                &format!("{}/rows", partial_server.url()),
                "humaneval-js",
            )
            .is_err()
        );
        partial.assert();
    }

    #[test]
    fn language_cache_recovers_from_partial_or_failed_downloads() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = tmp.path().join("language.jsonl");
        let result = load_language_dataset_with(&cache, || Err(anyhow::anyhow!("download failed")));
        assert!(result.is_err());
        assert!(!cache.exists());

        let loaded =
            load_language_dataset_with(&cache, || Ok(vec![test_instance("js", "fresh")])).unwrap();
        assert_eq!(loaded.len(), 1);
        assert!(language_cache_marker(&cache).exists());

        fs::write(&cache, b"not json\n").unwrap();
        let recovered =
            load_language_dataset_with(&cache, || Ok(vec![test_instance("js", "recovered")]))
                .unwrap();
        assert_eq!(recovered[0].task_id, "recovered");
    }

    #[test]
    fn required_language_failure_is_not_silently_skipped() {
        let cfg = MultiPLEConfig {
            languages: vec!["not-a-live-language".to_string()],
            num_samples: None,
            timeout_secs: 30,
            eval_image: MULTIPLE_DEFAULT_IMAGE.to_string(),
        };
        let error = download_and_filter(&cfg).unwrap_err();
        assert!(error.to_string().contains("required MultiPL-E language"));
    }

    #[test]
    fn code_pairs_use_runner_ids_with_shuffled_results() {
        let items = vec![
            test_instance("js", "dataset-a"),
            test_instance("js", "dataset-b"),
        ];
        let generated = HashMap::from([
            ("task-0".to_string(), "code-zero".to_string()),
            ("task-1".to_string(), "code-one".to_string()),
        ]);
        let results = vec![
            TaskResult::new("task-1", false, 0.0, vec![]),
            TaskResult::new("task-0", false, 0.0, vec![]),
            TaskResult::new("task-99", false, 0.0, vec![]),
        ];
        let pairs = collect_code_pairs(&items, &generated, &results);
        assert_eq!(pairs.len(), 2);
        let by_runner_id: HashMap<_, _> = pairs
            .iter()
            .map(|(item, code, runner_id)| {
                (runner_id.as_str(), (item.task_id.as_str(), code.as_str()))
            })
            .collect();
        assert_eq!(
            by_runner_id.get("task-0"),
            Some(&("dataset-a", "code-zero"))
        );
        assert_eq!(by_runner_id.get("task-1"), Some(&("dataset-b", "code-one")));
    }

    #[test]
    fn dataset_metadata_keeps_ids_stable_if_items_are_reordered() {
        let original = [
            test_instance("js", "dataset-a"),
            test_instance("js", "dataset-b"),
        ];
        let generated = HashMap::from([
            ("task-0".to_string(), "code-zero".to_string()),
            ("task-1".to_string(), "code-one".to_string()),
        ]);
        let mut first = TaskResult::new("task-0", false, 0.0, vec![]);
        first.metadata = Some(serde_json::json!({
            "task_id": "dataset-a",
            "runner_task_id": "task-0",
            "language": "js"
        }));
        let mut second = TaskResult::new("task-1", false, 0.0, vec![]);
        second.metadata = Some(serde_json::json!({
            "task_id": "dataset-b",
            "runner_task_id": "task-1",
            "language": "js"
        }));
        let reordered = vec![original[1].clone(), original[0].clone()];
        let pairs = collect_code_pairs(&reordered, &generated, &[first, second]);
        let by_runner_id: HashMap<_, _> = pairs
            .iter()
            .map(|(item, code, runner_id)| {
                (runner_id.as_str(), (item.task_id.as_str(), code.as_str()))
            })
            .collect();
        assert_eq!(
            by_runner_id.get("task-0"),
            Some(&("dataset-a", "code-zero"))
        );
        assert_eq!(by_runner_id.get("task-1"), Some(&("dataset-b", "code-one")));
    }

    #[test]
    fn placeholder_checkpoint_resume_is_disabled() {
        assert!(!MultiPLEBenchmark::default().supports_task_resume());
    }
}
