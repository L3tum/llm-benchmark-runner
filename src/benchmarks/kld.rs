use crate::benchmarks::Benchmark;
use crate::benchmarks::mmlu_pro::MmluProBenchmark;
use crate::client::LogprobEntry;
use crate::config::Model;
use crate::shared::{
    BenchmarkCategory, BenchmarkResult, BreakdownTable, Diagnostic, Score, ScoreUnit, TaskResult,
    TestAggregate,
};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::sync::Mutex;

/// Internal sentinel for legacy flat logprobs, which have no content-position
/// information and therefore retain their original token-based KL semantics.
const LEGACY_LOGPROB_POSITION: usize = usize::MAX;

/// A logprob candidate at a particular token position in a generated sequence.
///
/// The client API returns logprobs as a flat list.  KLD persists the position
/// explicitly so that candidates at different positions are not collapsed when
/// the same token occurs more than once.  `token_index` is written as an
/// alias for readers which use that name; both fields always contain the same
/// position.
#[derive(Debug, Clone, PartialEq)]
pub struct KldLogprobEntry {
    pub position: usize,
    pub token: String,
    pub logprob: f64,
}

/// A position-preserving sequence of logprob candidates.
pub type KldLogprobSequence = Vec<KldLogprobEntry>;

impl Serialize for KldLogprobEntry {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        let positioned = self.position != LEGACY_LOGPROB_POSITION;
        let mut state =
            serializer.serialize_struct("KldLogprobEntry", if positioned { 4 } else { 2 })?;
        if positioned {
            state.serialize_field("position", &self.position)?;
            state.serialize_field("token_index", &self.position)?;
        }
        state.serialize_field("token", &self.token)?;
        let logprob = if self.logprob.is_finite() {
            serde_json::json!(self.logprob)
        } else {
            serde_json::Value::String(kld_number_text(self.logprob).to_string())
        };
        state.serialize_field("logprob", &logprob)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for KldLogprobEntry {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        let token = value
            .get("token")
            .and_then(|v| v.as_str())
            .ok_or_else(|| serde::de::Error::custom("missing KLD token"))?
            .to_string();
        let logprob = value
            .get("logprob")
            .and_then(json_f64)
            .ok_or_else(|| serde::de::Error::custom("missing KLD logprob"))?;
        let position = ["position", "token_index", "index", "token_position"]
            .iter()
            .find_map(|key| value.get(*key).and_then(json_usize))
            .unwrap_or(LEGACY_LOGPROB_POSITION);
        Ok(Self {
            position,
            token,
            logprob,
        })
    }
}

fn kld_number_text(value: f64) -> &'static str {
    if value.is_nan() {
        "NaN"
    } else if value == f64::INFINITY {
        "Infinity"
    } else if value == f64::NEG_INFINITY {
        "-Infinity"
    } else {
        // This branch is only used for finite values by the serializer and
        // JSON helpers.  Keeping a static representation avoids allocating a
        // non-finite JSON number (serde_json represents those as null).
        "finite"
    }
}

fn json_f64(value: &serde_json::Value) -> Option<f64> {
    if let Some(number) = value.as_f64() {
        return Some(number);
    }
    let text = value.as_str()?;
    match text.trim().to_ascii_lowercase().as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => Some(f64::INFINITY),
        "-inf" | "-infinity" => Some(f64::NEG_INFINITY),
        "nan" => Some(f64::NAN),
        _ => text.parse::<f64>().ok(),
    }
}

fn json_usize(value: &serde_json::Value) -> Option<usize> {
    value
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .or_else(|| value.as_str().and_then(|s| s.parse::<usize>().ok()))
}

/// JSON has no Infinity/NaN number.  Use explicit strings rather than allowing
/// `serde_json` to turn them into null and silently lose a prompt.
fn kld_json(value: f64) -> serde_json::Value {
    if value.is_finite() {
        serde_json::json!(value)
    } else {
        serde_json::Value::String(kld_number_text(value).to_string())
    }
}

fn kld_score(value: f64) -> Score {
    if value.is_finite() {
        return Score::float(value, ScoreUnit::Kld);
    }
    // ScoreValue::Float cannot be represented in JSON when it is non-finite.
    // A text score with the KLD unit round-trips and still renders as Infinity.
    let mut score = Score::text(kld_number_text(value).to_string());
    score.unit = ScoreUnit::Kld;
    score
}

fn average_kld(values: &[f64]) -> f64 {
    if values.is_empty() {
        f64::INFINITY
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

/// Filter a KLD `BenchmarkResult` so its breakdown/raw only contain pairs and
/// per-model scores relevant to a comparison. Moved here from `report.rs` so the
/// generic comparison-report filter stays benchmark-agnostic.
#[must_use]
pub fn filter_kld_by_models(
    result: &BenchmarkResult,
    model_names: &HashSet<&str>,
) -> BenchmarkResult {
    let mut filtered = result.clone();
    if let Some(breakdown) = filtered.breakdowns.get_mut("pairwise_kld") {
        // Filter pairwise rows to only include pairs where both models are in the comparison.
        let filtered_rows = breakdown
            .rows
            .iter()
            .filter(|(key, _)| {
                // Pair keys are formatted "{a}_vs_{b}"; split on the full
                // "_vs_" delimiter so model names containing underscores are
                // parsed correctly (model_a_vs_model_b must yield a/b, not a
                // truncated at the first underscore).
                if let Some((a, b)) = key.split_once("_vs_") {
                    model_names.contains(a) && model_names.contains(b)
                } else {
                    false
                }
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        breakdown.rows = filtered_rows;
        // Also filter avg_kld_to_others from the raw field.
        if let Some(raw_obj) = result.raw.as_object() {
            let filtered_avg = raw_obj
                .get("avg_kld_to_others")
                .and_then(|v| v.as_object())
                .map(|avg| {
                    avg.iter()
                        .filter(|(name, _)| model_names.contains(name.as_str()))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect::<serde_json::Map<_, _>>()
                });
            if let Some(filtered_avg) = filtered_avg {
                filtered.raw["avg_kld_to_others"] = serde_json::Value::Object(filtered_avg);
            }
        }
    }
    filtered
}

fn load_prompts_from_file(path: &str, num_prompts: usize) -> Result<Vec<String>> {
    let content = fs::read_to_string(path)?;
    // Try JSON array first
    if let Ok(strings) = serde_json::from_str::<Vec<String>>(&content) {
        Ok(strings.into_iter().take(num_prompts).collect())
    } else {
        // Fallback: newline-separated text, skip empty lines
        let prompts: Vec<String> = content
            .lines()
            .filter(|line| !line.trim().is_empty())
            .take(num_prompts)
            .map(std::string::ToString::to_string)
            .collect();
        Ok(prompts)
    }
}

pub struct KldBenchmark {
    state: Mutex<KldState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct KldState {
    prompts: Vec<String>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for KldBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(KldState {
                prompts: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

trait LogprobPosition {
    fn token(&self) -> &str;
    fn logprob(&self) -> f64;
    /// `None` denotes legacy token-only mass; `Some(position)` denotes a
    /// position-preserving content entry.
    fn kl_position(&self, fallback: usize) -> Option<usize>;
}

impl LogprobPosition for LogprobEntry {
    fn token(&self) -> &str {
        &self.token
    }

    fn logprob(&self) -> f64 {
        self.logprob
    }

    fn kl_position(&self, _fallback: usize) -> Option<usize> {
        // The legacy flat API never had content positions.  Keep its original
        // token-based aggregation instead of inventing candidate indices.
        None
    }
}

impl LogprobPosition for KldLogprobEntry {
    fn token(&self) -> &str {
        &self.token
    }

    fn logprob(&self) -> f64 {
        self.logprob
    }

    fn kl_position(&self, _fallback: usize) -> Option<usize> {
        (self.position != LEGACY_LOGPROB_POSITION).then_some(self.position)
    }
}

/// Compute KL over token mass.  Positioned entries use `(position, token)`;
/// legacy flat entries retain their original token-only keys.  Duplicate
/// candidates at one position are summed, never overwritten.
fn compute_kl_from_logprobs<T: LogprobPosition, U: LogprobPosition>(
    logprobs_a: &[T],
    logprobs_b: &[U],
) -> f64 {
    if logprobs_a.is_empty() || logprobs_b.is_empty() {
        return f64::INFINITY;
    }

    fn logprobs_to_dist<T: LogprobPosition>(
        lp: &[T],
        positioned: bool,
    ) -> BTreeMap<(Option<usize>, String), f64> {
        let max_logprob = lp
            .iter()
            .map(LogprobPosition::logprob)
            .filter(|value| !value.is_nan())
            .fold(f64::NEG_INFINITY, f64::max);
        if !max_logprob.is_finite() {
            return BTreeMap::new();
        }

        let mut dist: BTreeMap<(Option<usize>, String), f64> = BTreeMap::new();
        for (index, entry) in lp.iter().enumerate() {
            let logprob = entry.logprob();
            if logprob.is_nan() || logprob == f64::INFINITY {
                continue;
            }
            let exp = (logprob - max_logprob).exp();
            if exp > 0.0 && exp.is_finite() {
                let key = (
                    if positioned {
                        entry.kl_position(index)
                    } else {
                        None
                    },
                    entry.token().to_string(),
                );
                *dist.entry(key).or_insert(0.0) += exp;
            }
        }
        let total: f64 = dist.values().sum();
        if total == 0.0 || !total.is_finite() {
            return BTreeMap::new();
        }
        for val in dist.values_mut() {
            let normalized = *val / total;
            // Epsilon floor to prevent NaN from subsequent division-by-zero.
            *val = normalized.max(f64::EPSILON);
        }
        dist
    }

    // Fully positioned sequences retain content-position semantics.  If
    // either side is legacy flat data, use the old token-only comparison for
    // both sides; legacy entries do not carry enough information to reconstruct
    // candidate-to-content-position grouping.
    let positioned = logprobs_a
        .iter()
        .all(|entry| entry.kl_position(0).is_some())
        && logprobs_b
            .iter()
            .all(|entry| entry.kl_position(0).is_some());
    let dist_a = logprobs_to_dist(logprobs_a, positioned);
    let dist_b = logprobs_to_dist(logprobs_b, positioned);
    if dist_a.is_empty() || dist_b.is_empty() {
        return f64::INFINITY;
    }

    let mut kl = 0.0;
    for ((position, token), p) in &dist_a {
        let q = dist_b
            .get(&(*position, token.clone()))
            .copied()
            .unwrap_or(0.0);
        if *p > 0.0 {
            if q > 0.0 {
                kl += p * (p / q).ln();
            } else {
                return f64::INFINITY;
            }
        }
    }
    kl
}

fn position_from_value(value: &serde_json::Value) -> Option<usize> {
    ["position", "token_index", "index", "token_position"]
        .iter()
        .find_map(|key| value.get(*key).and_then(json_usize))
}

fn parse_logprob_entry(
    value: &serde_json::Value,
    fallback_position: usize,
) -> Option<KldLogprobEntry> {
    Some(KldLogprobEntry {
        position: position_from_value(value).unwrap_or(fallback_position),
        token: value.get("token")?.as_str()?.to_string(),
        logprob: json_f64(value.get("logprob")?)?,
    })
}

const LOGPROB_CANDIDATE_KEYS: &[&str] = &[
    "logprobs",
    "entries",
    "tokens",
    "candidates",
    "top_logprobs",
    "content",
];

fn has_logprob_candidates(value: &serde_json::Value) -> bool {
    LOGPROB_CANDIDATE_KEYS.iter().any(|key| {
        value
            .get(*key)
            .is_some_and(|nested| *key != "content" || nested.is_array() || nested.is_object())
    })
}

fn parse_candidate_array(
    candidates: &[serde_json::Value],
    position: usize,
    output: &mut KldLogprobSequence,
) {
    for candidate in candidates {
        // A raw content object can contain both its selected token and a
        // top_logprobs array.  Prefer the candidates in that case; the selected
        // token is not an additional candidate at the same position.
        if candidate
            .get("top_logprobs")
            .and_then(|v| v.as_array())
            .is_some()
        {
            let candidate_position = position_from_value(candidate).unwrap_or(position);
            parse_candidate_array(
                candidate
                    .get("top_logprobs")
                    .and_then(|v| v.as_array())
                    .expect("checked above"),
                candidate_position,
                output,
            );
        } else if let Some(nested) = candidate.as_array() {
            parse_candidate_array(nested, position, output);
        } else if has_logprob_candidates(candidate) {
            let candidate_position = position_from_value(candidate).unwrap_or(position);
            let mut found = false;
            for key in LOGPROB_CANDIDATE_KEYS {
                if let Some(nested) = candidate.get(*key).and_then(|v| v.as_array()) {
                    parse_candidate_array(nested, candidate_position, output);
                    found = true;
                }
            }
            if !found {
                for key in LOGPROB_CANDIDATE_KEYS {
                    if let Some(nested) = candidate.get(*key) {
                        output.extend(parse_logprob_sequence_with_position(
                            nested,
                            Some(candidate_position),
                        ));
                    }
                }
            }
        } else if let Some(entry) = parse_logprob_entry(candidate, position) {
            output.push(entry);
        }
    }
}

/// Normalize the old flat representation and the position-object
/// representation into one typed sequence.  `inherited_position` is set when
/// a positioned wrapper contains another wrapper or content array.
fn parse_logprob_sequence_with_position(
    value: &serde_json::Value,
    inherited_position: Option<usize>,
) -> KldLogprobSequence {
    let mut output = Vec::new();
    match value {
        serde_json::Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                if let Some(candidates) = item.as_array() {
                    // Nested arrays from the old flat representation have no
                    // content-position metadata.  Explicit positions on their
                    // entries still override this legacy fallback.
                    parse_candidate_array(
                        candidates,
                        inherited_position.unwrap_or(LEGACY_LOGPROB_POSITION),
                        &mut output,
                    );
                } else if has_logprob_candidates(item) {
                    let position = position_from_value(item)
                        .or(inherited_position)
                        .unwrap_or(index);
                    let mut found = false;
                    for key in LOGPROB_CANDIDATE_KEYS {
                        if let Some(candidates) = item.get(*key).and_then(|v| v.as_array()) {
                            parse_candidate_array(candidates, position, &mut output);
                            found = true;
                        }
                    }
                    if !found {
                        let nested_position = position_from_value(item).or(inherited_position);
                        for key in LOGPROB_CANDIDATE_KEYS {
                            if let Some(nested) = item.get(*key) {
                                output.extend(parse_logprob_sequence_with_position(
                                    nested,
                                    nested_position,
                                ));
                            }
                        }
                    }
                } else if item.get("token").is_some() && item.get("logprob").is_some() {
                    let fallback = position_from_value(item)
                        .or(inherited_position)
                        .unwrap_or(LEGACY_LOGPROB_POSITION);
                    if let Some(entry) = parse_logprob_entry(item, fallback) {
                        output.push(entry);
                    }
                }
            }
        }
        serde_json::Value::Object(object) => {
            let explicit_position = position_from_value(value);
            let positioned_candidates = explicit_position.is_some()
                || object.contains_key("top_logprobs")
                || object.contains_key("entries")
                || object.contains_key("candidates")
                || object.contains_key("tokens");
            if has_logprob_candidates(value) && positioned_candidates {
                let position = explicit_position
                    .or(inherited_position)
                    .unwrap_or(LEGACY_LOGPROB_POSITION);
                let mut found = false;
                for key in LOGPROB_CANDIDATE_KEYS {
                    if let Some(candidates) = value.get(*key).and_then(|v| v.as_array()) {
                        parse_candidate_array(candidates, position, &mut output);
                        found = true;
                    }
                }
                if !found {
                    let nested_position = explicit_position.or(inherited_position);
                    for key in LOGPROB_CANDIDATE_KEYS {
                        if let Some(nested) = object.get(*key) {
                            output.extend(parse_logprob_sequence_with_position(
                                nested,
                                nested_position,
                            ));
                        }
                    }
                }
            } else if object.contains_key("token") && object.contains_key("logprob") {
                let fallback = explicit_position
                    .or(inherited_position)
                    .unwrap_or(LEGACY_LOGPROB_POSITION);
                if let Some(entry) = parse_logprob_entry(value, fallback) {
                    output.push(entry);
                }
            } else {
                let nested_position = explicit_position.or(inherited_position);
                for key in [
                    "positions",
                    "sequence",
                    "logprobs",
                    "entries",
                    "tokens",
                    "candidates",
                    "top_logprobs",
                    "content",
                ] {
                    if let Some(nested) = object.get(key) {
                        output.extend(parse_logprob_sequence_with_position(
                            nested,
                            nested_position,
                        ));
                    }
                }
            }
        }
        _ => {}
    }
    output
}

fn parse_logprob_sequence(value: &serde_json::Value) -> KldLogprobSequence {
    parse_logprob_sequence_with_position(value, None)
}

fn task_logprobs(task: &serde_json::Value) -> Option<&serde_json::Value> {
    task.get("metadata")
        .and_then(|metadata| metadata.get("logprobs"))
        .or_else(|| task.get("logprobs"))
}

fn raw_num_prompts(raw: &serde_json::Value) -> Option<usize> {
    ["num_prompts", "total_tasks"]
        .iter()
        .find_map(|key| raw.get(*key).and_then(json_usize))
        .or_else(|| {
            raw.get("per_task")
                .and_then(|value| value.as_array())
                .map(std::vec::Vec::len)
        })
}

type ModelSequences = BTreeMap<String, KldLogprobSequence>;

/// Extract sequences from the actual `BenchmarkResult::from_task_results`
/// shape.  A present `per_task` array is retained even when an individual task
/// has no logprobs: an empty sequence produces an explicit infinite KL rather
/// than silently removing that prompt from the comparison.
fn extract_model_sequences(result: &BenchmarkResult) -> Option<(ModelSequences, usize)> {
    if let Some(per_task) = result.raw.get("per_task").and_then(|v| v.as_array()) {
        let mut sequences = BTreeMap::new();
        for (index, task) in per_task.iter().enumerate() {
            let mut task_id = task
                .get("task_id")
                .and_then(|value| value.as_str())
                .map_or_else(|| format!("task-{index}"), str::to_string);
            if sequences.contains_key(&task_id) {
                task_id = format!("{task_id}#{index}");
            }
            let sequence = task_logprobs(task)
                .map(parse_logprob_sequence)
                .unwrap_or_default();
            sequences.insert(task_id, sequence);
        }
        let num_prompts = raw_num_prompts(&result.raw).unwrap_or(per_task.len());
        return Some((sequences, num_prompts));
    }

    // Legacy KLD payloads stored the sequences directly under raw.kld.
    let legacy = result.raw.get("kld")?.as_array()?;
    let mut sequences = BTreeMap::new();
    if legacy
        .first()
        .is_some_and(|value| value.get("token").is_some())
    {
        sequences.insert(
            "task-0".to_string(),
            parse_logprob_sequence(&serde_json::Value::Array(legacy.clone())),
        );
    } else {
        for (index, sequence) in legacy.iter().enumerate() {
            sequences.insert(format!("task-{index}"), parse_logprob_sequence(sequence));
        }
    }
    let num_prompts = raw_num_prompts(&result.raw).unwrap_or(legacy.len());
    Some((sequences, num_prompts))
}

fn report_num_prompts(raw: &serde_json::Value) -> Option<usize> {
    raw_num_prompts(raw)
        .or_else(|| normalize_kld_raw(raw).and_then(|normalized| raw_num_prompts(&normalized)))
}

fn pair_num_prompts(pair: &serde_json::Value) -> Option<usize> {
    ["num_prompts_evaluated", "num_prompts"]
        .iter()
        .find_map(|key| pair.get(*key).and_then(json_usize))
        .or_else(|| {
            pair.get("kld_values")
                .and_then(|value| value.as_array())
                .map(std::vec::Vec::len)
        })
}

fn pair_avg_kld(pair: &serde_json::Value) -> Option<f64> {
    if pair.get("avg_kld").is_some_and(serde_json::Value::is_null)
        && pair
            .get("avg_kld_is_infinite")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
    {
        return Some(f64::INFINITY);
    }
    if let Some(value) = pair.get("avg_kld").and_then(json_f64) {
        return Some(value);
    }
    // Some older files contain null for a non-finite average but still have
    // the individual values.  Recover the average instead of dropping the row.
    let values = pair
        .get("kld_values")
        .and_then(|value| value.as_array())
        .map(|values| values.iter().filter_map(json_f64).collect::<Vec<_>>())
        .unwrap_or_default();
    (!values.is_empty()).then(|| average_kld(&values))
}

fn pairwise_rows(
    pairwise: &serde_json::Map<String, serde_json::Value>,
) -> BTreeMap<String, BTreeMap<String, Score>> {
    let mut rows = BTreeMap::new();
    for (pair_key, pair_data) in pairwise {
        if pair_key == "avg_kld_to_others" || pair_key == "num_prompts" {
            continue;
        }
        let Some(avg_kld) = pair_avg_kld(pair_data) else {
            continue;
        };
        let num_prompts = pair_num_prompts(pair_data).unwrap_or(0) as i64;
        rows.insert(
            pair_key.clone(),
            BTreeMap::from([
                ("avg_kld".to_string(), kld_score(avg_kld)),
                (
                    "num_prompts_evaluated".to_string(),
                    Score::integer(num_prompts, ScoreUnit::Count),
                ),
            ]),
        );
    }
    rows
}

fn is_pairwise_data(value: &serde_json::Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    object.contains_key("avg_kld")
        || object.contains_key("kld_values")
        || (object.contains_key("models")
            && (object.contains_key("num_prompts") || object.contains_key("num_prompts_evaluated")))
}

fn legacy_pairwise(
    object: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Map<String, serde_json::Value> {
    object
        .iter()
        .filter(|(key, value)| {
            key.as_str() != "avg_kld_to_others"
                && key.as_str() != "num_prompts"
                && key.as_str() != "total_tasks"
                && is_pairwise_data(value)
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// Normalize all aggregate shapes written by old and new runner versions:
/// canonical `{pairwise, avg_kld_to_others, num_prompts}`, the old flat pair
/// map, and a serialized `BenchmarkResult` containing one of those in `raw`.
fn normalize_kld_raw(value: &serde_json::Value) -> Option<serde_json::Value> {
    let object = value.as_object()?;

    for wrapper in ["kld_pairwise", "aggregate"] {
        if let Some(inner) = object.get(wrapper)
            && let Some(normalized) = normalize_kld_raw(inner)
        {
            return Some(normalized);
        }
    }

    if let Some(inner) = object.get("raw")
        && inner.is_object()
        && let Some(mut normalized) = normalize_kld_raw(inner)
    {
        if let Some(number) = object
            .get("num_prompts")
            .or_else(|| object.get("total_tasks"))
        {
            normalized["num_prompts"] = number.clone();
        }
        return Some(normalized);
    }

    if object.contains_key("pairwise") {
        let mut normalized = object.clone();
        let pairwise = normalized
            .get("pairwise")
            .and_then(|v| v.as_object())
            .cloned();
        if let Some(pairwise) = pairwise {
            let average = pairwise.get("avg_kld_to_others").cloned();
            let pairs: serde_json::Map<String, serde_json::Value> = pairwise
                .into_iter()
                .filter(|(key, _)| key != "avg_kld_to_others" && key != "num_prompts")
                .collect();
            if let Some(average) = average {
                normalized.insert("avg_kld_to_others".to_string(), average);
            }
            normalized.insert("pairwise".to_string(), serde_json::Value::Object(pairs));
        }
        return Some(serde_json::Value::Object(normalized));
    }

    let pairwise = legacy_pairwise(object);
    if !pairwise.is_empty() || object.contains_key("avg_kld_to_others") {
        let mut normalized = serde_json::Map::new();
        normalized.insert("pairwise".to_string(), serde_json::Value::Object(pairwise));
        if let Some(average) = object.get("avg_kld_to_others") {
            normalized.insert("avg_kld_to_others".to_string(), average.clone());
        }
        if let Some(number) = object
            .get("num_prompts")
            .or_else(|| object.get("total_tasks"))
        {
            normalized.insert("num_prompts".to_string(), number.clone());
        }
        return Some(serde_json::Value::Object(normalized));
    }

    None
}

fn aggregate_from_raw(raw: &serde_json::Value) -> Option<TestAggregate> {
    let normalized = normalize_kld_raw(raw)?;
    let pairwise = normalized.get("pairwise")?.as_object()?;
    let rows = pairwise_rows(pairwise);
    if rows.is_empty() {
        return None;
    }
    Some(TestAggregate {
        scores: BTreeMap::new(),
        breakdowns: BTreeMap::from([(
            "pairwise_kld".to_string(),
            BreakdownTable {
                title: "Pairwise KLD".to_string(),
                rows,
            },
        )]),
        raw: normalized,
    })
}

impl Benchmark for KldBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, prompts, limit)
    }

    fn name(&self) -> &str {
        super::BENCHMARK_KLD
    }

    fn display_name(&self) -> &'static str {
        "KLD"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Similarity
    }

    fn supports_task_resume(&self) -> bool {
        true
    }

    fn load_completed_ids(&self, ids: &std::collections::HashSet<String>) -> usize {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let matched = ids
            .iter()
            .filter(|id| {
                id.strip_prefix("task-")
                    .and_then(|n| n.parse::<usize>().ok())
                    .is_some_and(|n| n < state.prompts.len())
            })
            .count();
        state.completed_ids = ids.clone();
        matched
    }

    fn max_parallel(&self) -> usize {
        usize::MAX
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        // KLD per-model result: show execution statistics only.
        // The actual KLD scores are in the pairwise/aggregate table (build_kld_entries).
        let mut scores = BTreeMap::new();

        // num_prompts_evaluated as primary (matches old code)
        let num_prompts = report_num_prompts(&b.raw).unwrap_or(0) as i64;
        scores.insert(
            "num_prompts_evaluated".to_string(),
            Score::integer(num_prompts, ScoreUnit::Count).primary(true),
        );

        // Token counts from typed scores
        for key in &["output_tokens", "thinking_tokens"] {
            if let Some(s) = b.scores.get(*key) {
                scores.insert((*key).to_string(), s.clone());
            }
        }

        let diagnostics = vec![Diagnostic {
            level: "info".to_string(),
            message: "KLD score (similarity to other models) is shown in the aggregate/pairwise \
                      table. This per-model result only shows execution statistics."
                .to_string(),
        }];

        Ok(BenchmarkResult {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics,
            raw: b.raw.clone(),
        })
    }

    fn to_report_aggregate(&self, b: &BenchmarkResult) -> Result<Option<TestAggregate>> {
        Ok(aggregate_from_raw(&b.raw))
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.prompts.len())
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let num_prompts: usize = config
            .get("num_prompts")
            .and_then(yaml_serde::Value::as_i64)
            .unwrap_or(10) as usize;
        let prompt_source = config
            .get("prompt_source")
            .and_then(|v| v.as_str())
            .unwrap_or("mmlu");
        let custom_prompts_path = config.get("custom_prompts_path").and_then(|v| v.as_str());

        let prompts: Vec<String> = match custom_prompts_path {
            Some(path) => {
                println!("  Loading custom prompts from {path}");
                load_prompts_from_file(path, num_prompts)?
            }
            None if prompt_source == "mmlu" => {
                println!("  Using MMLU-Pro test prompts for KLD");
                let mmlu = MmluProBenchmark::default();
                let test_path = mmlu.download_dataset("test")?;
                // Row-capped load: only deserialize the first N items (P4.5a)
                let items = mmlu.load_dataset_capped(&test_path, num_prompts)?;
                items.into_iter().map(|i| i.question).collect()
            }
            None => {
                return Err(anyhow::anyhow!(
                    "prompt_source '{prompt_source}' not implemented; use 'mmlu' or set custom_prompts_path"
                ));
            }
        };

        if prompts.is_empty() {
            return Err(anyhow::anyhow!("No prompts loaded for KLD"));
        }

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.prompts = prompts;
        state.current_idx = 0;
        state.completed_ids.clear();
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (prompt, idx) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if state.current_idx >= state.prompts.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{idx}")) {
                    state.current_idx += 1;
                    continue;
                }
                let prompt = state.prompts[idx].clone();
                state.current_idx += 1;
                break (prompt, idx);
            }
        };

        match tracker.chat_completion_logprobs_with_usage(
            &model.model_name,
            "You are a helpful assistant.",
            &prompt,
        ) {
            Ok(logprobs) => {
                // TokenTracker's compatibility method returns the legacy flat
                // vector.  The Client retains the positioned form from that
                // same HTTP response, so KLD can use it without a second call
                // or losing token accounting.
                let positioned = tracker.inner().take_positioned_logprobs();
                let entries: Vec<KldLogprobEntry> = if let Some(positioned) = positioned {
                    positioned
                        .into_iter()
                        .map(|entry| KldLogprobEntry {
                            position: entry.position,
                            token: entry.token,
                            logprob: entry.logprob,
                        })
                        .collect()
                } else {
                    // Compatibility fallback for a Client implementation that
                    // did not provide the sidecar.  New responses always take
                    // the positioned branch above.
                    logprobs
                        .iter()
                        .map(|entry| KldLogprobEntry {
                            position: LEGACY_LOGPROB_POSITION,
                            token: entry.token.clone(),
                            logprob: entry.logprob,
                        })
                        .collect()
                };
                // Persist a typed, position-preserving sequence in the same
                // metadata object that BenchmarkResult::from_task_results
                // serializes under per_task[].metadata.
                let logprobs_json: Vec<serde_json::Value> = entries
                    .iter()
                    .map(|entry| {
                        serde_json::to_value(entry).unwrap_or_else(|_| {
                            let mut value = serde_json::json!({
                                "token": entry.token,
                                "logprob": kld_json(entry.logprob),
                            });
                            if entry.position != LEGACY_LOGPROB_POSITION {
                                value["position"] = serde_json::json!(entry.position);
                                value["token_index"] = serde_json::json!(entry.position);
                            }
                            value
                        })
                    })
                    .collect();

                Ok(Some(
                    TaskResult::new(format!("task-{idx}"), true, 1.0, vec![]).with_metadata(Some(
                        serde_json::json!({
                            "prompt": prompt,
                            "logprobs": logprobs_json,
                        }),
                    )),
                ))
            }
            Err(e) => {
                eprintln!("  Error getting logprobs for {}: {}", model.display_name, e);
                Ok(Some(
                    TaskResult::new(format!("task-{idx}"), false, 0.0, vec![]).with_metadata(Some(
                        serde_json::json!({
                            "prompt": prompt,
                            "error": e.to_string(),
                            "logprobs": [],
                        }),
                    )),
                ))
            }
        }
    }

    fn post_execute(
        &self,
        model_results: &HashMap<String, BenchmarkResult>,
    ) -> Result<BenchmarkResult> {
        let mut all_sequences: BTreeMap<String, ModelSequences> = BTreeMap::new();
        let mut missing_models = Vec::new();
        let mut num_prompts = 0usize;

        for (name, result) in model_results {
            if let Some((sequences, model_num_prompts)) = extract_model_sequences(result) {
                num_prompts = num_prompts.max(model_num_prompts);
                all_sequences.insert(name.clone(), sequences);
            } else {
                missing_models.push(name.clone());
            }
        }

        // If any model is missing KLD data, warn and continue so pairwise
        // comparisons among the available models are still computed.
        if !missing_models.is_empty() {
            missing_models.sort();
            eprintln!(
                "WARNING: KLD post-execute: missing KLD data for models: {} (these models failed to produce KLD scores, will be excluded from pairwise analysis)",
                missing_models.join(", ")
            );
        }

        let names: Vec<String> = all_sequences.keys().cloned().collect();
        let mut all_task_ids = std::collections::BTreeSet::new();
        for sequences in all_sequences.values() {
            all_task_ids.extend(sequences.keys().cloned());
        }

        let mut pairwise = serde_json::Map::new();
        let mut kld_pairs: BTreeMap<(String, String), Vec<f64>> = BTreeMap::new();

        for (i, a_name) in names.iter().enumerate() {
            for b_name in &names[i + 1..] {
                // Align by task_id, not by array position.  The union keeps a
                // prompt present when one side has no sequence for it; the
                // missing/empty side yields an explicit infinite KL.
                let mut kld_values = Vec::with_capacity(all_task_ids.len());
                for task_id in &all_task_ids {
                    let kl = match (
                        all_sequences[a_name].get(task_id),
                        all_sequences[b_name].get(task_id),
                    ) {
                        (Some(logprobs_a), Some(logprobs_b)) => {
                            compute_kl_from_logprobs(logprobs_a, logprobs_b)
                        }
                        _ => f64::INFINITY,
                    };
                    // Do not filter is_finite(): infinity is a valid KLD
                    // result and the prompt must remain in the aggregate.
                    kld_values.push(kl);
                }
                if !kld_values.is_empty() {
                    let avg_kld = average_kld(&kld_values);
                    let key = format!("{a_name}_vs_{b_name}");
                    pairwise.insert(
                        key,
                        serde_json::json!({
                            "models": [a_name, b_name],
                            "avg_kld": kld_json(avg_kld),
                            "avg_kld_is_infinite": avg_kld.is_infinite(),
                            "num_prompts_evaluated": kld_values.len(),
                            // Accept the old spelling as well; both are the
                            // number of prompts represented by kld_values.
                            "num_prompts": kld_values.len(),
                            "task_ids": all_task_ids.iter().cloned().collect::<Vec<_>>(),
                            "kld_values": kld_values.iter().map(|v| kld_json(*v)).collect::<Vec<_>>(),
                        }),
                    );
                    kld_pairs.insert((a_name.clone(), b_name.clone()), kld_values.clone());
                    kld_pairs.insert((b_name.clone(), a_name.clone()), kld_values);
                }
            }
        }

        // Compute average KLD to all other models.  Infinite pair averages are
        // retained here too, rather than disappearing from the ranking.
        let mut avg_kld_to_others = serde_json::Map::new();
        for model_name in &names {
            let mut kld_to_others = Vec::new();
            for other in &names {
                if other == model_name {
                    continue;
                }
                if let Some(values) = kld_pairs.get(&(model_name.clone(), other.clone())) {
                    kld_to_others.push(average_kld(values));
                }
            }
            if !kld_to_others.is_empty() {
                let overall_avg = average_kld(&kld_to_others);
                avg_kld_to_others.insert(
                    model_name.clone(),
                    serde_json::json!({
                        "avg_kld_to_others": kld_json(overall_avg),
                        "avg_kld_to_others_is_infinite": overall_avg.is_infinite(),
                        "klds": kld_to_others.iter().map(|v| kld_json(*v)).collect::<Vec<_>>(),
                    }),
                );
            }
        }

        let rows = pairwise_rows(&pairwise);
        let mut raw = serde_json::Map::new();
        raw.insert("pairwise".to_string(), serde_json::Value::Object(pairwise));
        raw.insert(
            "avg_kld_to_others".to_string(),
            serde_json::Value::Object(avg_kld_to_others),
        );
        raw.insert("num_prompts".to_string(), serde_json::json!(num_prompts));

        Ok(BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::from([(
                "pairwise_kld".to_string(),
                BreakdownTable {
                    title: "Pairwise KLD".to_string(),
                    rows,
                },
            )]),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::Value::Object(raw),
        })
    }
}

/// Strip per-task logprobs from the raw data to reduce persisted file size.
/// Call this after `post_execute` has computed the KLD values from the logprobs.
/// `from_task_results` nests these arrays under `metadata`, so removal must
/// recurse through task/metadata objects (and also handle legacy raw.kld data).
pub fn strip_logprobs(result: &mut BenchmarkResult) {
    strip_logprobs_value(&mut result.raw);
}

fn strip_logprobs_value(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(object) => {
            object.remove("logprobs");
            object.remove("kld");
            for value in object.values_mut() {
                strip_logprobs_value(value);
            }
        }
        serde_json::Value::Array(array) => {
            for value in array {
                strip_logprobs_value(value);
            }
        }
        _ => {}
    }
}

/// Return the persisted `kld_pairwise` map.  The on-disk representation is a
/// flat pair map with optional `avg_kld_to_others` and prompt-count metadata;
/// it is not the internal `{pairwise: …}` wrapper used by `BenchmarkResult`.
/// Accept the old flat map and an accidentally serialized whole result too.
#[must_use]
pub fn kld_pairwise_raw(
    raw: &serde_json::Value,
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let normalized = normalize_kld_raw(raw)?;
    let object = normalized.as_object()?;
    let mut persisted = serde_json::Map::new();
    if let Some(pairwise) = object.get("pairwise").and_then(|value| value.as_object()) {
        persisted.extend(pairwise.clone());
    }
    for key in ["avg_kld_to_others", "num_prompts", "total_tasks"] {
        if let Some(value) = object.get(key) {
            persisted.insert(key.to_string(), value.clone());
        }
    }
    if persisted.is_empty() {
        // Preserve compatibility with an already-flat aggregate that has no
        // pairwise rows but still carries useful aggregate metadata.
        Some(object.clone())
    } else {
        Some(persisted)
    }
}

/// Rebuild a post-execute result from the aggregate saved in results.json.
/// Standalone report and compare commands use this because they do not rerun
/// `post_execute` after deserializing the per-model results.
#[must_use]
pub fn saved_kld_result(saved: &serde_json::Value) -> Option<BenchmarkResult> {
    let raw = normalize_kld_raw(saved)?;
    let (scores, breakdowns) = match aggregate_from_raw(&raw) {
        Some(aggregate) => (aggregate.scores, aggregate.breakdowns),
        None => (BTreeMap::new(), BTreeMap::new()),
    };
    Some(BenchmarkResult {
        scores,
        breakdowns,
        error_classification: BTreeMap::new(),
        artifacts: vec![],
        diagnostics: vec![],
        raw,
    })
}

/// Whether a model has any fresh, non-empty logprob sequence.  Stripped
/// legacy results have `per_task` entries but empty sequences.  Partial fresh
/// results still provide useful pair evidence and must not be discarded just
/// because another task failed to produce logprobs.
#[must_use]
pub fn result_has_fresh_logprobs(result: &BenchmarkResult) -> bool {
    extract_model_sequences(result)
        .is_some_and(|(sequences, _)| sequences.values().any(|sequence| !sequence.is_empty()))
}

/// Whether every task represented by a result has a non-empty fresh sequence.
/// This is used to distinguish a complete fresh recomputation from a partial
/// one during mixed resume.
#[must_use]
pub fn result_has_complete_logprobs(result: &BenchmarkResult) -> bool {
    extract_model_sequences(result).is_some_and(|(sequences, _)| {
        !sequences.is_empty() && sequences.values().all(|sequence| !sequence.is_empty())
    })
}

fn pair_model_names(key: &str, pair: &serde_json::Value) -> Option<(String, String)> {
    if let Some(models) = pair.get("models").and_then(|value| value.as_array())
        && models.len() >= 2
        && let (Some(a), Some(b)) = (models[0].as_str(), models[1].as_str())
    {
        return Some((a.to_string(), b.to_string()));
    }
    let (a, b) = key.split_once("_vs_")?;
    Some((a.to_string(), b.to_string()))
}

fn pair_model_names_in_resume(
    key: &str,
    pair: &serde_json::Value,
    model_results: &HashMap<String, BenchmarkResult>,
) -> Option<(String, String)> {
    if pair.get("models").is_some() {
        return pair_model_names(key, pair);
    }
    // Older saved rows may omit `models`.  Try every delimiter so a model
    // name containing `_vs_` is not truncated at the first underscore.
    for (index, _) in key.match_indices("_vs_") {
        let a = &key[..index];
        let b = &key[index + "_vs_".len()..];
        if model_results.contains_key(a) && model_results.contains_key(b) {
            return Some((a.to_string(), b.to_string()));
        }
    }
    pair_model_names(key, pair)
}

fn pair_has_fresh_values(pair: &serde_json::Value) -> bool {
    if let Some(values) = pair.get("kld_values").and_then(|value| value.as_array()) {
        return !values.is_empty();
    }
    // Accept older recomputations which persisted only an average and count.
    pair_num_prompts(pair).unwrap_or(0) > 0 && pair.get("avg_kld").and_then(json_f64).is_some()
}

fn models_share_fresh_prompt(a: &BenchmarkResult, b: &BenchmarkResult) -> bool {
    let (Some((a_sequences, _)), Some((b_sequences, _))) =
        (extract_model_sequences(a), extract_model_sequences(b))
    else {
        return false;
    };
    a_sequences.iter().any(|(task_id, a_sequence)| {
        !a_sequence.is_empty()
            && b_sequences
                .get(task_id)
                .is_some_and(|b_sequence| !b_sequence.is_empty())
    })
}

fn raw_per_task_ids(raw: &serde_json::Value) -> HashSet<String> {
    let Some(per_task) = raw.get("per_task").and_then(|value| value.as_array()) else {
        return HashSet::new();
    };
    let mut task_ids = HashSet::new();
    for (index, task) in per_task.iter().enumerate() {
        let mut task_id = task
            .get("task_id")
            .and_then(|value| value.as_str())
            .map_or_else(|| format!("task-{index}"), str::to_string);
        if task_ids.contains(&task_id) {
            task_id = format!("{task_id}#{index}");
        }
        task_ids.insert(task_id);
    }
    task_ids
}

fn all_model_task_ids(model_results: &HashMap<String, BenchmarkResult>) -> HashSet<String> {
    let mut task_ids = HashSet::new();
    for result in model_results.values() {
        // Include raw per_task IDs as well as extracted sequence keys. Error
        // and stripped results can have entries but no usable logprobs.
        task_ids.extend(raw_per_task_ids(&result.raw));
        if let Some((sequences, _)) = extract_model_sequences(result) {
            task_ids.extend(sequences.into_keys());
        }
    }
    task_ids
}

fn models_cover_fresh_prompts(
    a: &BenchmarkResult,
    b: &BenchmarkResult,
    task_ids: &HashSet<String>,
) -> bool {
    let (Some((a_sequences, _)), Some((b_sequences, _))) =
        (extract_model_sequences(a), extract_model_sequences(b))
    else {
        return false;
    };
    !task_ids.is_empty()
        && task_ids.iter().all(|task_id| {
            a_sequences
                .get(task_id)
                .is_some_and(|sequence| !sequence.is_empty())
                && b_sequences
                    .get(task_id)
                    .is_some_and(|sequence| !sequence.is_empty())
        })
}

/// Whether every model has a non-empty sequence for every task ID in the
/// global union.  This mirrors `post_execute`'s pair prompt set and prevents a
/// partial recomputation from replacing a saved aggregate.
#[must_use]
pub fn results_have_complete_logprob_coverage(
    model_results: &HashMap<String, BenchmarkResult>,
) -> bool {
    let task_ids = all_model_task_ids(model_results);
    !task_ids.is_empty()
        && model_results.values().all(|result| {
            extract_model_sequences(result).is_some_and(|(sequences, _)| {
                task_ids.iter().all(|task_id| {
                    sequences
                        .get(task_id)
                        .is_some_and(|sequence| !sequence.is_empty())
                })
            })
        })
}

fn pair_has_fresh_evidence(
    key: &str,
    pair: &serde_json::Value,
    model_results: &HashMap<String, BenchmarkResult>,
) -> bool {
    let Some((a_name, b_name)) = pair_model_names_in_resume(key, pair, model_results) else {
        return false;
    };
    let models_have_fresh_sequences = match (model_results.get(&a_name), model_results.get(&b_name))
    {
        (Some(a), Some(b)) => result_has_fresh_logprobs(a) && result_has_fresh_logprobs(b),
        _ => false,
    };
    models_have_fresh_sequences
        && match (model_results.get(&a_name), model_results.get(&b_name)) {
            (Some(a), Some(b)) => models_share_fresh_prompt(a, b),
            _ => false,
        }
        && pair_has_fresh_values(pair)
}

fn pair_task_ids(pair: &serde_json::Value) -> Option<HashSet<String>> {
    let values = pair.get("task_ids")?.as_array()?;
    let mut task_ids = HashSet::new();
    for value in values {
        task_ids.insert(value.as_str()?.to_string());
    }
    Some(task_ids)
}

fn pair_value_count(pair: &serde_json::Value) -> usize {
    pair.get("kld_values")
        .and_then(|value| value.as_array())
        .map_or(0, std::vec::Vec::len)
}

fn pair_has_complete_fresh_evidence(
    key: &str,
    saved_pair: &serde_json::Value,
    pair: &serde_json::Value,
    model_results: &HashMap<String, BenchmarkResult>,
) -> bool {
    let Some((a_name, b_name)) = pair_model_names_in_resume(key, pair, model_results) else {
        return false;
    };

    let saved_task_ids = pair_task_ids(saved_pair);
    if saved_pair.get("task_ids").is_some() && saved_task_ids.is_none() {
        return false;
    }
    let fresh_task_ids = pair_task_ids(pair);
    if pair.get("task_ids").is_some() && fresh_task_ids.is_none() {
        return false;
    }
    if let Some(saved_ids) = &saved_task_ids
        && !saved_ids.is_empty()
        && !fresh_task_ids
            .as_ref()
            .is_some_and(|fresh_ids| saved_ids.is_subset(fresh_ids))
    {
        return false;
    }

    let mut task_ids = all_model_task_ids(model_results);
    if let Some(saved_ids) = saved_task_ids {
        task_ids.extend(saved_ids);
    }
    if let Some(fresh_ids) = &fresh_task_ids
        && !task_ids.is_subset(fresh_ids)
    {
        return false;
    }

    // A smaller fresh aggregate is not a complete replacement, even when it
    // contains at least one usable sequence.  Include saved IDs in the required
    // set so old task identities cannot be silently dropped.
    let saved_num_prompts = pair_num_prompts(saved_pair)
        .unwrap_or(0)
        .max(pair_value_count(saved_pair));
    let fresh_num_prompts = pair_num_prompts(pair)
        .unwrap_or(0)
        .max(pair_value_count(pair));
    if fresh_num_prompts < saved_num_prompts || fresh_num_prompts < task_ids.len() {
        return false;
    }
    let fresh_values = pair_value_count(pair);
    if fresh_values > 0 && (fresh_values < saved_num_prompts || fresh_values < task_ids.len()) {
        return false;
    }

    match (model_results.get(&a_name), model_results.get(&b_name)) {
        (Some(a), Some(b)) => {
            models_cover_fresh_prompts(a, b, &task_ids) && pair_has_fresh_values(pair)
        }
        _ => false,
    }
}

fn canonical_pair_key(
    key: &str,
    pair: &serde_json::Value,
    model_results: &HashMap<String, BenchmarkResult>,
) -> String {
    let Some((a_name, b_name)) = pair_model_names_in_resume(key, pair, model_results) else {
        return key.to_string();
    };
    if a_name <= b_name {
        format!("{a_name}_vs_{b_name}")
    } else {
        format!("{b_name}_vs_{a_name}")
    }
}

/// Recompute the model-to-model averages after saved and fresh pairs have
/// been merged.  A pair with only an average is sufficient: older results
/// did not always persist `kld_values`.
fn averages_to_others(
    pairwise: &serde_json::Map<String, serde_json::Value>,
    model_results: &HashMap<String, BenchmarkResult>,
) -> serde_json::Map<String, serde_json::Value> {
    let mut pair_averages: BTreeMap<(String, String), f64> = BTreeMap::new();
    for (key, pair) in pairwise {
        let Some((a_name, b_name)) = pair_model_names_in_resume(key, pair, model_results) else {
            continue;
        };
        let Some(avg) = pair_avg_kld(pair).filter(|value| !value.is_nan()) else {
            continue;
        };
        pair_averages.insert((a_name.clone(), b_name.clone()), avg);
        pair_averages.insert((b_name, a_name), avg);
    }

    let names: std::collections::BTreeSet<String> =
        pair_averages.keys().map(|(name, _)| name.clone()).collect();
    let mut averages = serde_json::Map::new();
    for name in names {
        let values: Vec<f64> = pair_averages
            .iter()
            .filter(|((model, _), _)| model == &name)
            .map(|(_, average)| *average)
            .collect();
        if values.is_empty() {
            continue;
        }
        let overall = average_kld(&values);
        averages.insert(
            name,
            serde_json::json!({
                "avg_kld_to_others": kld_json(overall),
                "avg_kld_to_others_is_infinite": overall.is_infinite(),
                "klds": values.iter().map(|value| kld_json(*value)).collect::<Vec<_>>(),
            }),
        );
    }
    averages
}

/// Merge a saved KLD aggregate with a recomputation from a mixed resume.
///
/// Old results have had their per-task logprobs stripped, while newly
/// executed results contain fresh sequences.  A pair is recomputed only when
/// both models have fresh sequences and the recomputation contains values.  For
/// every other pair, a valid saved row is retained; an incomplete newly
/// recomputed row without a saved counterpart is omitted rather than replacing
/// a good aggregate with infinity-only placeholders.
#[must_use]
pub fn merge_saved_kld_result(
    saved: &serde_json::Map<String, serde_json::Value>,
    recomputed: &BenchmarkResult,
    model_results: &HashMap<String, BenchmarkResult>,
) -> BenchmarkResult {
    let saved_result = match saved_kld_result(&serde_json::Value::Object(saved.clone())) {
        Some(result) => result,
        None => return recomputed.clone(),
    };
    let Some(saved_pairs) = saved_result
        .raw
        .get("pairwise")
        .and_then(|value| value.as_object())
    else {
        return recomputed.clone();
    };
    // Pair orientation is not semantic.  Normalize both sides before merging
    // so a legacy `B_vs_A` row cannot survive alongside a fresh `A_vs_B` row.
    let saved_pairs: serde_json::Map<String, serde_json::Value> = saved_pairs
        .iter()
        .map(|(key, pair)| (canonical_pair_key(key, pair, model_results), pair.clone()))
        .collect();
    // An empty recomputation (for example, only error results) must not erase
    // a valid saved aggregate.  Start with no fresh rows and let the saved
    // rows below supply the complete old-model portion.
    let recomputed_pairs: serde_json::Map<String, serde_json::Value> = recomputed
        .raw
        .get("pairwise")
        .and_then(|value| value.as_object())
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|(key, pair)| (canonical_pair_key(&key, &pair, model_results), pair))
        .collect();
    let mut merged = recomputed_pairs.clone();
    let mut valid_saved_keys = HashSet::new();

    for (key, saved_pair) in &saved_pairs {
        if pair_avg_kld(saved_pair).is_none_or(f64::is_nan) {
            continue;
        }
        valid_saved_keys.insert(key.clone());
        let fresh_pair = recomputed_pairs
            .get(key)
            .filter(|pair| pair_has_complete_fresh_evidence(key, saved_pair, pair, model_results));
        if let Some(fresh_pair) = fresh_pair {
            // A fresh pair with actual values wins over the saved row.
            merged.insert(key.clone(), fresh_pair.clone());
        } else {
            // Neither side can supply fresh pair values.  The saved row is the
            // only valid aggregate information available.
            merged.insert(key.clone(), saved_pair.clone());
        }
    }

    for (key, pair) in &recomputed_pairs {
        if !valid_saved_keys.contains(key) && !pair_has_fresh_evidence(key, pair, model_results) {
            merged.remove(key);
        }
    }

    let averages = averages_to_others(&merged, model_results);
    // Prompt counts describe the retained aggregate, not an incomplete
    // recomputation that was discarded in favor of saved rows.
    let mut num_prompts = merged
        .values()
        .filter_map(pair_num_prompts)
        .max()
        .unwrap_or(0);
    if num_prompts == 0 {
        num_prompts = raw_num_prompts(&saved_result.raw)
            .or_else(|| raw_num_prompts(&recomputed.raw))
            .unwrap_or(0);
    }

    let mut raw = serde_json::Map::new();
    raw.insert("pairwise".to_string(), serde_json::Value::Object(merged));
    raw.insert(
        "avg_kld_to_others".to_string(),
        serde_json::Value::Object(averages),
    );
    raw.insert("num_prompts".to_string(), serde_json::json!(num_prompts));
    let raw = serde_json::Value::Object(raw);
    let (scores, breakdowns) = match aggregate_from_raw(&raw) {
        Some(aggregate) => (aggregate.scores, aggregate.breakdowns),
        None => (BTreeMap::new(), BTreeMap::new()),
    };
    BenchmarkResult {
        scores,
        breakdowns,
        error_classification: recomputed.error_classification.clone(),
        artifacts: recomputed.artifacts.clone(),
        diagnostics: recomputed.diagnostics.clone(),
        raw,
    }
}

/// Remove saved pairs whose models no longer have a resumable KLD result.
/// The aggregate averages are rebuilt as well, so an invalidated model cannot
/// leave stale cross-model values behind.  The input and output use the
/// persisted flat `kld_pairwise` representation.
pub fn retain_saved_pairs_for_models(
    saved: &mut serde_json::Map<String, serde_json::Value>,
    valid_models: &HashSet<String>,
) {
    if saved.is_empty() {
        return;
    }
    let known_results: HashMap<String, BenchmarkResult> = valid_models
        .iter()
        .map(|name| (name.clone(), BenchmarkResult::empty()))
        .collect();
    let Some(normalized) = normalize_kld_raw(&serde_json::Value::Object(saved.clone())) else {
        saved.clear();
        return;
    };
    let Some(pairwise) = normalized
        .get("pairwise")
        .and_then(|value| value.as_object())
        .cloned()
    else {
        saved.clear();
        return;
    };
    let filtered: serde_json::Map<String, serde_json::Value> = pairwise
        .into_iter()
        .filter(|(key, pair)| {
            pair_avg_kld(pair).is_some_and(|value| !value.is_nan())
                && pair_model_names_in_resume(key, pair, &known_results)
                    .is_some_and(|(a, b)| valid_models.contains(&a) && valid_models.contains(&b))
        })
        .collect();
    if filtered.is_empty() {
        saved.clear();
        return;
    }
    let averages = averages_to_others(&filtered, &known_results);
    let num_prompts = filtered
        .values()
        .filter_map(pair_num_prompts)
        .max()
        .or_else(|| raw_num_prompts(&normalized))
        .unwrap_or(0);
    let mut raw = normalized;
    if let Some(object) = raw.as_object_mut() {
        object.insert("pairwise".to_string(), serde_json::Value::Object(filtered));
        object.insert(
            "avg_kld_to_others".to_string(),
            serde_json::Value::Object(averages),
        );
        object.insert("num_prompts".to_string(), serde_json::json!(num_prompts));
        object.remove("total_tasks");
    }
    if let Some(persisted) = kld_pairwise_raw(&raw) {
        *saved = persisted;
    } else {
        saved.clear();
    }
}

/// Extract KLD post-execute results from a complete results.json document.
#[must_use]
pub fn saved_post_execute_results(
    results_json: &serde_json::Value,
) -> HashMap<String, BenchmarkResult> {
    let mut results = HashMap::new();
    let Some(saved_value) = results_json.get("kld_pairwise") else {
        return results;
    };
    let Some(saved_object) = saved_value.as_object() else {
        return results;
    };
    let mut saved = saved_object.clone();
    if let Some(models) = results_json
        .get("models")
        .and_then(|value| value.as_object())
    {
        let valid_models: HashSet<String> = models
            .iter()
            .filter(|(_, model)| {
                model
                    .get("benchmarks")
                    .and_then(|value| value.as_object())
                    .is_some_and(|benchmarks| benchmarks.contains_key(super::BENCHMARK_KLD))
            })
            .map(|(name, _)| name.clone())
            .collect();
        retain_saved_pairs_for_models(&mut saved, &valid_models);
    }
    if !saved.is_empty()
        && let Some(result) = saved_kld_result(&serde_json::Value::Object(saved))
    {
        results.insert(super::BENCHMARK_KLD.to_string(), result);
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::BreakdownTable;

    fn sample_result() -> BenchmarkResult {
        let mut rows = BTreeMap::new();
        let mut row = BTreeMap::new();
        row.insert("avg_kld".to_string(), Score::float(0.5, ScoreUnit::Kld));
        rows.insert("ModelA_vs_ModelB".to_string(), row);
        let mut row2 = BTreeMap::new();
        row2.insert("avg_kld".to_string(), Score::float(0.7, ScoreUnit::Kld));
        rows.insert("ModelA_vs_ModelC".to_string(), row2);
        BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::from([(
                "pairwise_kld".to_string(),
                BreakdownTable {
                    title: "Pairwise KLD".to_string(),
                    rows,
                },
            )]),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "avg_kld_to_others": {
                    "ModelA": 0.5,
                    "ModelB": 0.6,
                    "ModelC": 0.7
                }
            }),
        }
    }

    #[test]
    fn filter_keeps_only_relevant_pairs() {
        let names: HashSet<&str> = ["ModelA", "ModelB"].into_iter().collect();
        let out = filter_kld_by_models(&sample_result(), &names);
        let bd = out.breakdowns.get("pairwise_kld").unwrap();
        // Only the ModelA_vs_ModelB pair survives (both in comparison).
        assert!(bd.rows.contains_key("ModelA_vs_ModelB"));
        assert!(!bd.rows.contains_key("ModelA_vs_ModelC"));
        // raw avg_kld_to_others filtered to the comparison models.
        let raw = out.raw.get("avg_kld_to_others").unwrap();
        assert_eq!(raw.get("ModelA").unwrap(), &serde_json::json!(0.5));
        assert!(raw.get("ModelC").is_none());
    }

    #[test]
    fn filter_handles_underscores_in_model_names() {
        // A model whose display name contains an underscore must still be
        // parsed correctly from the "{a}_vs_{b}" pair key (regression test for
        // splitting on the first underscore).
        let mut rows = BTreeMap::new();
        let mut row = BTreeMap::new();
        row.insert("avg_kld".to_string(), Score::float(0.3, ScoreUnit::Kld));
        rows.insert("My_Model_vs_Other".to_string(), row);
        let result = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::from([(
                "pairwise_kld".to_string(),
                BreakdownTable {
                    title: "Pairwise KLD".to_string(),
                    rows,
                },
            )]),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({}),
        };
        let names: HashSet<&str> = ["My_Model", "Other"].into_iter().collect();
        let out = filter_kld_by_models(&result, &names);
        let bd = out.breakdowns.get("pairwise_kld").unwrap();
        assert!(bd.rows.contains_key("My_Model_vs_Other"));
    }

    fn lp(token: &str, logprob: f64) -> LogprobEntry {
        LogprobEntry {
            token: token.to_string(),
            logprob,
        }
    }

    fn positioned_lp(position: usize, token: &str, logprob: f64) -> KldLogprobEntry {
        KldLogprobEntry {
            position,
            token: token.to_string(),
            logprob,
        }
    }

    #[test]
    fn mixed_legacy_and_positioned_sequences_use_token_based_compatibility() {
        let legacy = vec![lp("x", 0.0), lp("y", 0.0)];
        let positioned = vec![positioned_lp(0, "x", 0.0), positioned_lp(1, "y", 0.0)];
        assert_eq!(
            compute_kl_from_logprobs(&legacy, &positioned),
            0.0,
            "legacy and fresh representations of the same distribution must compare equal"
        );
    }

    #[test]
    fn positioned_logprobs_roundtrip_without_collapsing_repeated_tokens() {
        let sequence = vec![
            positioned_lp(0, "repeat", -0.1),
            positioned_lp(0, "first", -2.0),
            positioned_lp(1, "repeat", -0.2),
            positioned_lp(1, "second", -3.0),
        ];
        let serialized = serde_json::to_value(&sequence).unwrap();
        assert_eq!(serialized[0]["position"], 0);
        assert_eq!(serialized[0]["token_index"], 0);
        assert_eq!(serialized[2]["position"], 1);
        assert_eq!(parse_logprob_sequence(&serialized), sequence);

        // The same token at positions 0 and 1 is two different mass entries.
        // If positions were flattened away, this would incorrectly collapse
        // the two `repeat` candidates into one token key.
        let a = vec![positioned_lp(0, "x", 0.0), positioned_lp(1, "x", 0.0)];
        let b = vec![positioned_lp(0, "x", 0.0), positioned_lp(1, "y", 0.0)];
        assert!(compute_kl_from_logprobs(&a, &b).is_infinite());
    }

    #[test]
    fn parser_accepts_raw_positioned_content_arrays() {
        let raw = serde_json::json!({
            "content": [
                {"token": "repeat", "logprob": -0.1, "top_logprobs": [
                    {"token": "repeat", "logprob": -0.1},
                    {"token": "first", "logprob": -2.0}
                ]},
                {"token": "repeat", "logprob": -0.2, "top_logprobs": [
                    {"token": "repeat", "logprob": -0.2},
                    {"token": "second", "logprob": -3.0}
                ]}
            ]
        });
        let parsed = parse_logprob_sequence(&raw);
        assert_eq!(parsed.len(), 4);
        assert_eq!(
            parsed
                .iter()
                .map(|entry| entry.position)
                .collect::<Vec<_>>(),
            vec![0, 0, 1, 1]
        );
        assert_eq!(parsed[0].token, "repeat");
        assert_eq!(parsed[2].token, "repeat");
    }

    #[test]
    fn legacy_flat_logprobs_retain_token_based_kl_semantics() {
        let a = vec![lp("x", 0.0), lp("y", 0.0)];
        let b = vec![lp("y", 0.0), lp("x", 0.0)];
        assert!(compute_kl_from_logprobs(&a, &b).abs() < 1e-12);

        let parsed = parse_logprob_sequence(&serde_json::to_value(&a).unwrap());
        assert!(
            parsed
                .iter()
                .all(|entry| { entry.position == LEGACY_LOGPROB_POSITION })
        );
        assert!(compute_kl_from_logprobs(&parsed, &b).abs() < 1e-12);
    }

    #[test]
    fn nested_content_objects_retain_explicit_positions() {
        let raw = serde_json::json!([
            {"position": 4, "logprobs": [[{"token": "x", "logprob": 0.0}]]},
            {"position": 0, "logprobs": [[{"token": "y", "logprob": 0.0}]]}
        ]);
        let parsed = parse_logprob_sequence(&raw);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].position, 4);
        assert_eq!(parsed[1].position, 0);

        let wrapped = serde_json::json!({
            "position": 4,
            "logprobs": {"content": [
                {"top_logprobs": [{"token": "x", "logprob": 0.0}]},
                {"top_logprobs": [{"token": "y", "logprob": 0.0}]}
            ]}
        });
        let wrapped = parse_logprob_sequence(&wrapped);
        assert_eq!(wrapped.len(), 2);
        assert!(wrapped.iter().all(|entry| entry.position == 4));
    }

    fn fresh_result_for_tasks(task_ids: &[&str]) -> BenchmarkResult {
        BenchmarkResult::from_task_results(
            task_ids
                .iter()
                .map(|task_id| {
                    crate::shared::TaskResult::new(*task_id, true, 1.0, vec![]).with_metadata(Some(
                        serde_json::json!({"logprobs": [
                            {"position": 0, "token": "x", "logprob": -0.1}
                        ]}),
                    ))
                })
                .collect(),
        )
    }

    fn fresh_single_task_result(task_id: &str) -> BenchmarkResult {
        fresh_result_for_tasks(&[task_id])
    }

    fn fresh_partial_result() -> BenchmarkResult {
        let good = crate::shared::TaskResult::new("task-0", true, 1.0, vec![]).with_metadata(Some(
            serde_json::json!({"logprobs": [
                {"position": 0, "token": "x", "logprob": -0.1}
            ]}),
        ));
        let empty = crate::shared::TaskResult::new("task-1", false, 0.0, vec![])
            .with_metadata(Some(serde_json::json!({"logprobs": []})));
        BenchmarkResult::from_task_results(vec![good, empty])
    }

    #[test]
    fn raw_per_task_ids_survive_missing_logprobs() {
        let result = BenchmarkResult {
            raw: serde_json::json!({
                "per_task": [
                    {"task_id": "task-0", "metadata": {"error": "failed"}},
                    {"task_id": "task-1"}
                ]
            }),
            ..BenchmarkResult::empty()
        };
        let models = HashMap::from([("A".to_string(), result.clone()), ("B".to_string(), result)]);

        assert_eq!(
            all_model_task_ids(&models),
            HashSet::from(["task-0".to_string(), "task-1".to_string()])
        );
    }

    #[test]
    fn mixed_resume_preserves_larger_saved_pair_when_fresh_pair_is_smaller() {
        let error = || BenchmarkResult {
            raw: serde_json::json!({"error": "request failed"}),
            ..BenchmarkResult::empty()
        };
        let models = HashMap::from([
            ("A".to_string(), error()),
            ("B".to_string(), error()),
            ("C".to_string(), fresh_single_task_result("task-0")),
            ("D".to_string(), fresh_single_task_result("task-0")),
        ]);
        let saved = serde_json::json!({
            "C_vs_D": {
                "models": ["C", "D"],
                "avg_kld": 0.125,
                "num_prompts": 2,
                "kld_values": [0.125, 0.25]
            }
        });
        let recomputed = KldBenchmark::default().post_execute(&models).unwrap();
        assert_eq!(
            recomputed.raw["pairwise"]["C_vs_D"]["task_ids"],
            serde_json::json!(["task-0"])
        );
        let merged = merge_saved_kld_result(saved.as_object().unwrap(), &recomputed, &models);

        let pair = &merged.raw["pairwise"]["C_vs_D"];
        assert_eq!(pair["avg_kld"], 0.125);
        assert_eq!(pair["num_prompts"], 2);
        assert_eq!(pair["kld_values"], serde_json::json!([0.125, 0.25]));
        assert_eq!(merged.raw["num_prompts"], 2);
    }

    #[test]
    fn saved_task_ids_must_be_covered_by_fresh_pair() {
        let models = HashMap::from([
            (
                "C".to_string(),
                fresh_result_for_tasks(&["task-0", "task-1"]),
            ),
            (
                "D".to_string(),
                fresh_result_for_tasks(&["task-0", "task-1"]),
            ),
        ]);
        let saved = serde_json::json!({
            "C_vs_D": {
                "models": ["C", "D"],
                "avg_kld": 0.125,
                "num_prompts": 2,
                "kld_values": [0.125, 0.25],
                "task_ids": ["task-0", "task-1"]
            }
        });
        let mut recomputed = BenchmarkResult {
            raw: serde_json::json!({
                "pairwise": {
                    "C_vs_D": {
                        "models": ["C", "D"],
                        "avg_kld": 0.0,
                        "num_prompts": 2,
                        "kld_values": [0.0, 0.0],
                        "task_ids": ["task-0", "task-2"]
                    }
                },
                "num_prompts": 2
            }),
            ..BenchmarkResult::empty()
        };

        let merged = merge_saved_kld_result(saved.as_object().unwrap(), &recomputed, &models);
        assert_eq!(merged.raw["pairwise"]["C_vs_D"]["avg_kld"], 0.125);
        assert_eq!(
            merged.raw["pairwise"]["C_vs_D"]["task_ids"],
            serde_json::json!(["task-0", "task-1"])
        );

        recomputed.raw["pairwise"]["C_vs_D"]["task_ids"] = serde_json::json!(["task-0", "task-1"]);
        recomputed.raw["pairwise"]["C_vs_D"]["avg_kld"] = serde_json::json!(0.5);
        recomputed.raw["pairwise"]["C_vs_D"]["kld_values"] = serde_json::json!([0.5, 0.5]);
        let merged = merge_saved_kld_result(saved.as_object().unwrap(), &recomputed, &models);
        assert_eq!(merged.raw["pairwise"]["C_vs_D"]["avg_kld"], 0.5);
        assert_eq!(
            merged.raw["pairwise"]["C_vs_D"]["task_ids"],
            serde_json::json!(["task-0", "task-1"])
        );
    }

    #[test]
    fn merge_canonicalizes_pairs_and_uses_complete_fresh_evidence() {
        let models = HashMap::from([
            ("A".to_string(), fresh_single_task_result("task-0")),
            ("B".to_string(), fresh_single_task_result("task-0")),
        ]);
        let saved = serde_json::json!({
            "B_vs_A": {
                "models": ["B", "A"],
                "avg_kld": 0.125,
                "num_prompts": 1,
                "kld_values": [0.125]
            }
        });
        let recomputed = BenchmarkResult {
            raw: serde_json::json!({
                "pairwise": {
                    "A_vs_B": {
                        "models": ["A", "B"],
                        "avg_kld": 0.25,
                        "num_prompts": 1,
                        "kld_values": [0.25]
                    }
                },
                "num_prompts": 1
            }),
            ..BenchmarkResult::empty()
        };
        let merged = merge_saved_kld_result(saved.as_object().unwrap(), &recomputed, &models);
        let pairs = merged.raw["pairwise"].as_object().unwrap();
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs["A_vs_B"]["avg_kld"], 0.25);
    }

    #[test]
    fn partial_fresh_pair_does_not_replace_saved_finite_aggregate() {
        let models = HashMap::from([
            ("A".to_string(), fresh_partial_result()),
            ("B".to_string(), fresh_partial_result()),
        ]);
        let saved = serde_json::json!({
            "B_vs_A": {
                "models": ["B", "A"],
                "avg_kld": 0.125,
                "num_prompts": 1,
                "kld_values": [0.125]
            }
        });
        let recomputed = BenchmarkResult {
            raw: serde_json::json!({
                "pairwise": {
                    "A_vs_B": {
                        "models": ["A", "B"],
                        "avg_kld": "Infinity",
                        "num_prompts": 2,
                        "kld_values": [0.0, "Infinity"]
                    }
                },
                "num_prompts": 2
            }),
            ..BenchmarkResult::empty()
        };
        let merged = merge_saved_kld_result(saved.as_object().unwrap(), &recomputed, &models);
        assert_eq!(merged.raw["pairwise"]["A_vs_B"]["avg_kld"], 0.125);
    }

    #[test]
    fn global_task_union_prevents_partial_pair_replacement() {
        let empty_d = BenchmarkResult::from_task_results(vec![
            crate::shared::TaskResult::new("task-0", false, 0.0, vec![])
                .with_metadata(Some(serde_json::json!({"logprobs": []}))),
            crate::shared::TaskResult::new("task-1", false, 0.0, vec![])
                .with_metadata(Some(serde_json::json!({"logprobs": []}))),
        ]);
        let models = HashMap::from([
            ("A".to_string(), fresh_single_task_result("task-0")),
            ("B".to_string(), fresh_single_task_result("task-0")),
            ("D".to_string(), empty_d),
        ]);
        assert!(!results_have_complete_logprob_coverage(&models));
        let saved = serde_json::json!({
            "A_vs_B": {"models": ["A", "B"], "avg_kld": 0.125, "num_prompts": 1}
        });
        let recomputed = BenchmarkResult {
            raw: serde_json::json!({
                "pairwise": {
                    "A_vs_B": {
                        "models": ["A", "B"],
                        "avg_kld": "Infinity",
                        "num_prompts": 2,
                        "kld_values": [0.0, "Infinity"]
                    }
                },
                "num_prompts": 2
            }),
            ..BenchmarkResult::empty()
        };
        let merged = merge_saved_kld_result(saved.as_object().unwrap(), &recomputed, &models);
        assert_eq!(merged.raw["pairwise"]["A_vs_B"]["avg_kld"], 0.125);
        assert_eq!(merged.raw["pairwise"]["A_vs_B"]["num_prompts"], 1);
        assert_eq!(merged.raw["num_prompts"], 1);

        // Even when every individual sequence is non-empty, different task
        // sets make the global recomputation incomplete.
        let differing = HashMap::from([
            ("A".to_string(), fresh_single_task_result("task-0")),
            ("B".to_string(), fresh_single_task_result("task-0")),
            ("D".to_string(), fresh_single_task_result("task-1")),
        ]);
        assert!(!results_have_complete_logprob_coverage(&differing));
    }

    #[test]
    fn partial_fresh_pair_without_saved_row_is_retained() {
        let models = HashMap::from([
            ("A".to_string(), fresh_partial_result()),
            ("B".to_string(), fresh_partial_result()),
        ]);
        let saved = serde_json::json!({
            "C_vs_D": {"models": ["C", "D"], "avg_kld": 0.5, "num_prompts": 1}
        });
        let recomputed = BenchmarkResult {
            raw: serde_json::json!({
                "pairwise": {
                    "A_vs_B": {
                        "models": ["A", "B"],
                        "avg_kld": "Infinity",
                        "num_prompts": 2,
                        "kld_values": [0.0, "Infinity"]
                    }
                },
                "num_prompts": 2
            }),
            ..BenchmarkResult::empty()
        };
        let merged = merge_saved_kld_result(saved.as_object().unwrap(), &recomputed, &models);
        assert!(merged.raw["pairwise"].get("A_vs_B").is_some());
    }

    #[test]
    fn disjoint_fresh_tasks_do_not_replace_saved_pair() {
        let models = HashMap::from([
            ("A".to_string(), fresh_single_task_result("task-0")),
            ("B".to_string(), fresh_single_task_result("task-1")),
        ]);
        let saved = serde_json::json!({
            "B_vs_A": {
                "models": ["B", "A"],
                "avg_kld": 0.125,
                "num_prompts": 1,
                "kld_values": [0.125]
            }
        });
        let recomputed = BenchmarkResult {
            raw: serde_json::json!({
                "pairwise": {
                    "A_vs_B": {
                        "models": ["A", "B"],
                        "avg_kld": "Infinity",
                        "num_prompts": 2,
                        "kld_values": ["Infinity", "Infinity"]
                    }
                },
                "num_prompts": 2
            }),
            ..BenchmarkResult::empty()
        };
        let merged = merge_saved_kld_result(saved.as_object().unwrap(), &recomputed, &models);
        assert_eq!(merged.raw["pairwise"]["A_vs_B"]["avg_kld"], 0.125);
    }

    #[test]
    fn saved_pair_filter_drops_invalidated_models_and_averages() {
        let mut saved = serde_json::json!({
            "A_vs_B": {"models": ["A", "B"], "avg_kld": 0.125, "num_prompts": 1},
            "B_vs_C": {"models": ["B", "C"], "avg_kld": 0.75, "num_prompts": 1},
            "avg_kld_to_others": {
                "A": {"avg_kld_to_others": 0.125, "klds": [0.125, 0.75]},
                "B": {"avg_kld_to_others": 0.4375, "klds": [0.125, 0.75]},
                "C": {"avg_kld_to_others": 0.75, "klds": [0.75]}
            },
            "num_prompts": 1
        })
        .as_object()
        .unwrap()
        .clone();
        let valid = HashSet::from(["A".to_string(), "B".to_string()]);
        retain_saved_pairs_for_models(&mut saved, &valid);
        assert!(saved.contains_key("A_vs_B"));
        assert!(!saved.contains_key("B_vs_C"));
        let averages = saved["avg_kld_to_others"].as_object().unwrap();
        assert!(!averages.contains_key("C"));
        assert_eq!(averages["A"]["avg_kld_to_others"], 0.125);
    }

    #[test]
    fn standalone_saved_report_filters_pairs_without_kld_results() {
        let document = serde_json::json!({
            "models": {
                "A": {"benchmarks": {"kld": {}}},
                "B": {"benchmarks": {"kld": {}}},
                "C": {"benchmarks": {}}
            },
            "kld_pairwise": {
                "A_vs_B": {"models": ["A", "B"], "avg_kld": 0.125, "num_prompts": 1},
                "B_vs_C": {"models": ["B", "C"], "avg_kld": 0.75, "num_prompts": 7}
            },
            "num_prompts": 7
        });
        let post = saved_post_execute_results(&document);
        let raw = &post[crate::benchmarks::BENCHMARK_KLD].raw;
        assert!(raw["pairwise"].get("A_vs_B").is_some());
        assert!(raw["pairwise"].get("B_vs_C").is_none());
        assert!(raw["avg_kld_to_others"].get("C").is_none());
        assert_eq!(raw["num_prompts"], 1);
    }

    #[test]
    fn kl_identical_distributions_is_zero() {
        let a = vec![lp("x", -0.1), lp("y", -0.2), lp("z", -1.5)];
        let b = a.clone();
        let kl = compute_kl_from_logprobs(&a, &b);
        assert!((kl - 0.0).abs() < 1e-6, "expected ~0, got {kl}");
    }

    #[test]
    fn kl_empty_distributions_is_infinite() {
        // Empty input returns +inf (treated as "no overlap / not comparable").
        assert!(
            compute_kl_from_logprobs(&Vec::<LogprobEntry>::new(), &Vec::<LogprobEntry>::new())
                .is_infinite()
        );
    }

    #[test]
    fn kl_different_distributions_is_positive() {
        // Same tokens, very different logprobs → positive KL.
        let a = vec![lp("x", -0.05), lp("y", -0.1), lp("z", -2.0)];
        let b = vec![lp("x", -2.0), lp("y", -0.1), lp("z", -0.05)];
        let kl = compute_kl_from_logprobs(&a, &b);
        assert!(
            kl > 0.0 && !kl.is_infinite(),
            "expected finite positive, got {kl}"
        );
    }

    #[test]
    fn kl_all_negative_logprobs_no_nan() {
        // Very negative logprobs cause exp() underflow → total = 0 → NaN without guard.
        // The epsilon floor must prevent NaN.
        let a = vec![lp("x", -800.0), lp("y", -801.0), lp("z", -802.0)];
        let b = vec![lp("x", -802.0), lp("y", -801.0), lp("z", -800.0)];
        let kl = compute_kl_from_logprobs(&a, &b);
        assert!(
            !kl.is_nan(),
            "KL with very negative logprobs must not produce NaN, got {kl}"
        );
        // With identical normalized distributions (all underflow to same relative values),
        // KL should be near-zero or finite.
        assert!(
            kl.is_finite(),
            "KL with very negative logprobs must be finite, got {kl}"
        );
    }
}
