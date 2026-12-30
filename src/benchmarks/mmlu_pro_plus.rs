use crate::benchmarks::Benchmark;
use crate::token_tracker::TokenTracker;

use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use anyhow::Result;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

pub struct MmluProPlusBenchmark {
    state: Mutex<MmluProPlusState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct MmluProPlusState {
    items: Vec<MmluProPlusItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for MmluProPlusBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(MmluProPlusState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MmluProPlusItem {
    question: String,
    choices: Vec<String>,
    choices_correct_mask: Vec<bool>,
    subject: String,
}

/// Locate explicit answer phrases. The suffix is parsed separately so invalid
/// option letters and parenthesized lists do not truncate valid selections.
static RE_ANSWER_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:answers?|options?)\s*(?:is|are|:)\s*")
        .expect("valid MMLU-Pro+ answer regex")
});

fn option_letters_from_text(text: &str, valid_labels: &HashSet<char>) -> HashSet<char> {
    text.chars()
        .filter(|c| ('A'..='J').contains(c) && valid_labels.contains(c))
        .collect()
}

/// Parse a response consisting only of an option list. Compact forms such as
/// `ABD` and separated forms such as `A, B, and D` are supported. Invalid
/// single-letter options (for example K) are ignored, while ordinary prose is
/// rejected rather than mined for A-J characters.
fn parse_bare_option_list(text: &str, valid_labels: &HashSet<char>) -> HashSet<char> {
    let normalized: String = text
        .trim()
        .chars()
        .map(|c| match c {
            ',' | ';' | '/' | '&' | '(' | ')' | '[' | ']' | '.' | '!' | '?' => ' ',
            other => other,
        })
        .collect();
    let tokens: Vec<&str> = normalized.split_whitespace().collect();
    if tokens.is_empty() {
        return HashSet::new();
    }

    let mut selected = HashSet::new();
    let mut previous_was_option = false;
    for (index, token) in tokens.iter().enumerate() {
        if token.eq_ignore_ascii_case("and") || token.eq_ignore_ascii_case("or") {
            if !previous_was_option || index + 1 == tokens.len() {
                return HashSet::new();
            }
            previous_was_option = false;
            continue;
        }

        let mut chars = token.chars();
        let first = chars.next().unwrap();
        if chars.next().is_none() && first.is_ascii_uppercase() {
            // A single K (or another out-of-range letter) is simply not a
            // valid option; it does not make the other list entries prose.
            if valid_labels.contains(&first) {
                selected.insert(first);
            }
            previous_was_option = true;
            continue;
        }

        // Compact option runs may contain invalid letters (for example AK or
        // KJ); filter them to valid labels. Longer all-A-J runs are also valid,
        // while longer prose such as THINK is rejected rather than mined.
        if token.chars().all(|c| c.is_ascii_uppercase())
            && (token.len() <= 2 || token.chars().all(|c| ('A'..='J').contains(&c)))
        {
            selected.extend(option_letters_from_text(token, valid_labels));
            previous_was_option = true;
            continue;
        }
        return HashSet::new();
    }

    selected
}

fn skip_option_whitespace(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn consume_option_conjunction(input: &str, mut i: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    let start = i;
    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
        i += 1;
    }
    if start == i {
        return None;
    }
    let word = &input[start..i];
    if !word.eq_ignore_ascii_case("and") && !word.eq_ignore_ascii_case("or") {
        return None;
    }
    if i >= bytes.len() || !bytes[i].is_ascii_whitespace() {
        return None;
    }
    Some(skip_option_whitespace(bytes, i))
}

/// Parse one compact or parenthesized option token. Single out-of-range
/// letters are accepted and filtered later; multi-letter tokens must consist
/// solely of A-J so prose such as THINK is not mined for letters.
fn parse_option_token(
    input: &str,
    mut i: usize,
    valid_labels: &HashSet<char>,
    selected: &mut HashSet<char>,
) -> Option<usize> {
    let bytes = input.as_bytes();
    i = skip_option_whitespace(bytes, i);
    if i >= bytes.len() {
        return None;
    }
    if bytes[i] == b'(' || bytes[i] == b'[' {
        i = skip_option_whitespace(bytes, i + 1);
    }

    let start = i;
    while i < bytes.len() && bytes[i].is_ascii_uppercase() {
        i += 1;
    }
    if start == i {
        return None;
    }
    let token = &input[start..i];
    if token.len() > 2 && !token.bytes().all(|b| (b'A'..=b'J').contains(&b)) {
        return None;
    }
    for c in token.chars() {
        if ('A'..='J').contains(&c) && valid_labels.contains(&c) {
            selected.insert(c);
        }
    }

    let mut closing = i;
    while closing < bytes.len() && (bytes[closing] == b' ' || bytes[closing] == b'\t') {
        closing += 1;
    }
    if closing < bytes.len() && (bytes[closing] == b')' || bytes[closing] == b']') {
        i = closing + 1;
    }
    Some(i)
}

fn option_token_is_standalone(input: &str, next: usize) -> bool {
    let bytes = input.as_bytes();
    let mut i = next;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
        i += 1;
    }
    if i >= bytes.len() {
        return true;
    }
    if matches!(
        bytes[i],
        b'\n' | b'\r' | b',' | b';' | b'/' | b'&' | b'.' | b'!' | b'?' | b')' | b']' | b'(' | b'['
    ) {
        return true;
    }
    consume_option_conjunction(input, i).is_some()
}

/// Parse the option prefix of an explicit answer suffix. Commas, slashes,
/// conjunctions, newlines, and adjacent parenthesized options are separators;
/// an arbitrary same-line whitespace word is left as prose.
fn parse_option_prefix(input: &str, valid_labels: &HashSet<char>) -> HashSet<char> {
    let mut selected = HashSet::new();
    let bytes = input.as_bytes();
    let Some(mut i) = parse_option_token(input, 0, valid_labels, &mut selected) else {
        return selected;
    };

    loop {
        let mut j = i;
        let mut had_whitespace = false;
        let mut had_newline = false;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            had_whitespace = true;
            had_newline |= bytes[j] == b'\n' || bytes[j] == b'\r';
            j += 1;
        }
        if j >= bytes.len() || matches!(bytes[j], b'.' | b'!' | b'?') {
            break;
        }

        if matches!(bytes[j], b',' | b';' | b'/' | b'&') {
            j = skip_option_whitespace(bytes, j + 1);
            if let Some(after) = consume_option_conjunction(input, j) {
                j = after;
            }
            if let Some(next) = parse_option_token(input, j, valid_labels, &mut selected) {
                i = next;
                continue;
            }
            break;
        }

        if had_whitespace {
            if let Some(after) = consume_option_conjunction(input, j)
                && let Some(next) = parse_option_token(input, after, valid_labels, &mut selected)
            {
                i = next;
                continue;
            }
            if had_newline {
                let mut candidate = selected.clone();
                if let Some(next) = parse_option_token(input, j, valid_labels, &mut candidate)
                    && option_token_is_standalone(input, next)
                {
                    selected = candidate;
                    i = next;
                    continue;
                }
            }
            break;
        }

        // Also accept adjacent forms such as `(A)(B)`.
        if matches!(bytes[j], b'(' | b'[')
            && let Some(next) = parse_option_token(input, j, valid_labels, &mut selected)
        {
            i = next;
            continue;
        }
        break;
    }
    selected
}

/// Extract only the model's option selections. Explicit answer phrases take
/// precedence; otherwise a bare option list is accepted. Prose is ignored.
fn extract_option_letters(response: &str, valid_labels: &HashSet<char>) -> HashSet<char> {
    if let Some(prefix) = RE_ANSWER_PREFIX.find_iter(response).last() {
        let suffix = &response[prefix.end()..];
        let bare = parse_bare_option_list(suffix, valid_labels);
        if !bare.is_empty() {
            return bare;
        }
        return parse_option_prefix(suffix, valid_labels);
    }
    parse_bare_option_list(response, valid_labels)
}

fn load_mmlu_pro_plus() -> Result<Vec<MmluProPlusItem>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("mmlu_pro_plus");
    load_mmlu_pro_plus_data(&cache_dir, crate::datasets::MMLU_PRO_PLUS.url)
}

/// Load MMLU-Pro+ from the local cache or download it. A corrupt or truncated
/// cache entry (e.g. from an interrupted download) is replaced by a fresh
/// download instead of failing the run.
///
/// Deliberate design: the WHOLE dataset is parsed into memory as
/// `Vec<MmluProPlusItem>` — no streaming or lazy loading. For large datasets ×
/// many models this is the dominant memory cost of a run; see the README
/// "Memory usage" section and consider splitting across runs.
fn load_mmlu_pro_plus_data(cache_dir: &Path, url: &str) -> Result<Vec<MmluProPlusItem>> {
    use anyhow::Context;
    let path = cache_dir.join("test.json");

    if path.exists() {
        match fs::read_to_string(&path)
            .with_context(|| format!("read cached MMLU-Pro+ {}", path.display()))
            .and_then(|content| {
                serde_json::from_str::<Vec<MmluProPlusItem>>(&content)
                    .with_context(|| format!("parse cached MMLU-Pro+ {}", path.display()))
            }) {
            Ok(items) if validate_mmlu_pro_plus_items(&items).is_ok() => return Ok(items),
            Ok(_) => eprintln!("  Warning: MMLU-Pro+ cache is empty or invalid, redownloading"),
            Err(e) => eprintln!(
                "  Warning: MMLU-Pro+ cache corrupt, redownloading ({}: {})",
                path.display(),
                e
            ),
        }
    }

    fs::create_dir_all(cache_dir)
        .with_context(|| format!("create MMLU-Pro+ cache dir {}", cache_dir.display()))?;
    println!("  Downloading MMLU-Pro+ dataset...");
    let rows = download_parquet_records(url, 3, 60, "llm-benchmark-runner")
        .with_context(|| format!("download MMLU-Pro+ from {url}"))?;
    let items: Vec<MmluProPlusItem> = rows
        .iter()
        .map(|row| {
            let options = row
                .get("options")
                .and_then(|value| value.as_array())
                .ok_or_else(|| anyhow::anyhow!("MMLU-Pro+ row has no options array"))?;
            let choices = options
                .iter()
                .map(|value| {
                    value
                        .as_str()
                        .map(String::from)
                        .ok_or_else(|| anyhow::anyhow!("MMLU-Pro+ option is not a string"))
                })
                .collect::<Result<Vec<_>>>()?;
            let answer_index = row
                .get("answer_index")
                .and_then(serde_json::Value::as_i64)
                .ok_or_else(|| anyhow::anyhow!("MMLU-Pro+ row has no answer_index"))?;
            if answer_index < 0 || answer_index as usize >= choices.len() {
                anyhow::bail!("MMLU-Pro+ answer_index is out of range");
            }
            let answer_index = answer_index as usize;
            let mask = (0..choices.len())
                .map(|index| index == answer_index)
                .collect();
            Ok(MmluProPlusItem {
                question: row
                    .get("question")
                    .and_then(|value| value.as_str())
                    .unwrap_or("")
                    .to_string(),
                choices,
                choices_correct_mask: mask,
                subject: row
                    .get("src")
                    .and_then(|value| value.as_str())
                    .unwrap_or("")
                    .to_string(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    validate_mmlu_pro_plus_items(&items)?;
    let bytes = serde_json::to_vec(&items).context("serialize MMLU-Pro+")?;
    let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
    let write_result = (|| -> Result<()> {
        fs::write(&tmp_path, bytes)?;
        fs::rename(&tmp_path, &path)
            .with_context(|| format!("save MMLU-Pro+ cache {}", path.display()))?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result?;
    Ok(items)
}

fn validate_mmlu_pro_plus_items(items: &[MmluProPlusItem]) -> Result<()> {
    if items.is_empty() {
        anyhow::bail!("MMLU-Pro+ dataset contains no questions");
    }
    for (index, item) in items.iter().enumerate() {
        if item.question.trim().is_empty() || item.choices.is_empty() {
            anyhow::bail!("MMLU-Pro+ question {index} is incomplete");
        }
        if item.choices_correct_mask.len() != item.choices.len()
            || !item.choices_correct_mask.iter().any(|correct| *correct)
        {
            anyhow::bail!("MMLU-Pro+ question {index} has an invalid answer mask");
        }
    }
    Ok(())
}

impl Benchmark for MmluProPlusBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "mmlu_pro_plus"
    }

    fn display_name(&self) -> &'static str {
        "MMLU-Pro+"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Knowledge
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
                    .is_some_and(|n| n < state.items.len())
            })
            .count();
        state.completed_ids = ids.clone();
        matched
    }

    fn max_parallel(&self) -> usize {
        usize::MAX
    }

    fn pre_execute(&self, _config: &yaml_serde::Value) -> Result<()> {
        let items = load_mmlu_pro_plus()?;
        println!("MMLU-Pro+: {} total questions", items.len());
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.items = items;
        state.current_idx = 0;
        state.completed_ids.clear();
        Ok(())
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.items.len())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (item, idx) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if state.current_idx >= state.items.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{idx}")) {
                    state.current_idx += 1;
                    continue;
                }
                let item = state.items[idx].clone();
                state.current_idx += 1;
                break (item, idx);
            }
        };

        let system_prompt = "You are a multiple-choice question expert. For each question, select ALL correct answers from the 10 options. List the letter(s) of each correct answer (e.g., 'ABD').";

        let user_prompt = r"Question: What is 2+2?
A. 3
B. 4
C. 5
D. 6
E. 7
F. 8
G. 9
H. 10
I. 11
J. 12
Answer: B

Question: Which of these are prime numbers?
A. 2
B. 3
C. 4
D. 5
E. 6
F. 7
G. 8
H. 9
I. 10
J. 11
Answer: ABDF

Question: {question}
{choices}
Answer:";

        let mut choices_str = String::new();
        let labels: Vec<char> = ('A'..='J').take(item.choices.len()).collect();
        for (i, choice) in item.choices.iter().take(labels.len()).enumerate() {
            choices_str.push_str(&format!(
                "{}. {}
",
                labels[i], choice
            ));
        }

        let prompt = user_prompt
            .replace("{question}", &item.question)
            .replace("{choices}", &choices_str);

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let valid_labels: HashSet<char> = labels.iter().copied().collect();
        let model_selected = extract_option_letters(&response, &valid_labels);

        let expected_set: HashSet<char> = item
            .choices_correct_mask
            .iter()
            .enumerate()
            .take(labels.len())
            .filter_map(|(i, &correct)| if correct { Some(labels[i]) } else { None })
            .collect();

        let is_correct = !expected_set.is_empty() && model_selected == expected_set;

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![item.subject.clone()],
            )
            .with_metadata(Some(serde_json::json!({
                "question": item.question,
                "correct": is_correct,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "MMLU-Pro+",
            "accuracy",
            Some(("By Subject", "Accuracy by Subject")),
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;
    use std::collections::BTreeMap;
    use std::collections::HashSet;

    // --- answer extraction helpers ---

    fn test_valid_labels() -> HashSet<char> {
        ('A'..='J').collect()
    }

    #[test]
    fn answer_extraction_single_letter() {
        let selected = extract_option_letters("B", &test_valid_labels());
        assert_eq!(selected, HashSet::from(['B']));
        assert_ne!(selected, HashSet::from(['A', 'B']));
    }

    #[test]
    fn answer_extraction_multiselect_match() {
        let selected = extract_option_letters("ABD", &test_valid_labels());
        assert_eq!(selected, HashSet::from(['A', 'B', 'D']));
        assert_eq!(
            extract_option_letters("A, B, and D", &test_valid_labels()),
            selected
        );
    }

    #[test]
    fn answer_extraction_extraneous_text_ignored() {
        let selected =
            extract_option_letters("I think the answer is AB and D", &test_valid_labels());
        assert_eq!(selected, HashSet::from(['A', 'B', 'D']));
        for prose_letter in ['I', 'T', 'H', 'K', 'E', 'N'] {
            assert!(!selected.contains(&prose_letter));
        }
        assert_eq!(
            extract_option_letters("Answer: A Because D", &test_valid_labels()),
            HashSet::from(['A'])
        );
        assert_eq!(
            extract_option_letters("Answer: A I think", &test_valid_labels()),
            HashSet::from(['A'])
        );
        assert_eq!(
            extract_option_letters("Answer: A, K, B", &test_valid_labels()),
            HashSet::from(['A', 'B'])
        );
        assert_eq!(
            extract_option_letters("Answer: (A), (B)", &test_valid_labels()),
            HashSet::from(['A', 'B'])
        );
        assert_eq!(
            extract_option_letters("Answer: A\nB\nD", &test_valid_labels()),
            HashSet::from(['A', 'B', 'D'])
        );
        assert_eq!(
            extract_option_letters("Answer: A\nI think this is correct", &test_valid_labels()),
            HashSet::from(['A'])
        );
        assert_eq!(
            extract_option_letters("Answer: AK", &test_valid_labels()),
            HashSet::from(['A'])
        );
        assert_eq!(
            extract_option_letters("Answer: A, KJ, B", &HashSet::from(['A', 'B', 'D'])),
            HashSet::from(['A', 'B'])
        );
    }

    #[test]
    fn answer_extraction_rejects_prose_and_invalid_options() {
        assert!(extract_option_letters("I THINK THIS IS PROSE", &test_valid_labels()).is_empty());
        assert!(extract_option_letters("no options here", &test_valid_labels()).is_empty());
        assert_eq!(
            extract_option_letters("A, K, B", &test_valid_labels()),
            HashSet::from(['A', 'B'])
        );
        assert!(extract_option_letters("K", &test_valid_labels()).is_empty());
    }

    #[test]
    fn answer_extraction_respects_available_choices() {
        let valid = HashSet::from(['A', 'B']);
        assert_eq!(
            extract_option_letters("Answer: A, B, C, J", &valid),
            HashSet::from(['A', 'B'])
        );
    }

    // --- to_report_result ---

    #[test]
    fn to_report_result_with_subject_breakdown() {
        let bench = MmluProPlusBenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "categories": ["math"], "output_tokens": 50},
                {"passed": false, "categories": ["math"]},
                {"passed": true, "categories": ["science"], "output_tokens": 30},
            ]
        });
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw,
        };
        let result = bench.to_report_result(&input).unwrap();
        // accuracy = 2/3 * 100 = 66.67%
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 66.67).abs() < 0.1),
            _ => panic!("expected float"),
        }
        // Should have subject breakdowns
        assert!(result.breakdowns.contains_key("By Subject"));
    }

    #[test]
    fn to_report_result_no_categories_no_breakdown() {
        let bench = MmluProPlusBenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true},
                {"passed": false},
            ]
        });
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw,
        };
        let result = bench.to_report_result(&input).unwrap();
        // When no categories, all tasks fall into "unknown" bucket — breakdown still created
        assert!(result.breakdowns.contains_key("By Subject"));
    }

    #[test]
    fn to_report_result_empty() {
        let bench = MmluProPlusBenchmark::default();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": []}),
        };
        let result = bench.to_report_result(&input).unwrap();
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert_eq!(*f, 0.0),
            _ => panic!("expected float"),
        }
    }

    // --- corrupt-cache robustness (H6) ---

    #[test]
    fn corrupt_cache_triggers_redownload_mmlu_pro_plus() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        fs::write(cache_dir.join("test.json"), b"truncated \x01\x02 junk").unwrap();

        let mut server = mockito::Server::new();
        let mock = server
            .mock("GET", "/test.parquet")
            .with_status(200)
            .with_body("not a parquet file")
            .create();
        let url = format!("{}/test.parquet", server.url());

        // Must not panic: corrupt cache falls through to the download path;
        // the fake body is not a parquet file, so the error surfaces instead.
        let err = load_mmlu_pro_plus_data(&cache_dir, &url).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.to_lowercase().contains("mmlu-pro"),
            "error should name the dataset: {msg}"
        );
        mock.assert(); // proves the download was attempted (redownload path)
    }

    #[test]
    fn empty_or_incomplete_cached_dataset_is_not_accepted() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("test.json");
        fs::write(&path, "[]").unwrap();
        assert!(load_mmlu_pro_plus_data(tmp.path(), "https://example.invalid/unused").is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "[]");

        assert!(validate_mmlu_pro_plus_items(&[]).is_err());
    }

    #[test]
    fn valid_cache_is_loaded_without_download_mmlu_pro_plus() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        let items = vec![MmluProPlusItem {
            question: "q".into(),
            choices: vec!["a".into(), "b".into()],
            choices_correct_mask: vec![true, false],
            subject: "math".into(),
        }];
        fs::write(
            cache_dir.join("test.json"),
            serde_json::to_vec(&items).unwrap(),
        )
        .unwrap();

        let loaded = load_mmlu_pro_plus_data(&cache_dir, "https://example.invalid/unused").unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].question, "q");
    }
}
