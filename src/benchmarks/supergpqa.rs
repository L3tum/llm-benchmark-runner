use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_with_retry_bytes;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use rand::SeedableRng;
use rand::prelude::SliceRandom;
use rand::rngs::StdRng;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::PathBuf;
use std::sync::LazyLock;
use std::sync::Mutex;

/// Single `SuperGPQA` item from the JSONL dataset.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct SuperGpqaItem {
    uuid: String,
    question: String,
    options: Vec<String>,
    answer: String,
    answer_letter: String,
    discipline: String,
    field: String,
    subfield: String,
    difficulty: String,
    #[serde(default)]
    is_calculation: bool,
}

pub struct SuperGpqaBenchmark {
    state: Mutex<SuperGpqaState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct SuperGpqaState {
    items: Vec<SuperGpqaItem>,
    current_idx: usize,
    wrong_classes:
        std::collections::BTreeMap<crate::benchmarks::answer_classifier::WrongAnswerClass, i64>,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for SuperGpqaBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(SuperGpqaState {
                items: Vec::new(),
                current_idx: 0,
                wrong_classes: std::collections::BTreeMap::new(),
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

fn load_jsonl_data(path: &PathBuf) -> Result<Vec<SuperGpqaItem>> {
    use std::io::{BufRead, BufReader};

    let mut items = Vec::new();
    let file = fs::File::open(path)?;
    let reader = BufReader::new(file);

    for line_result in reader.lines() {
        let line = line_result?;
        if line.is_empty() {
            continue;
        }
        let item: SuperGpqaItem = serde_json::from_str(&line)?;
        items.push(item);
    }
    Ok(items)
}

type GroupedData = (
    HashMap<String, Vec<SuperGpqaItem>>, // discipline
    HashMap<String, Vec<SuperGpqaItem>>, // field
    HashMap<String, Vec<SuperGpqaItem>>, // subfield
    HashMap<String, Vec<SuperGpqaItem>>, // difficulty
);

fn group_all(items: Vec<SuperGpqaItem>) -> GroupedData {
    let mut by_discipline: HashMap<String, Vec<SuperGpqaItem>> = HashMap::new();
    let mut by_field: HashMap<String, Vec<SuperGpqaItem>> = HashMap::new();
    let mut by_subfield: HashMap<String, Vec<SuperGpqaItem>> = HashMap::new();
    let mut by_difficulty: HashMap<String, Vec<SuperGpqaItem>> = HashMap::new();

    for item in items {
        by_discipline
            .entry(item.discipline.clone())
            .or_default()
            .push(item.clone());
        by_field
            .entry(item.field.clone())
            .or_default()
            .push(item.clone());
        by_subfield
            .entry(item.subfield.clone())
            .or_default()
            .push(item.clone());
        by_difficulty
            .entry(item.difficulty.clone())
            .or_default()
            .push(item);
    }

    (by_discipline, by_field, by_subfield, by_difficulty)
}

/// Build the `CoT` multiple-choice prompt for a `SuperGPQA` question.
///
/// `SuperGPQA` questions have up to 10 options (A–J), not just four, so option
/// labels are derived from the index rather than sliced from a fixed string.
fn build_prompt(question_text: &str, options: &[String], discipline: &str) -> String {
    let mut prompt = format!(
        "The following are multiple choice questions (with answers) about {discipline}. Think step by step and then output the answer in the format of \"The answer is (X)\" at the end.\n\n"
    );
    prompt.push_str(&format!("Question: {question_text}\nOptions: "));
    for (i, opt) in options.iter().enumerate() {
        let label = (b'A' + i.min(25) as u8) as char;
        prompt.push_str(&format!("{label}: {opt}\n"));
    }
    prompt.push_str("Answer: ");
    prompt
}

impl Benchmark for SuperGpqaBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "supergpqa"
    }

    fn display_name(&self) -> &'static str {
        "SuperGPQA"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Knowledge
    }

    fn progress(&self) -> Option<(usize, usize)> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some((state.current_idx, state.items.len()))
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

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let num_samples: Option<i64> = config
            .get("num_samples")
            .and_then(yaml_serde::Value::as_i64);
        let data_path = self.download_dataset()?;
        let all_items = load_jsonl_data(&data_path)?;

        let subjects_filter = config.get("subjects");
        let subjects: Option<Vec<String>> = match subjects_filter {
            Some(s) if s.is_string() => Some(
                s.as_str()
                    .unwrap()
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .collect(),
            ),
            _ => None,
        };

        let all_data = group_all(all_items);
        let mut available_disciplines: Vec<String> = all_data.0.keys().cloned().collect();
        available_disciplines.sort();
        let disciplines_to_eval: Vec<String> = if let Some(subj) = &subjects {
            let mut result = Vec::new();
            for s in subj {
                if all_data.0.contains_key(s) {
                    result.push(s.clone());
                } else {
                    eprintln!(
                        "  WARNING: SuperGPQA discipline '{s}' not found. Available: {available_disciplines:?}"
                    );
                }
            }
            result
        } else {
            available_disciplines
        };

        // Flatten disciplines into single list
        let mut items = Vec::new();
        for disc in &disciplines_to_eval {
            if let Some(questions) = all_data.0.get(disc) {
                let qs = match num_samples {
                    Some(n) if questions.len() > n as usize => questions[..n as usize].to_vec(),
                    _ => questions.clone(),
                };
                items.extend(qs);
            }
        }

        // Shuffle with seed
        let seed = config
            .get("seed")
            .and_then(yaml_serde::Value::as_i64)
            .unwrap_or(42);
        let mut rng = StdRng::seed_from_u64(seed as u64);
        items.shuffle(&mut rng);

        println!("Evaluating SuperGPQA: {} total questions", items.len());

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.items = items;
        state.current_idx = 0;
        state.wrong_classes = BTreeMap::new();
        state.completed_ids.clear();
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        use crate::benchmarks::answer_classifier::classify_wrong_answer;

        let (q, idx) = {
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
                let q = state.items[idx].clone();
                state.current_idx += 1;
                break (q, idx);
            }
        };

        let question_text = q.question.clone();
        let prompt = build_prompt(&question_text, &q.options, &q.discipline);

        let response = tracker.chat_completion(&model.model_name, "", &prompt)?;
        let pred = extract_answer(&response);
        let expected = q.answer_letter.chars().next();
        let is_correct = pred == expected;
        // Human-readable option text for a letter (for live display / auditing).
        // SuperGPQA options are labeled A.. in build_prompt (A + index).
        let option_text = |letter: Option<char>| -> Option<String> {
            let c = letter?;
            let i = c as u8 - b'A';
            if i < 26 {
                q.options.get(i as usize).cloned()
            } else {
                None
            }
        };

        if !is_correct {
            let wrong_class =
                classify_wrong_answer(&response, &question_text, expected.unwrap_or('?'), pred);
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let counter = state.wrong_classes.entry(wrong_class).or_insert(0);
            *counter += 1;
        }

        // Build categories from all dimensions
        let categories = vec![
            q.discipline.clone(),
            q.field.clone(),
            q.subfield.clone(),
            q.difficulty.clone(),
        ];

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                categories,
            )
            .with_metadata(Some(serde_json::json!({
                "question": question_text,
                "expected": expected.map(|c| c.to_string()),
                "predicted": pred.map(|c| c.to_string()),
                "expected_text": option_text(expected),
                "predicted_text": option_text(pred),
                "correct": is_correct,
                "response_tail": crate::shared::tail_of(&response, 200),
                "discipline": q.discipline,
                "field": q.field,
                "subfield": q.subfield,
                "difficulty": q.difficulty,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "SuperGPQA",
            "accuracy",
            Some(("By Level", "Accuracy by Level")),
            None,
        )
    }
}

impl SuperGpqaBenchmark {
    pub fn download_dataset(&self) -> Result<PathBuf> {
        let cache_dir = dirs::cache_dir()
            .unwrap_or_default()
            .join("llm-benchmark-runner")
            .join("supergpqa");
        fs::create_dir_all(&cache_dir)?;
        let path = cache_dir.join("SuperGPQA-all.jsonl");
        if path.exists() {
            return Ok(path);
        }

        let url = crate::datasets::SUPERGPQA.url;
        println!("  Downloading SuperGPQA dataset (with retry + timeout)...");

        // Use shared download utility with retry and timeout
        let bytes = download_with_retry_bytes(url, 3, 120, "llm-benchmark-runner")?;
        fs::write(&path, bytes)?;

        Ok(path)
    }
}

// Precompiled regexes to avoid repeated compilation overhead during evaluation
static RE_ANSWER_IS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\banswer is\s*\(?([A-J])\)?").unwrap());
static RE_ANSWER_COLON: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[aA]nswer:\s*([A-J])").unwrap());
static RE_LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b([A-J])\b").unwrap());
static RE_SEQUENCE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-J]\b\s*[,;]\s*\b[A-J]\b").unwrap());

fn extract_answer(text: &str) -> Option<char> {
    // Scan entire text for answer patterns, use the last match
    if let Some(caps) = RE_ANSWER_IS.captures_iter(text).last()
        && let Some(m) = caps.get(1)
    {
        return m.as_str().chars().next();
    }

    if let Some(caps) = RE_ANSWER_COLON.captures_iter(text).last()
        && let Some(m) = caps.get(1)
    {
        return m.as_str().chars().next();
    }

    // Final fallback: find the last single letter from A-J that isn't part of a sequence.
    // For pronouns ("I", "A", "J"), only accept if the letter is the last word in the text,
    // to avoid false positives from sentences like "I think the answer is C".
    let sequences = RE_SEQUENCE
        .find_iter(text)
        .map(|m| (m.start(), m.end()))
        .collect::<Vec<_>>();

    let mut last_letter = None;
    for caps in RE_LETTER.captures_iter(text) {
        if let Some(letter_match) = caps.get(1) {
            let start = letter_match.start();
            let letter = letter_match.as_str().chars().next().unwrap_or(' ');
            let in_sequence = sequences.iter().any(|(s, e)| start >= *s && start < *e);

            if !in_sequence {
                // For pronouns (I, A, J), only accept if it's the last word in the text.
                // A word is last if the text after the match contains no more alphabetic characters
                // (i.e., only whitespace and punctuation remain).
                let is_pronoun = letter == 'I' || letter == 'A' || letter == 'J';
                let is_last_word = !text[start + 1..].chars().any(char::is_alphabetic);

                if !is_pronoun || is_last_word {
                    last_letter = Some(letter);
                }
            }
        }
    }
    last_letter
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;

    // Helper to create a JSONL file with items for testing
    type JsonlItem = (
        &'static str,
        &'static str,
        Vec<&'static str>,
        &'static str,
        &'static str,
        &'static str,
        &'static str,
    );
    fn create_test_jsonl(dir: &std::path::Path, items: &[JsonlItem]) -> PathBuf {
        let path = dir.join("test.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        for (uuid, question, options, answer_letter, discipline, field, subfield) in items {
            let item = SuperGpqaItem {
                uuid: uuid.to_string(),
                question: question.to_string(),
                options: options
                    .iter()
                    .map(std::string::ToString::to_string)
                    .collect(),
                answer: "A".to_string(),
                answer_letter: answer_letter.to_string(),
                discipline: discipline.to_string(),
                field: field.to_string(),
                subfield: subfield.to_string(),
                difficulty: "middle".to_string(),
                is_calculation: false,
            };
            writeln!(file, "{}", serde_json::to_string(&item).unwrap()).unwrap();
        }
        path
    }

    #[test]
    fn build_prompt_supports_ten_options() {
        // SuperGPQA questions have up to 10 options (A–J); the old
        // `choice_map = "ABCD"` sliced panicked at option index 4. Regression
        // guard for the 10-option shape found in the real dataset.
        let options: Vec<String> = (0..10).map(|i| format!("opt {i}")).collect();
        let prompt = build_prompt("What is X?", &options, "Physics");
        assert!(prompt.contains("A: opt 0"));
        assert!(prompt.contains("E: opt 4"));
        assert!(prompt.contains("J: opt 9"));
        assert!(prompt.ends_with("Answer: "));
    }

    #[test]
    fn test_extract_answer_pattern_answer_is_paren() {
        assert_eq!(extract_answer("The answer is (C)."), Some('C'));
        assert_eq!(
            extract_answer("The answer is (D). So that's correct."),
            Some('D')
        );
    }

    #[test]
    fn test_extract_answer_pattern_answer_is_no_paren() {
        assert_eq!(extract_answer("The answer is A."), Some('A'));
        assert_eq!(extract_answer("The answer is B, I think."), Some('B'));
    }

    #[test]
    fn test_extract_answer_pattern_answer_colon() {
        assert_eq!(extract_answer("Answer: C"), Some('C'));
        assert_eq!(extract_answer("answer: D"), Some('D'));
    }

    #[test]
    fn test_extract_answer_pattern_mixed() {
        // "answer is" takes priority
        assert_eq!(extract_answer("Answer: A\nThe answer is (B)"), Some('B'));
    }

    #[test]
    fn test_extract_answer_fallback_single_letter() {
        assert_eq!(
            extract_answer("Therefore, B is the right choice."),
            Some('B')
        );
        assert_eq!(
            extract_answer("Options: A) foo B) bar\n\nB is correct."),
            Some('B')
        );
    }

    #[test]
    fn test_extract_answer_ignores_sequence() {
        // A sequence "A, B" should be skipped
        assert_eq!(
            extract_answer("Options are A, B. The answer is C."),
            Some('C')
        );
        // Only the sequence, no other match — all letters are in sequences, so None
        assert_eq!(extract_answer("Options A, B, C, D."), None);
    }

    #[test]
    fn test_extract_answer_no_match() {
        // "I" as a pronoun in the middle of a sentence should not be picked up
        assert_eq!(extract_answer("I don't know."), None);
        assert_eq!(extract_answer("The sky is blue."), None);
        // "A" as a pronoun in the middle should not be picked up
        assert_eq!(extract_answer("A is the correct answer."), None);
    }

    #[test]
    fn test_extract_answer_last_word_pronoun() {
        // If a pronoun is the last word (trailing punctuation only), it can be a valid answer
        assert_eq!(extract_answer("The answer is A."), Some('A'));
        assert_eq!(extract_answer("Maybe J."), Some('J'));
        // "I" as the last word (sentence ends with "I.") should be accepted
        assert_eq!(extract_answer("I think I know the answer, I."), Some('I'));
    }

    #[test]
    fn test_extract_answer_pronoun_not_last() {
        // "I" as the first word (not last) should not be accepted
        assert_eq!(extract_answer("I think."), None);
    }

    #[test]
    fn test_extract_answer_last_match_wins() {
        assert_eq!(
            extract_answer("The answer is (A) but wait, the answer is (B)."),
            Some('B')
        );
    }

    #[test]
    fn test_load_jsonl_data() {
        let dir = tempdir().unwrap();
        let path = create_test_jsonl(
            dir.path(),
            &[
                (
                    "1",
                    "What is 2+2?",
                    vec!["3", "4", "5"],
                    "B",
                    "Mathematics",
                    "Algebra",
                    "Elementary Algebra",
                ),
                (
                    "2",
                    "What is 3+3?",
                    vec!["5", "6", "7"],
                    "B",
                    "Mathematics",
                    "Algebra",
                    "Elementary Algebra",
                ),
            ],
        );
        let items = load_jsonl_data(&path).unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].uuid, "1");
        assert_eq!(items[1].answer_letter, "B");
    }

    #[test]
    fn test_load_jsonl_empty_lines_ignored() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.jsonl");
        let mut file = fs::File::create(&path).unwrap();
        writeln!(file).unwrap();
        let item = SuperGpqaItem {
            uuid: "1".to_string(),
            question: "Q".to_string(),
            options: vec!["A".to_string()],
            answer: "A".to_string(),
            answer_letter: "A".to_string(),
            discipline: "D".to_string(),
            field: "F".to_string(),
            subfield: "S".to_string(),
            difficulty: "e".to_string(),
            is_calculation: false,
        };
        writeln!(file, "{}", serde_json::to_string(&item).unwrap()).unwrap();
        writeln!(file).unwrap();
        let items = load_jsonl_data(&path).unwrap();
        assert_eq!(items.len(), 1);
    }

    #[test]
    fn test_group_all_single_pass() {
        let items = vec![
            SuperGpqaItem {
                uuid: "1".to_string(),
                question: "Q".to_string(),
                options: vec![],
                answer: "A".to_string(),
                answer_letter: "A".to_string(),
                discipline: "Math".to_string(),
                field: "Algebra".to_string(),
                subfield: "Elem".to_string(),
                difficulty: "easy".to_string(),
                is_calculation: false,
            },
            SuperGpqaItem {
                uuid: "2".to_string(),
                question: "Q2".to_string(),
                options: vec![],
                answer: "A".to_string(),
                answer_letter: "A".to_string(),
                discipline: "Biology".to_string(),
                field: "Bio".to_string(),
                subfield: "Mol".to_string(),
                difficulty: "hard".to_string(),
                is_calculation: false,
            },
            SuperGpqaItem {
                uuid: "3".to_string(),
                question: "Q3".to_string(),
                options: vec![],
                answer: "A".to_string(),
                answer_letter: "A".to_string(),
                discipline: "Math".to_string(),
                field: "Geometry".to_string(),
                subfield: "Elem".to_string(),
                difficulty: "easy".to_string(),
                is_calculation: false,
            },
        ];
        let (by_discipline, by_field, by_subfield, by_difficulty) = group_all(items);

        // Discipline
        assert_eq!(by_discipline.len(), 2);
        assert_eq!(by_discipline["Math"].len(), 2);
        assert_eq!(by_discipline["Biology"].len(), 1);

        // Field
        assert_eq!(by_field["Algebra"].len(), 1);
        assert_eq!(by_field["Geometry"].len(), 1);
        assert_eq!(by_field["Bio"].len(), 1);

        // Subfield
        assert_eq!(by_subfield["Elem"].len(), 2);
        assert_eq!(by_subfield["Mol"].len(), 1);

        // Difficulty
        assert_eq!(by_difficulty["easy"].len(), 2);
        assert_eq!(by_difficulty["hard"].len(), 1);
    }
}
