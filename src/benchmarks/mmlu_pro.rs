use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::LazyLock;
use std::sync::Mutex;

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct MmluItem {
    pub question: String,
    pub options: Vec<String>,
    pub cot_content: Option<String>,
    pub answer: String,
    pub category: String,
}

pub struct MmluProBenchmark {
    state: Mutex<MmluProState>,
}

#[derive(Clone, Serialize, Deserialize)]
struct MmluProState {
    items: Vec<MmluItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for MmluProBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(MmluProState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

fn select_mmlu_items(
    items: Vec<MmluItem>,
    subjects: Option<Vec<String>>,
    num_samples: Option<usize>,
) -> Vec<MmluItem> {
    let mut groups = BTreeMap::new();
    for item in items {
        groups
            .entry(item.category.clone())
            .or_insert_with(Vec::new)
            .push(item);
    }

    let categories = match subjects {
        Some(subjects) => subjects
            .into_iter()
            .filter(|subject| {
                if groups.contains_key(subject) {
                    true
                } else {
                    eprintln!(
                        "  WARNING: MMLU-Pro subject '{subject}' not found. Available: {:?}",
                        groups.keys().collect::<Vec<_>>()
                    );
                    false
                }
            })
            .collect::<Vec<_>>(),
        None => groups.keys().cloned().collect(),
    };

    let mut selected = Vec::new();
    for category in categories {
        let Some(mut category_items) = groups.remove(&category) else {
            continue;
        };
        if let Some(limit) = num_samples {
            category_items.truncate(limit);
        }
        selected.extend(category_items);
    }
    selected
}

impl MmluProBenchmark {
    pub fn download_dataset(&self, _split: &str) -> Result<PathBuf> {
        let cache_dir = dirs::cache_dir()
            .unwrap_or_default()
            .join("llm-benchmark-runner")
            .join("mmlu_pro");
        fs::create_dir_all(&cache_dir)?;
        let path = cache_dir.join("test.json");
        if path.exists() {
            return Ok(path);
        }
        // MMLU-Pro is now hosted as a single consolidated test parquet with a
        // per-item `category` column.
        let url = crate::datasets::MMLU_PRO.url;
        println!("  Downloading MMLU-Pro test data...");
        let rows = download_parquet_records(url, 3, 120, "llm-benchmark-runner")?;
        let items: Vec<MmluItem> = rows
            .iter()
            .map(|r| MmluItem {
                question: r
                    .get("question")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                options: r
                    .get("options")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default(),
                cot_content: r
                    .get("cot_content")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                answer: r
                    .get("answer")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                category: r
                    .get("category")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
            })
            .collect();
        fs::write(&path, serde_json::to_vec(&items)?)?;
        Ok(path)
    }

    pub fn load_dataset(&self, path: &PathBuf) -> Result<Vec<MmluItem>> {
        let content = fs::read_to_string(path)?;
        let items: Vec<MmluItem> = serde_json::from_str(&content)?;
        Ok(items)
    }

    /// Load at most `max_items` items from the dataset file, avoiding
    /// full-struct deserialization for items beyond the cap (P4.5a).
    pub fn load_dataset_capped(&self, path: &PathBuf, max_items: usize) -> Result<Vec<MmluItem>> {
        let content = fs::read_to_string(path)?;
        let all: Vec<serde_json::Value> = serde_json::from_str(&content)?;
        all.into_iter()
            .take(max_items)
            .map(serde_json::from_value::<MmluItem>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| anyhow::anyhow!("Failed to parse MMLU-Pro item: {e}"))
    }
}

impl Benchmark for MmluProBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "mmlu_pro"
    }

    fn display_name(&self) -> &'static str {
        "MMLU-Pro"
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
        let data_path = self.download_dataset("test")?;
        let items = self.load_dataset(&data_path)?;
        let subjects = crate::config::extract_string_vec(config, "subjects")
            .filter(|subjects| !subjects.is_empty());
        let num_samples = config
            .get("num_samples")
            .and_then(yaml_serde::Value::as_i64)
            .and_then(|value| usize::try_from(value).ok());
        let items = select_mmlu_items(items, subjects, num_samples);
        println!("MMLU-Pro: {} total questions", items.len());
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.items = items;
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
        let prompt = build_prompt(&q.category, &question_text, &q.options);

        let response = tracker.chat_completion(&model.model_name, "", &prompt)?;
        let pred = extract_answer(&response);
        let expected = q.answer.chars().next();
        let is_correct = pred == expected;
        // Human-readable option text for a letter (for live display / auditing).
        let option_text = |letter: Option<char>| -> Option<String> {
            let c = letter?;
            let i = c as u8 - b'A';
            if i < 26 {
                q.options.get(i as usize).cloned()
            } else {
                None
            }
        };

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![q.category.clone()],
            )
            .with_metadata(Some(serde_json::json!({
                "question": question_text,
                "expected": expected.map(|c| c.to_string()),
                "predicted": pred.map(|c| c.to_string()),
                "expected_text": option_text(expected),
                "predicted_text": option_text(pred),
                "correct": is_correct,
                "response_tail": crate::shared::tail_of(&response, 200),
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "MMLU-Pro",
            "accuracy",
            Some(("By Subject", "Accuracy by Subject")),
            None,
        )
    }
}

/// Build the MMLU-Pro zero-shot-CoT prompt.
///
/// Options are labeled A.. by index — MMLU-Pro has up to 10 options (A–J).
/// A fixed 8-char `choice_map` would silently drop options I and J, making
/// ~17% of the benchmark (all I/J answers) unsolvable; the regression test
/// `build_prompt_labels_ten_options` guards this.
fn build_prompt(category: &str, question: &str, options: &[String]) -> String {
    let mut prompt = format!(
        "The following are multiple choice questions (with answers) about {category}. Think step by step and then output the answer in the format of \"The answer is (X)\" at the end.\n\n"
    );
    prompt.push_str(&format!("Question: {question}\nOptions: "));
    for (i, opt) in options.iter().enumerate() {
        let label = (b'A' + i.min(25) as u8) as char;
        prompt.push_str(&format!("{label}: {opt}\n"));
    }
    prompt.push_str("Answer: ");
    prompt
}

static RE_ANSWER_IS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\banswer is\s*\(?([A-J])\)?").unwrap());
static RE_ANSWER_COLON: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[aA]nswer:\s*([A-J])").unwrap());
static RE_LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b([A-J])\b").unwrap());
static RE_SEQUENCE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[A-J][\s]*[,;:]\s*[A-J]").unwrap());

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

    // Final: last single letter from A-J, excluding those part of a sequence (e.g., "A, B")
    let mut last_letter = None;
    for caps in RE_LETTER.captures_iter(text) {
        if let Some(letter_match) = caps.get(1) {
            let letter_start = letter_match.start();
            let end = text.len().min(letter_start + 6);
            // Floor to nearest char boundary so we don't panic on multi-byte chars (e.g. '→')
            let end = floor_char_boundary(text, end);
            let context = &text[letter_start..end];
            if RE_SEQUENCE.find(context).is_some() {
                continue;
            }
            last_letter = letter_match.as_str().chars().next();
        }
    }
    last_letter
}

/// Walk backwards from byte index `i` to the nearest valid UTF-8 char boundary.
fn floor_char_boundary(s: &str, i: usize) -> usize {
    let mut i = i.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_applies_sample_limit_per_subject() {
        let item = |category: &str, question: &str| MmluItem {
            question: question.to_string(),
            options: vec!["a".into(), "b".into()],
            cot_content: None,
            answer: "A".into(),
            category: category.to_string(),
        };
        let items = vec![
            item("business", "b1"),
            item("business", "b2"),
            item("biology", "bio1"),
            item("biology", "bio2"),
            item("chemistry", "chem1"),
        ];
        let selected = select_mmlu_items(
            items,
            Some(vec!["business".into(), "biology".into()]),
            Some(1),
        );
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].category, "business");
        assert_eq!(selected[0].question, "b1");
        assert_eq!(selected[1].category, "biology");
        assert_eq!(selected[1].question, "bio1");
    }

    #[test]
    fn build_prompt_labels_ten_options() {
        // Regression: MMLU-Pro questions have up to 10 options (A–J). A fixed
        // 8-char choice_map would drop I and J, making those answers unsolvable.
        let options: Vec<String> = (0..10).map(|i| format!("opt {i}")).collect();
        let prompt = build_prompt("math", "Pick one?", &options);
        for (i, expected) in "ABCDEFGHIJ".chars().enumerate() {
            assert!(
                prompt.contains(&format!("{expected}: opt {i}")),
                "missing option label {expected}:\n{prompt}"
            );
        }
        // And it must not invent a 9th/10th label beyond J.
        assert!(!prompt.contains("K: "));
    }

    #[test]
    fn extract_answer_from_answer_is() {
        assert_eq!(extract_answer("The answer is (D)."), Some('D'));
        assert_eq!(extract_answer("answer is E"), Some('E'));
    }

    #[test]
    fn extract_answer_from_answer_colon() {
        assert_eq!(extract_answer("Answer: B"), Some('B'));
        assert_eq!(extract_answer("the answer: A"), Some('A'));
    }

    #[test]
    fn extract_answer_prefers_last_after_priority() {
        // RE_ANSWER_IS takes precedence; among its matches, use the last.
        let text = "First: answer is A. Conclusion: answer is F";
        assert_eq!(extract_answer(text), Some('F'));
    }

    #[test]
    fn extract_answer_falls_back_to_answer_colon() {
        // No "answer is" → falls back to "Answer:" colon pattern.
        assert_eq!(extract_answer("The Answer: B"), Some('B'));
    }

    #[test]
    fn extract_answer_ignores_letters_running_out_of_range() {
        // 'Z' is not A-J, so it must not be returned.
        assert_eq!(extract_answer("The answer is Z"), None);
    }

    #[test]
    fn extract_answer_with_multibyte_chars_does_not_panic() {
        // Regression: slicing by `start + N` bytes panicked when the 6-byte
        // context window ended inside a multi-byte UTF-8 char (e.g. '→').
        assert_eq!(extract_answer("Answer: C →"), Some('C'));
        assert_eq!(extract_answer("E →"), Some('E'));
        assert_eq!(extract_answer("C → D → final"), Some('D'));
    }

    #[test]
    fn extract_answer_none_when_no_letter() {
        assert_eq!(extract_answer("unknown response text here"), None);
    }

    #[cfg(test)]
    mod accuracy_consistency {
        use super::*;
        use crate::shared::{BenchmarkResult, ScoreValue, TaskResult};

        fn make_results(passed_count: usize, total: usize) -> Vec<TaskResult> {
            (0..total)
                .map(|i| {
                    let passed = i < passed_count;
                    TaskResult::new(
                        format!("task-{i}"),
                        passed,
                        if passed { 1.0 } else { 0.0 },
                        vec!["test-category".to_string()],
                    )
                })
                .collect()
        }

        #[test]
        fn accuracy_equals_pass_rate_no_double_multiplication() {
            // 3 passed / 4 total → pass_rate = 75.0 (percent)
            let task_results = make_results(3, 4);
            let b = BenchmarkResult::from_task_results(task_results);

            // Verify pass_rate is 75.0
            match &b.scores.get("pass_rate").unwrap().value {
                ScoreValue::Float(f) => assert!((f - 75.0).abs() < 1e-6, "pass_rate = {f}"),
                v => panic!("expected float pass_rate, got {v:?}"),
            }

            // Run through to_report_result and check accuracy is also 75.0 (NOT 7500.0)
            let bench = MmluProBenchmark::default();
            let report_result = bench
                .to_report_result(&b)
                .expect("to_report_result should succeed");

            let accuracy = match &report_result.scores.get("accuracy").unwrap().value {
                ScoreValue::Float(f) => *f,
                v => panic!("expected float accuracy, got {v:?}"),
            };

            assert!(
                (accuracy - 75.0).abs() < 1e-6,
                "accuracy should be 75.0 (percent), got {accuracy} — possible double multiplication"
            );
            // Explicitly assert it is NOT 7500.0 (the bug we're guarding against)
            assert!(
                (accuracy - 7500.0).abs() > 1e-2,
                "accuracy must NOT be 7500.0 (double-multiplication bug)"
            );
        }

        #[test]
        fn accuracy_100_percent_all_passed() {
            let task_results = make_results(5, 5);
            let b = BenchmarkResult::from_task_results(task_results);

            let bench = MmluProBenchmark::default();
            let report_result = bench
                .to_report_result(&b)
                .expect("to_report_result should succeed");

            let accuracy = match &report_result.scores.get("accuracy").unwrap().value {
                ScoreValue::Float(f) => *f,
                v => panic!("expected float accuracy, got {v:?}"),
            };
            assert!(
                (accuracy - 100.0).abs() < 1e-6,
                "expected 100.0 accuracy, got {accuracy}"
            );
        }

        #[test]
        fn accuracy_0_percent_none_passed() {
            let task_results = make_results(0, 4);
            let b = BenchmarkResult::from_task_results(task_results);

            let bench = MmluProBenchmark::default();
            let report_result = bench
                .to_report_result(&b)
                .expect("to_report_result should succeed");

            let accuracy = match &report_result.scores.get("accuracy").unwrap().value {
                ScoreValue::Float(f) => *f,
                v => panic!("expected float accuracy, got {v:?}"),
            };
            assert!(
                (accuracy - 0.0).abs() < 1e-6,
                "expected 0.0 accuracy, got {accuracy}"
            );
        }
    }

    #[cfg(test)]
    mod resume {
        use super::*;
        use crate::benchmarks::Benchmark;
        use crate::client::Client;
        use crate::config::Model;
        use crate::token_tracker::TokenTracker;

        const MOCK_OK: &str = r#"{"choices":[{"message":{"content":"The answer is B"}}],"usage":{"prompt_tokens":10,"completion_tokens":5}}"#;

        fn make_item(i: usize) -> MmluItem {
            MmluItem {
                question: format!("Q{i}?"),
                options: vec!["a".into(), "b".into()],
                cot_content: None,
                answer: "A".into(),
                category: "test".into(),
            }
        }

        fn dummy_model() -> Model {
            Model {
                model_name: "m".into(),
                display_name: "Model".into(),
                cmd: "true".into(),
                proxy: "http://127.0.0.1:1".into(),
                cmd_stop: None,
                set_params: None,
                rate_limit_ms: None,
            }
        }

        fn fill_items(bench: &MmluProBenchmark, n: usize) {
            let mut s = bench.state.lock().unwrap();
            s.items = (0..n).map(make_item).collect();
            s.current_idx = 0;
            s.completed_ids.clear();
        }

        #[test]
        fn load_completed_ids_counts_only_known_tasks() {
            let bench = MmluProBenchmark::default();
            fill_items(&bench, 5);
            let ids: std::collections::HashSet<String> =
                ["task-0", "task-1", "task-2", "task-9", "bogus"]
                    .iter()
                    .map(std::string::ToString::to_string)
                    .collect();
            assert_eq!(bench.load_completed_ids(&ids), 3);
        }

        #[test]
        fn execute_one_returns_none_when_all_completed() {
            let bench = MmluProBenchmark::default();
            fill_items(&bench, 5);
            let ids: std::collections::HashSet<String> =
                (0..5).map(|i| format!("task-{i}")).collect();
            bench.load_completed_ids(&ids);
            let client = Client::new("http://127.0.0.1:1").unwrap();
            let mut tracker = TokenTracker::new(client);
            let model = dummy_model();
            // Must not attempt any network call — every task is skipped.
            assert!(
                bench
                    .execute_one(&model, &yaml_serde::Value::Null, &mut tracker)
                    .unwrap()
                    .is_none()
            );
        }

        #[test]
        fn execute_one_skips_completed_and_executes_in_order() {
            let mut server = mockito::Server::new();
            let mock = server
                .mock("POST", "/v1/chat/completions")
                .with_status(200)
                .with_header("content-type", "application/json")
                .with_body(MOCK_OK)
                .create();
            let bench = MmluProBenchmark::default();
            fill_items(&bench, 4);
            // tasks 0 and 2 were completed in an earlier run
            let ids: std::collections::HashSet<String> = ["task-0", "task-2"]
                .iter()
                .map(std::string::ToString::to_string)
                .collect();
            bench.load_completed_ids(&ids);

            let base = format!("{}/v1", server.url());
            let client = Client::new(&base).unwrap();
            let mut tracker = TokenTracker::new(client);
            let model = dummy_model();

            let r1 = bench
                .execute_one(&model, &yaml_serde::Value::Null, &mut tracker)
                .unwrap()
                .expect("task-1 should run");
            assert_eq!(r1.task_id, "task-1");
            let r2 = bench
                .execute_one(&model, &yaml_serde::Value::Null, &mut tracker)
                .unwrap()
                .expect("task-3 should run");
            assert_eq!(r2.task_id, "task-3");
            assert!(
                bench
                    .execute_one(&model, &yaml_serde::Value::Null, &mut tracker)
                    .unwrap()
                    .is_none()
            );
            mock.expect(2).assert(); // only tasks 1 and 3 hit the API
        }
    }
}
