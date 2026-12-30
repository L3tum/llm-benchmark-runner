use crate::benchmarks::Benchmark;
use crate::benchmarks::answer_classifier::{WrongAnswerClass, classify_wrong_answer};
use crate::config::Model;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use regex::Regex;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::PathBuf;
use std::sync::LazyLock;
use std::sync::Mutex;

/// Single GPQA item from the CSV dataset.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GpqaItem {
    pub question: String,
    pub options: Vec<String>,
    pub answer: String,
    pub category: String,
}

pub struct GpqaBenchmark {
    state: Mutex<GpqaState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct GpqaState {
    items: Vec<GpqaItem>,
    current_idx: usize,
    wrong_classes: BTreeMap<WrongAnswerClass, i64>,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for GpqaBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(GpqaState {
                items: Vec::new(),
                current_idx: 0,
                wrong_classes: BTreeMap::new(),
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

fn load_csv_data(path: &PathBuf) -> Result<Vec<GpqaItem>> {
    use csv::ReaderBuilder;

    let mut items = Vec::new();

    let mut reader = ReaderBuilder::new().has_headers(true).from_path(path)?;

    for record_result in reader.records() {
        let record = record_result?;
        let question = record.get(0).unwrap_or("").trim().to_string();
        let choice1 = record.get(1).unwrap_or("").trim().to_string();
        let choice2 = record.get(2).unwrap_or("").trim().to_string();
        let choice3 = record.get(3).unwrap_or("").trim().to_string();
        let choice4 = record.get(4).unwrap_or("").trim().to_string();
        let answer = record.get(5).unwrap_or("").trim().to_string();
        let category = record.get(6).unwrap_or("").trim().to_string();

        let options = vec![choice1, choice2, choice3, choice4];
        items.push(GpqaItem {
            question,
            options,
            answer,
            category,
        });
    }
    Ok(items)
}

fn group_by_category(items: Vec<GpqaItem>) -> HashMap<String, Vec<GpqaItem>> {
    let mut groups: HashMap<String, Vec<GpqaItem>> = HashMap::new();
    for item in items {
        let category = item.category.clone();
        groups.entry(category).or_default().push(item);
    }
    groups
}

impl Benchmark for GpqaBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "gpqa"
    }

    fn display_name(&self) -> &'static str {
        "GPQA"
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
        let subjects_filter = config.get("subjects");
        let subjects: Option<Vec<String>> = match subjects_filter {
            Some(s) if s.is_string() => Some(
                s.as_str()
                    .unwrap()
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .collect(),
            ),
            Some(s) if s.is_null() => None,
            _ => None,
        };

        let config_split = config
            .get("split")
            .and_then(|v| v.as_str())
            .unwrap_or("diamond");
        let data_path = self.download_dataset(config_split)?;
        let all_items = load_csv_data(&data_path)?;
        let all_data = group_by_category(all_items);

        // Determine which categories to evaluate
        let mut available_categories: Vec<String> = all_data.keys().cloned().collect();
        available_categories.sort();
        let subjects_to_eval: Vec<String> = if let Some(subj) = &subjects {
            let mut result = Vec::new();
            for s in subj {
                if all_data.contains_key(s) {
                    result.push(s.clone());
                } else {
                    eprintln!(
                        "  WARNING: GPQA category '{s}' not found, skipping. Available: {available_categories:?}"
                    );
                }
            }
            result
        } else {
            available_categories
        };

        // Flatten categories into a single list
        let mut items = Vec::new();
        for category in &subjects_to_eval {
            if let Some(questions) = all_data.get(category) {
                let questions = match num_samples {
                    Some(n) if questions.len() > n as usize => questions[..n as usize].to_vec(),
                    _ => questions.clone(),
                };
                items.extend(questions);
            }
        }

        println!(
            "Evaluating GPQA: {} total questions (zero-shot CoT)",
            items.len()
        );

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

        let category = &q.category;
        let choice_map = "ABCD";
        let question_text = q.question.clone();
        let mut prompt = format!(
            "The following are multiple choice questions (with answers) about {category}. Think step by step and then output the answer in the format of \"The answer is (X)\" at the end.\n\n"
        );
        prompt.push_str(&format!("Question: {question_text}\nOptions: "));
        for (i, opt) in q.options.iter().enumerate() {
            prompt.push_str(&format!("{}: {}\n", &choice_map[i..=i], opt));
        }
        prompt.push_str("Answer: ");

        let response = tracker.chat_completion(&model.model_name, "", &prompt)?;
        let pred = extract_answer(&response);
        let expected = q.answer.chars().next();
        let is_correct = pred == expected;
        // Human-readable option text for a letter (for live display / auditing).
        let option_text = |letter: Option<char>| -> Option<String> {
            let c = letter?;
            let i = choice_map.find(c)?;
            q.options.get(i).cloned()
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

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![category.clone()],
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
            "GPQA",
            "accuracy",
            Some(("By Level", "Accuracy by Level")),
            None,
        )
    }
}

impl GpqaBenchmark {
    pub fn download_dataset(&self, split: &str) -> Result<PathBuf> {
        let cache_dir = dirs::cache_dir()
            .unwrap_or_default()
            .join("llm-benchmark-runner")
            .join("gpqa");
        fs::create_dir_all(&cache_dir)?;
        let path = cache_dir.join(format!("{split}.csv"));
        if path.exists() {
            return Ok(path);
        }

        let hf_token = std::env::var("HF_TOKEN").ok();
        let url = crate::datasets::GPQA_URL_TEMPLATE.replace("{0}", split);
        println!("  Downloading GPQA {split} data... (requires HF_TOKEN env variable if gated)");

        let request = reqwest::blocking::get(&url)?;

        // Gated dataset: an unauthenticated 401 means we need HF_TOKEN. Retry
        // with the token if available; otherwise fail loudly.
        let response = if request.status() == 401 {
            match &hf_token {
                Some(token) => {
                    let client = reqwest::blocking::Client::new();
                    let resp = client
                        .get(&url)
                        .header("Authorization", format!("Bearer {token}"))
                        .header("Accept", "text/csv")
                        .send()?;
                    if resp.status().is_success() {
                        resp
                    } else {
                        let status = resp.status();
                        return Err(anyhow::anyhow!(
                            "GPQA download failed: HTTP {status} with HF_TOKEN. The dataset is gated — \
                             accept the license at https://huggingface.co/datasets/idavidrein/gpqa \
                             with the same Hugging Face account."
                        ));
                    }
                }
                None => {
                    return Err(anyhow::anyhow!(
                        "GPQA download failed: HTTP 401. The dataset is gated — set HF_TOKEN \
                         and accept the license at https://huggingface.co/datasets/idavidrein/gpqa"
                    ));
                }
            }
        } else if !request.status().is_success() {
            let status = request.status();
            return Err(anyhow::anyhow!(
                "GPQA download failed: HTTP {status} for {url}. If the dataset is gated, accept the \
                 license at https://huggingface.co/datasets/idavidrein/gpqa and set HF_TOKEN."
            ));
        } else {
            request
        };

        // Only ever cache successful downloads — an HTML error page written to
        // the cache would otherwise masquerade as an empty dataset forever.
        let bytes = response.bytes()?;
        fs::write(&path, bytes)?;

        Ok(path)
    }
}

static RE_ANSWER_IS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\banswer is\s*\(?([A-D])\)?").unwrap());
static RE_ANSWER_COLON: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[aA]nswer:\s*([A-D])").unwrap());
static RE_LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b([A-D])\b").unwrap());
static RE_SEQUENCE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-D]\b\s*[,;]\s*\b[A-D]\b").unwrap());

pub(super) fn extract_answer(text: &str) -> Option<char> {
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

    // Final fallback: find the last single letter from A-D that isn't part of a sequence.
    let re_sequence = RE_SEQUENCE
        .find_iter(text)
        .map(|m| (m.start(), m.end()))
        .collect::<Vec<_>>();

    let mut last_letter = None;
    for caps in RE_LETTER.captures_iter(text) {
        if let Some(letter_match) = caps.get(1) {
            let start = letter_match.start();
            let in_sequence = re_sequence.iter().any(|(s, e)| start >= *s && start < *e);
            if !in_sequence {
                last_letter = letter_match.as_str().chars().next();
            }
        }
    }
    last_letter
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_answer_from_answer_patterns() {
        assert_eq!(extract_answer("The answer is (C)"), Some('C'));
        assert_eq!(extract_answer("Answer: D"), Some('D'));
    }

    #[test]
    fn extract_answer_answer_is_takes_precedence() {
        // "answer is" wins over "Answer:" even if it comes earlier.
        assert_eq!(extract_answer("answer is A; final Answer: B"), Some('A'));
    }

    #[test]
    fn extract_answer_ignores_sequences() {
        // A/B pairs in a sequence should be skipped in the fallback path.
        let out = extract_answer("The options are A, B, C. choose one");
        assert_eq!(out, Some('C'));
    }
}
