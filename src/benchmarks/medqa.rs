//! MedQA-USMLE Benchmark
//!
//! Medical knowledge multiple-choice QA dataset from HuggingFace
//! (`GBaker/MedQA-USMLE-4-options`). Uses the same pattern as GPQA
//! (single-turn chat_completion, answer extraction via regexes).

use crate::benchmarks::Benchmark;
use crate::benchmarks::answer_classifier::{WrongAnswerClass, classify_wrong_answer};
use crate::config::Model;
use crate::download::download_with_retry_bytes;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use regex::Regex;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::sync::LazyLock;
use std::sync::Mutex;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MedqaItem {
    pub question: String,
    pub options: Vec<String>,
    pub answer: String,
    pub topic: String,
}

pub struct MedqaBenchmark {
    state: Mutex<MedqaState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct MedqaState {
    items: Vec<MedqaItem>,
    current_idx: usize,
    wrong_classes: BTreeMap<WrongAnswerClass, i64>,
}

impl Default for MedqaBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(MedqaState {
                items: Vec::new(),
                current_idx: 0,
                wrong_classes: BTreeMap::new(),
            }),
        }
    }
}

/// Download MedQA data from HuggingFace datasets-server API.
/// Returns JSON rows which we parse into MedqaItem structs.
fn download_dataset(config: &yaml_serde::Value) -> Result<Vec<MedqaItem>> {
    let split = config
        .get("split")
        .and_then(|v| v.as_str())
        .unwrap_or("test");
    let steps_filter = config.get("steps");
    let steps: Option<Vec<String>> = match steps_filter {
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

    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("medqa");
    fs::create_dir_all(&cache_dir)?;
    let path = cache_dir.join(format!("{}.json", split));

    if !path.exists() {
        // Use HuggingFace datasets-server API (JSON, no Xet/parquet needed)
        let dataset_name = "GBaker/MedQA-USMLE-4-options";
        let api_url = format!(
            "https://datasets-server.huggingface.co/rows?dataset={}&config=default&split={}",
            dataset_name, split
        );
        println!(
            "  Downloading MedQA {} data from HuggingFace datasets-server API...",
            split
        );

        // Fetch all pages (100 rows per page)
        let mut all_records: Vec<serde_json::Value> = Vec::new();
        let mut offset = 0;
        let page_size = 100;
        loop {
            let url = format!("{}&offset={}&length={}", api_url, offset, page_size);
            let bytes =
                download_with_retry_bytes(&url, 3, 120, "llm-benchmark-runner").map_err(|e| {
                    anyhow::anyhow!("Failed to download MedQA page at offset {}: {}", offset, e)
                })?;

            let response: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|e| anyhow::anyhow!("Failed to parse datasets-server JSON: {}", e))?;

            let rows = response
                .get("rows")
                .and_then(|r| r.as_array())
                .ok_or_else(|| anyhow::anyhow!("Missing 'rows' in datasets-server response"))?;

            if rows.is_empty() {
                break;
            }

            let total = response
                .get("num_rows_total")
                .and_then(|n| n.as_u64())
                .unwrap_or(0);

            println!(
                "    Downloaded {} / {} rows (offset {})",
                offset + rows.len(),
                total,
                offset
            );

            for row in rows {
                if let Some(row_data) = row.get("row") {
                    all_records.push(row_data.clone());
                }
            }

            offset += page_size;
            if offset >= total as usize {
                break;
            }
        }

        let mut items = parse_records(all_records)?;
        if let Some(ref steps_list) = steps {
            items.retain(|item| steps_list.contains(&item.topic));
        }
        let json_str = serde_json::to_string_pretty(&items)?;
        fs::write(&path, &json_str)?;
        Ok(items)
    } else {
        let json_str = fs::read_to_string(&path)?;
        let mut items: Vec<MedqaItem> = serde_json::from_str(&json_str)?;
        if let Some(ref steps_list) = steps {
            items.retain(|item| steps_list.contains(&item.topic));
        }
        Ok(items)
    }
}

fn parse_records(records: Vec<serde_json::Value>) -> Result<Vec<MedqaItem>> {
    let mut items = Vec::new();
    for record in &records {
        let question = record
            .get("question")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if question.is_empty() {
            continue;
        }
        let mut options: Vec<String> = Vec::new();
        if let Some(opts_obj) = record.get("options").and_then(|v| v.as_object()) {
            for letter in &["A", "B", "C", "D"] {
                if let Some(opt) = opts_obj.get(*letter).and_then(|v| v.as_str()) {
                    options.push(opt.trim().to_string());
                }
            }
        }
        if options.is_empty() {
            continue;
        }
        let answer = if let Some(ans_idx) = record
            .get("answer_idx")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
        {
            ans_idx
        } else if let Some(ans_text) = record.get("answer").and_then(|v| v.as_str()) {
            let ans = ans_text.trim();
            match options.iter().position(|opt| opt.trim() == ans) {
                Some(pos) => {
                    let letters = ['A', 'B', 'C', 'D'];
                    if pos < 4 {
                        letters[pos].to_string()
                    } else {
                        ans.to_string()
                    }
                }
                None => ans.to_string(),
            }
        } else {
            continue;
        };
        let topic = record
            .get("meta_info")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .trim()
            .to_string();
        items.push(MedqaItem {
            question,
            options,
            answer,
            topic,
        });
    }
    Ok(items)
}

fn group_by_topic(items: &[MedqaItem]) -> HashMap<String, Vec<&MedqaItem>> {
    let mut groups: HashMap<String, Vec<&MedqaItem>> = HashMap::new();
    for item in items {
        groups.entry(item.topic.clone()).or_default().push(item);
    }
    groups
}

impl Benchmark for MedqaBenchmark {
    fn name(&self) -> &str {
        "medqa"
    }
    fn display_name(&self) -> &'static str {
        "MedQA"
    }
    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Knowledge
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let num_samples: Option<usize> = config
            .get("num_samples")
            .and_then(|v| v.as_f64())
            .map(|v| v as usize);
        let seed = config
            .get("seed")
            .and_then(|v| v.as_f64())
            .map(|v| v as u64)
            .unwrap_or(42);
        let mut all_items = download_dataset(config)?;
        // Shuffle for reproducibility (avoids always testing the same prefix)
        use rand::prelude::SeedableRng;
        use rand::rngs::StdRng;
        use rand::seq::SliceRandom;
        let mut rng = StdRng::seed_from_u64(seed);
        all_items.shuffle(&mut rng);
        let items_to_eval: Vec<MedqaItem> = match num_samples {
            Some(n) if n < all_items.len() => all_items[..n].to_vec(),
            _ => all_items,
        };
        let topics: Vec<String> = group_by_topic(&items_to_eval).keys().cloned().collect();
        println!(
            "Evaluating MedQA: {} total questions across {} topics (seed={}, zero-shot CoT)",
            items_to_eval.len(),
            topics.len(),
            seed
        );
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.items = items_to_eval;
        state.current_idx = 0;
        state.wrong_classes = BTreeMap::new();
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (q, idx) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.current_idx >= state.items.len() {
                return Ok(None);
            }
            let idx = state.current_idx;
            let q = state.items[idx].clone();
            state.current_idx += 1;
            (q, idx)
        };
        let topic = &q.topic;
        let mut prompt = format!(
            "The following are multiple choice questions (with answers) about medicine. Think step by step and then output the answer in the format of \"The answer is (X)\" at the end.\n\nQuestion: {}\nOptions:\n",
            q.question
        );
        for (i, opt) in q.options.iter().enumerate() {
            let letter = char::from(b'A' + i as u8);
            prompt.push_str(&format!("{}: {}\n", letter, opt));
        }
        prompt.push_str("Answer: ");
        let response = tracker.chat_completion(&model.model_name, "", &prompt)?;
        let pred = extract_answer(&response);
        let expected = q.answer.chars().next();
        let is_correct = pred == expected;
        if !is_correct {
            let wrong_class =
                classify_wrong_answer(&response, &q.question, expected.unwrap_or('?'), pred);
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            *state.wrong_classes.entry(wrong_class).or_insert(0) += 1;
        }
        Ok(Some(TaskResult::new(format!("task-{}", idx), is_correct, if is_correct { 1.0 } else { 0.0 }, vec![topic.clone()])
            .with_metadata(Some(serde_json::json!({"question": q.question, "expected": expected.map(|c| c.to_string()), "predicted": pred.map(|c| c.to_string()), "correct": is_correct})))))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let raw = &b.raw;
        use crate::shared::{BreakdownTable, Score, ScoreUnit};
        let (total, correct, _wrong, output_tokens, thinking_tokens) = {
            if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
                let total = per_task.len() as i64;
                let correct = per_task
                    .iter()
                    .filter(|t| t.get("passed").and_then(|v| v.as_bool()).unwrap_or(false))
                    .count() as i64;
                let out: i64 = per_task
                    .iter()
                    .filter_map(|t| t.get("output_tokens").and_then(|v| v.as_i64()))
                    .sum();
                let think: i64 = per_task
                    .iter()
                    .filter_map(|t| t.get("thinking_tokens").and_then(|v| v.as_i64()))
                    .sum();
                (total, correct, total - correct, out, think)
            } else {
                (
                    raw.get("total_tasks").and_then(|v| v.as_i64()).unwrap_or(0),
                    raw.get("passed_tasks")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0),
                    0,
                    raw.get("output_tokens")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0),
                    raw.get("thinking_tokens")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0),
                )
            }
        };
        let accuracy = if total > 0 {
            correct as f64 / total as f64
        } else {
            0.0
        };
        let mut scores = BTreeMap::new();
        scores.insert(
            "accuracy".to_string(),
            Score::float(accuracy * 100.0, ScoreUnit::Percent)
                .primary(true)
                .higher_is_better(true),
        );
        scores.insert(
            "total_questions".to_string(),
            Score::integer(total, ScoreUnit::Count),
        );
        if output_tokens > 0 {
            scores.insert(
                "output_tokens".to_string(),
                Score::integer(output_tokens, ScoreUnit::Tokens),
            );
        }
        if thinking_tokens > 0 {
            scores.insert(
                "thinking_tokens".to_string(),
                Score::integer(thinking_tokens, ScoreUnit::Tokens),
            );
        }
        let mut topic_rows = BTreeMap::new();
        if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
            let mut topic_map: BTreeMap<String, (i64, i64)> = BTreeMap::new();
            for task in per_task {
                if let Some(cats) = task.get("categories").and_then(|v| v.as_array()) {
                    for cat in cats {
                        if let Some(cat_name) = cat.as_str() {
                            let entry = topic_map.entry(cat_name.to_string()).or_insert((0, 0));
                            entry.1 += 1;
                            if task
                                .get("passed")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false)
                            {
                                entry.0 += 1;
                            }
                        }
                    }
                }
            }
            for (topic, (corr, total_t)) in topic_map {
                let acc = if total_t > 0 {
                    corr as f64 / total_t as f64
                } else {
                    0.0
                };
                let mut row_scores = BTreeMap::new();
                row_scores.insert(
                    "accuracy".to_string(),
                    Score::float(acc * 100.0, ScoreUnit::Percent),
                );
                row_scores.insert(
                    "correct".to_string(),
                    Score::integer(corr, ScoreUnit::Count),
                );
                row_scores.insert(
                    "wrong".to_string(),
                    Score::integer(total_t - corr, ScoreUnit::Count),
                );
                topic_rows.insert(topic, row_scores);
            }
        }
        let mut breakdowns = BTreeMap::new();
        if !topic_rows.is_empty() {
            breakdowns.insert(
                "topics".to_string(),
                BreakdownTable {
                    title: "Topic Breakdown".to_string(),
                    rows: topic_rows,
                },
            );
        }
        let error_classification: BTreeMap<WrongAnswerClass, i64> = raw
            .get("error_classification")
            .and_then(|v| v.as_object())
            .map(|obj| {
                obj.iter()
                    .filter_map(|(key, val)| {
                        let class = match key.as_str() {
                            "Wrong Answer Key" => Some(WrongAnswerClass::WrongAnswerKey),
                            "Invalid Answer Key" => Some(WrongAnswerClass::InvalidAnswerKey),
                            "No Answer" => Some(WrongAnswerClass::NoAnswer),
                            "Uncertainty" => Some(WrongAnswerClass::Uncertainty),
                            "Refused" => Some(WrongAnswerClass::Refused),
                            "Looping" => Some(WrongAnswerClass::Looping),
                            "Truncated" => Some(WrongAnswerClass::Truncated),
                            "Off-Topic / Hallucination" => Some(WrongAnswerClass::OffTopic),
                            _ => None,
                        };
                        class.zip(val.as_i64())
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(BenchmarkResult {
            scores,
            breakdowns,
            error_classification,
            artifacts: vec![],
            diagnostics: vec![],
            raw: raw.clone(),
        })
    }
}

static RE_ANSWER_IS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\banswer is\s*\(?([A-D])\)?").unwrap());
static RE_ANSWER_COLON: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[aA]nswer:\s*([A-D])").unwrap());
static RE_LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b([A-D])\b").unwrap());
static RE_SEQUENCE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-D]\b\s*[,;]\s*\b[A-D]\b").unwrap());

fn extract_answer(text: &str) -> Option<char> {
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
        assert_eq!(extract_answer("answer is A; final Answer: B"), Some('A'));
    }
    #[test]
    fn extract_answer_ignores_sequences() {
        let out = extract_answer("The options are A, B, C. choose one");
        assert_eq!(out, Some('C'));
    }
    #[test]
    fn extract_answer_medical_style_response() {
        assert_eq!(
            extract_answer(
                "The patient has a condition affecting the A region. After considering B and C options, the answer is (D)."
            ),
            Some('D')
        );
    }
    #[test]
    fn extract_answer_medical_step_by_step() {
        assert_eq!(
            extract_answer(
                "Step 1: The A cell type is relevant.\nStep 2: Option B is incorrect.\nStep 3: The answer is (B)"
            ),
            Some('B')
        );
    }
    #[test]
    fn parse_records_basic() {
        let records = vec![
            serde_json::json!({"question": "A patient presents with chest pain.", "options": {"A": "MI", "B": "Pneumonia", "C": "GERD", "D": "Anxiety"}, "answer_idx": "A", "meta_info": "step1"}),
        ];
        let items = parse_records(records).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].options.len(), 4);
        assert_eq!(items[0].answer, "A");
        assert_eq!(items[0].topic, "step1");
    }
    #[test]
    fn parse_records_skips_empty_question() {
        let records = vec![
            serde_json::json!({"question": "", "options": {"A": "x", "B": "y", "C": "z", "D": "w"}, "answer_idx": "A", "meta_info": "step1"}),
        ];
        assert_eq!(parse_records(records).unwrap().len(), 0);
    }
    #[test]
    fn topic_breakdown_grouping() {
        let items = vec![
            MedqaItem {
                question: "Q1".into(),
                options: vec!["A".into()],
                answer: "A".into(),
                topic: "step1".into(),
            },
            MedqaItem {
                question: "Q2".into(),
                options: vec!["B".into()],
                answer: "B".into(),
                topic: "step2&3".into(),
            },
            MedqaItem {
                question: "Q3".into(),
                options: vec!["C".into()],
                answer: "C".into(),
                topic: "step1".into(),
            },
        ];
        let groups = group_by_topic(&items);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups.get("step1").unwrap().len(), 2);
        assert_eq!(groups.get("step2&3").unwrap().len(), 1);
    }
}
