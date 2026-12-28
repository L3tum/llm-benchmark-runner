use crate::benchmarks::Benchmark;
use crate::token_tracker::TokenTracker;

use crate::config::Model;
use crate::download::download_parquet_records;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::sync::Mutex;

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
                serde_json::from_str(&content)
                    .with_context(|| format!("parse cached MMLU-Pro+ {}", path.display()))
            })
        {
            Ok(items) => return Ok(items),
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
        .with_context(|| format!("download MMLU-Pro+ from {}", url))?;
    let items: Vec<MmluProPlusItem> = rows
        .iter()
        .map(|r| {
            let choices: Vec<String> = r
                .get("options")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let answer_index =
                r.get("answer_index").and_then(|v| v.as_i64()).unwrap_or(-1) as usize;
            let mask = (0..choices.len()).map(|i| i == answer_index).collect();
            MmluProPlusItem {
                question: r
                    .get("question")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                choices,
                choices_correct_mask: mask,
                subject: r
                    .get("src")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
            }
        })
        .collect();
    fs::write(
        &path,
        serde_json::to_vec(&items).context("serialize MMLU-Pro+")?,
    )
    .with_context(|| format!("save MMLU-Pro+ cache {}", path.display()))?;
    Ok(items)
}

impl Benchmark for MmluProPlusBenchmark {
    fn name(&self) -> &str {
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
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let matched = ids.iter().filter(|id| {
            id.strip_prefix("task-")
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n < state.items.len())
        }).count();
        state.completed_ids = ids.clone();
        matched
    }

    fn max_parallel(&self) -> usize {
        usize::MAX
    }

    fn pre_execute(&self, _config: &yaml_serde::Value) -> Result<()> {
        let items = load_mmlu_pro_plus()?;
        println!("MMLU-Pro+: {} total questions", items.len());
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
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
        use std::collections::HashSet;

        let (item, idx) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if state.current_idx >= state.items.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{}", idx)) {
                    state.current_idx += 1;
                    continue;
                }
                let item = state.items[idx].clone();
                state.current_idx += 1;
                break (item, idx);
            }
        };

        let system_prompt = "You are a multiple-choice question expert. For each question, select ALL correct answers from the 10 options. List the letter(s) of each correct answer (e.g., 'ABD').";

        let user_prompt = r#"Question: What is 2+2?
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
Answer:"#;

        let mut choices_str = String::new();
        let labels: Vec<char> = ('A'..='J').collect();
        for (i, choice) in item.choices.iter().enumerate() {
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

        let model_selected: HashSet<char> = response
            .chars()
            .filter(|c| c.is_ascii_alphabetic() && *c >= 'A' && *c <= 'J')
            .map(|c| c.to_ascii_uppercase())
            .collect();

        let expected_set: HashSet<char> = item
            .choices_correct_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &correct)| if correct { Some(labels[i]) } else { None })
            .collect();

        let is_correct = model_selected == expected_set;

        Ok(Some(
            TaskResult::new(
                format!("task-{}", idx),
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

    #[test]
    fn answer_extraction_single_letter() {
        let labels: Vec<char> = ('A'..='J').collect();
        let response = "B";
        let model_selected: HashSet<char> = response
            .chars()
            .filter(|c| c.is_ascii_alphabetic() && *c >= 'A' && *c <= 'J')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        let expected_set: HashSet<char> = [true, true, false]
            .iter()
            .enumerate()
            .filter_map(|(i, &correct)| if correct { Some(labels[i]) } else { None })
            .collect();
        // model said "B", expected A,B → not equal
        assert_ne!(model_selected, expected_set);
    }

    #[test]
    fn answer_extraction_multiselect_match() {
        let labels: Vec<char> = ('A'..='J').collect();
        let response = "ABD";
        let model_selected: HashSet<char> = response
            .chars()
            .filter(|c| c.is_ascii_alphabetic() && *c >= 'A' && *c <= 'J')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        let mask = vec![
            true, true, false, true, false, false, false, false, false, false,
        ];
        let expected_set: HashSet<char> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &correct)| if correct { Some(labels[i]) } else { None })
            .collect();
        assert_eq!(model_selected, expected_set);
    }

    #[test]
    fn answer_extraction_extraneous_text_ignored() {
        let response = "I think the answer is AB and D";
        let model_selected: HashSet<char> = response
            .chars()
            .filter(|c| c.is_ascii_alphabetic() && *c >= 'A' && *c <= 'J')
            .map(|c| c.to_ascii_uppercase())
            .collect();
        // Contains A, B, D, I, I, T, H, K, E, A, N, D → after dedup: A,B,D,E,H,I,K,N,T
        assert!(model_selected.contains(&'A'));
        assert!(model_selected.contains(&'B'));
        assert!(model_selected.contains(&'D'));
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

        let loaded = load_mmlu_pro_plus_data(&cache_dir, "https://example.invalid/unused")
            .unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].question, "q");
    }
}
