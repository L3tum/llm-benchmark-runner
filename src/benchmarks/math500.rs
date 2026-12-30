use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_with_retry_bytes;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use regex::Regex;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::PathBuf;
use std::sync::LazyLock;
use std::sync::Mutex;

/// Single MATH-500 problem.
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct Math500Item {
    pub problem: String,
    pub answer: String,
    pub subject: String,
}

pub struct Math500Benchmark {
    state: Mutex<Math500State>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Math500State {
    items: Vec<Math500Item>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for Math500Benchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(Math500State {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

fn group_by_subject(items: Vec<Math500Item>) -> HashMap<String, Vec<Math500Item>> {
    let mut groups: HashMap<String, Vec<Math500Item>> = HashMap::new();
    for item in items {
        let subject = item.subject.clone();
        groups.entry(subject).or_default().push(item);
    }
    groups
}

impl Benchmark for Math500Benchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "math500"
    }

    fn display_name(&self) -> &'static str {
        "MATH-500"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Math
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

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.items.len())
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

        let data_path = self.download_dataset()?;
        let content = fs::read_to_string(&data_path)?;
        // MATH-500 is shipped as JSONL (one object per line).
        let all_items: Vec<Math500Item> = content
            .lines()
            .map(serde_json::from_str::<Math500Item>)
            .collect::<Result<Vec<_>, _>>()?;
        let all_data = group_by_subject(all_items);

        let subjects_to_eval: Vec<String> = if let Some(subj) = &subjects {
            let mut result = Vec::new();
            for s in subj {
                if all_data.contains_key(s) {
                    result.push(s.clone());
                } else {
                    eprintln!(
                        "  WARNING: MATH-500 subject '{}' not found. Available: {:?}",
                        s,
                        all_data.keys()
                    );
                }
            }
            result
        } else {
            let mut subjects = all_data.keys().cloned().collect::<Vec<_>>();
            subjects.sort();
            subjects
        };

        // Flatten subjects into a single list
        let mut items = Vec::new();
        for subject in &subjects_to_eval {
            if let Some(questions) = all_data.get(subject) {
                let questions = match num_samples {
                    Some(n) if questions.len() > n as usize => questions[..n as usize].to_vec(),
                    _ => questions.clone(),
                };
                items.extend(questions);
            }
        }

        println!(
            "Evaluating MATH-500: {} total problems (zero-shot CoT)",
            items.len()
        );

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

        let prompt = format!(
            "You are a math competition solver. Solve the following problem step by step. The answer should be put in the format of \"\\\\boxed{{answer}}\" at the end.\n\n{}\nPlease reason step by step, and put your final answer within \\\\boxed{{}}.",
            q.problem
        );

        let response = tracker.chat_completion(&model.model_name, "", &prompt)?;
        let extracted_answer = extract_int_answer(&response);
        let is_correct = extracted_answer
            .as_deref()
            .is_some_and(|e| normalize_answer(e) == normalize_answer(&q.answer));

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![q.subject.clone()],
            )
            .with_metadata(Some(serde_json::json!({
                "expected": q.answer,
                "extracted": extracted_answer.unwrap_or_default(),
                "correct": is_correct,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let raw = &b.raw;
        use crate::shared::{BreakdownTable, Score, ScoreUnit};

        let scores = crate::shared::to_report_scores_from_result(b, "pass_rate", "accuracy", true);

        // Subject breakdown from per_task
        let mut subject_rows = BTreeMap::new();
        if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
            let mut cat_map: BTreeMap<String, (i64, i64)> = BTreeMap::new();
            for task in per_task {
                if let Some(cats) = task.get("categories").and_then(|v| v.as_array()) {
                    for cat in cats {
                        if let Some(cat_name) = cat.as_str() {
                            let entry = cat_map.entry(cat_name.to_string()).or_insert((0, 0));
                            entry.1 += 1;
                            if task
                                .get("passed")
                                .and_then(serde_json::Value::as_bool)
                                .unwrap_or(false)
                            {
                                entry.0 += 1;
                            }
                        }
                    }
                }
            }
            for (subject, (corr, total)) in cat_map {
                let acc = if total > 0 {
                    corr as f64 / total as f64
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
                    Score::integer(total - corr, ScoreUnit::Count),
                );
                subject_rows.insert(subject, row_scores);
            }
        }

        // Also try legacy format
        if subject_rows.is_empty()
            && let Some(subjects) = raw.get("results_by_subject").and_then(|v| v.as_object())
        {
            for (subject, data) in subjects {
                if let Some(obj) = data.as_object() {
                    let acc = obj
                        .get("acc")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0);
                    let correct = obj
                        .get("corr")
                        .and_then(serde_json::Value::as_i64)
                        .unwrap_or(0);
                    let wrong = obj
                        .get("wrong")
                        .and_then(serde_json::Value::as_i64)
                        .unwrap_or(0);
                    let mut row_scores = BTreeMap::new();
                    row_scores.insert(
                        "accuracy".to_string(),
                        Score::float(acc, ScoreUnit::Percent),
                    );
                    row_scores.insert(
                        "correct".to_string(),
                        Score::integer(correct, ScoreUnit::Count),
                    );
                    row_scores.insert("wrong".to_string(), Score::integer(wrong, ScoreUnit::Count));
                    subject_rows.insert(subject.clone(), row_scores);
                }
            }
        }

        let mut breakdowns = BTreeMap::new();
        if !subject_rows.is_empty() {
            breakdowns.insert(
                "subjects".to_string(),
                BreakdownTable {
                    title: "Subject Breakdown".to_string(),
                    rows: subject_rows,
                },
            );
        }

        Ok(BenchmarkResult {
            scores,
            breakdowns,
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: raw.clone(),
        })
    }
}

impl Math500Benchmark {
    pub fn download_dataset(&self) -> Result<PathBuf> {
        let cache_dir = dirs::cache_dir()
            .unwrap_or_default()
            .join("llm-benchmark-runner")
            .join("math500");
        fs::create_dir_all(&cache_dir)?;
        let path = cache_dir.join("MATH-500.jsonl");
        if path.exists() {
            return Ok(path);
        }

        // Download from HuggingFaceH4/MATH-500 (JSONL)
        let url = crate::datasets::MATH500.url;
        println!("  Downloading MATH-500 data...");
        let bytes = download_with_retry_bytes(url, 3, 60, "llm-benchmark-runner")?;
        fs::write(&path, bytes)?;
        Ok(path)
    }
}

static RE_BOXED: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\boxed\{(-?\d[\d,]*(?:/\d+)?)\}").unwrap());

/// Normalize an answer string for comparison: drop thousands separators and
/// surrounding whitespace so `\boxed{1,024}` matches a dataset answer of `1024`.
fn normalize_answer(s: &str) -> String {
    s.replace(',', "").trim().to_string()
}

/// Extract a numeric answer from boxed notation like `\boxed{123}`, `\boxed{-5}`,
/// `\boxed{1,024}` or `\boxed{-1/2}`. Returns the last boxed expression found.
fn extract_int_answer(text: &str) -> Option<String> {
    RE_BOXED
        .captures_iter(text)
        .last()
        .and_then(|caps| caps.get(1))
        .map(|m| m.as_str().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_boxed_integer() {
        assert_eq!(extract_int_answer(r"\boxed{123}"), Some("123".to_string()));
        assert_eq!(
            extract_int_answer("= \\boxed{042}"),
            Some("042".to_string())
        );
    }

    #[test]
    fn uses_last_boxed_answer() {
        assert_eq!(
            extract_int_answer(r"\boxed{1} then \boxed{99}"),
            Some("99".to_string())
        );
    }

    #[test]
    fn no_boxed_answer_returns_none() {
        assert_eq!(extract_int_answer("no answer"), None);
    }

    #[test]
    fn extracts_negative_comma_and_fraction_boxed() {
        // Regression: the old `\\boxed\\{(\\d+)\\}` regex only matched pure
        // digits, so a correct negative answer like `\\boxed{-5}` was scored
        // wrong, as were comma-grouped and fractional answers.
        assert_eq!(extract_int_answer(r"\boxed{-5}"), Some("-5".to_string()));
        assert_eq!(
            extract_int_answer(r"\boxed{1,024}"),
            Some("1,024".to_string())
        );
        assert_eq!(
            extract_int_answer(r"\boxed{-1/2}"),
            Some("-1/2".to_string())
        );
        // Plain non-negative integers still extract identically.
        assert_eq!(extract_int_answer(r"\boxed{123}"), Some("123".to_string()));
    }

    #[test]
    fn normalize_answer_strips_commas_and_whitespace() {
        assert_eq!(normalize_answer("1,024"), "1024");
        assert_eq!(normalize_answer(" -5 "), "-5");
        assert_eq!(normalize_answer("1024"), "1024");
    }
}
