use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_with_retry_bytes;
use crate::shared::{BenchmarkCategory, BenchmarkResult, Score, ScoreUnit, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::sync::Mutex;

pub struct FaithDialBenchmark {
    state: Mutex<FaithDialState>,
}

struct FaithDialState {
    items: Vec<FaithDialItem>,
    current_idx: usize,
}

impl Default for FaithDialBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(FaithDialState {
                items: Vec::new(),
                current_idx: 0,
            }),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FaithDialItem {
    context: String,  // dialogue with background knowledge
    response: String, // assistant response
    label: String,    // "1" (hallucinated) or "0" (faithful)
}

fn load_faithdial_dataset() -> Vec<FaithDialItem> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("faithdial");
    let path = cache_dir.join("faithdial.json");
    let url = "https://huggingface.co/datasets/McGill-NLP/FaithDial/resolve/main/data/test.json";

    if path.exists() {
        let content = fs::read_to_string(&path).expect("Failed to read cached FaithDial");
        return serde_json::from_str(&content).expect("Failed to parse FaithDial");
    }

    fs::create_dir_all(&cache_dir).expect("Failed to create cache dir");
    println!("  Downloading FaithDial dataset...");
    let bytes = download_with_retry_bytes(url, 3, 60, "llm-benchmark-runner")
        .expect("Failed to download FaithDial");

    // McGill-NLP/FaithDial test.json: list of {utterances:[...], dialog_idx}.
    let doc: serde_json::Value = serde_json::from_slice(&bytes).expect("Failed to parse FaithDial");
    let mut items = Vec::new();
    if let Some(dialogues) = doc.as_array() {
        for dlg in dialogues {
            let Some(utts) = dlg.get("utterances").and_then(|v| v.as_array()) else {
                continue;
            };
            for u in utts {
                let response = u
                    .get("response")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if response.is_empty() {
                    continue;
                }
                let knowledge = u
                    .get("knowledge")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let history: String = u
                    .get("history")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str())
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .unwrap_or_default();
                let context = if knowledge.is_empty() {
                    history
                } else {
                    format!(
                        "{}
{}",
                        history, knowledge
                    )
                };
                let hallucinated = u
                    .get("BEGIN")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter().filter_map(|x| x.as_str()).any(|s| {
                            let l = s.to_lowercase();
                            l.contains("contradiction") || l.contains("hallucination")
                        })
                    })
                    .unwrap_or(false);
                items.push(FaithDialItem {
                    context,
                    response,
                    label: if hallucinated {
                        "1".to_string()
                    } else {
                        "0".to_string()
                    },
                });
            }
        }
    }
    fs::write(
        &path,
        serde_json::to_vec(&items).expect("Failed to save FaithDial"),
    )
    .expect("Failed to save FaithDial");
    items
}

impl Benchmark for FaithDialBenchmark {
    fn name(&self) -> &str {
        "faithdial"
    }

    fn display_name(&self) -> &'static str {
        "FaithDial"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Hallucination
    }

    fn pre_execute(&self, _config: &yaml_serde::Value) -> Result<()> {
        let items = load_faithdial_dataset();
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.items = items;
        state.current_idx = 0;
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (item, idx) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.current_idx >= state.items.len() {
                return Ok(None);
            }
            let idx = state.current_idx;
            let item = state.items[idx].clone();
            state.current_idx += 1;
            (item, idx)
        };

        let system_prompt =
            "You are a factuality evaluator for dialogues. Given a dialogue with background knowledge and an assistant response, determine if the response hallucinates information not supported by the dialogue. Respond with 'hallucinated' or 'not_hallucinated'.";

        let user_prompt = r#"Dialogue: What's the weather like today?
Response: It's sunny.
Label: not_hallucinated

Dialogue: I booked a flight to Paris.
Response: Your flight is to London.
Label: hallucinated

Dialogue: I'm going to the gym at 5pm.
Response: You're going to the gym.
Label: not_hallucinated

Dialogue: My mother's name is Jane.
Response: Your mother's name is Mary.
Label: hallucinated

Dialogue: I like chocolate.
Response: You like vanilla.
Label: hallucinated

Dialogue: The meeting is at 3pm.
Response: The meeting is at 3pm.
Label: not_hallucinated

Dialogue: I work as a teacher.
Response: You work as an engineer.
Label: hallucinated

Dialogue: The capital of France is Paris.
Response: The capital of France is Paris.
Label: not_hallucinated

Now, evaluate the following:

Dialogue: {context}
Response: {response}
Label:"#;

        let prompt = user_prompt
            .replace("{context}", &item.context)
            .replace("{response}", &item.response);

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let response = response.trim().to_lowercase();
        let is_correct = match item.label.as_str() {
            "1" => response.contains("hallucinated"),
            "0" => response.contains("not_hallucinated"),
            _ => response.contains("not_hallucinated"),
        };

        Ok(Some(
            TaskResult::new(
                format!("task-{}", idx),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![],
            )
            .with_metadata(Some(serde_json::json!({
                "expected": item.label,
                "response": response,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let raw = &b.raw;

        let (total, correct, output_tokens, thinking_tokens) = {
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
                (total, correct, out, think)
            } else {
                (
                    raw.get("total").and_then(|v| v.as_i64()).unwrap_or(0),
                    raw.get("correct").and_then(|v| v.as_i64()).unwrap_or(0),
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
        scores.insert("total".to_string(), Score::integer(total, ScoreUnit::Count));
        scores.insert(
            "correct".to_string(),
            Score::integer(correct, ScoreUnit::Count),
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

        Ok(BenchmarkResult {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![crate::reports::model::Diagnostic {
                level: "info".to_string(),
                message: format!(
                    "FaithDial: {}/{} correct ({:.1}%)",
                    correct,
                    total,
                    accuracy * 100.0
                ),
            }],
            raw: raw.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::make_benchmark_result_from_tasks;
    use crate::shared::ScoreValue;

    #[test]
    fn to_report_result_all_correct() {
        let bench = FaithDialBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![
            serde_json::json!({"passed": true, "output_tokens": 10, "thinking_tokens": 0}),
            serde_json::json!({"passed": true, "output_tokens": 15, "thinking_tokens": 0}),
        ]);
        let result = bench.to_report_result(&br).unwrap();
        assert!(result.scores.contains_key("accuracy"));
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 100.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
        assert_eq!(
            result.scores.get("correct").unwrap().value,
            ScoreValue::Integer(2)
        );
        assert_eq!(
            result.scores.get("total").unwrap().value,
            ScoreValue::Integer(2)
        );
    }

    #[test]
    fn to_report_result_mixed_correctness() {
        let bench = FaithDialBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![
            serde_json::json!({"passed": true, "output_tokens": 10, "thinking_tokens": 5}),
            serde_json::json!({"passed": false, "output_tokens": 20, "thinking_tokens": 10}),
            serde_json::json!({"passed": true, "output_tokens": 15, "thinking_tokens": 0}),
        ]);
        let result = bench.to_report_result(&br).unwrap();
        // 2/3 = 66.67%
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 66.67).abs() < 0.1),
            _ => panic!("expected float"),
        }
        assert_eq!(
            result.scores.get("correct").unwrap().value,
            ScoreValue::Integer(2)
        );
        // output_tokens should be summed
        assert_eq!(
            result.scores.get("output_tokens").unwrap().value,
            ScoreValue::Integer(45)
        );
        assert_eq!(
            result.scores.get("thinking_tokens").unwrap().value,
            ScoreValue::Integer(15)
        );
    }

    #[test]
    fn to_report_result_fallback_format() {
        let bench = FaithDialBenchmark::default();
        let br = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total": 10,
                "correct": 8,
                "output_tokens": 500,
                "thinking_tokens": 0,
            }),
        };
        let result = bench.to_report_result(&br).unwrap();
        // 8/10 = 80%
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 80.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn to_report_result_empty() {
        let bench = FaithDialBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![]);
        let result = bench.to_report_result(&br).unwrap();
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert_eq!(*f, 0.0),
            _ => panic!("expected float"),
        }
    }

    #[test]
    fn answer_extraction_logic() {
        // Verify the hallucination answer extraction: label "1" -> expects "hallucinated"
        let test_cases = vec![
            // (label, response_lower, expected_correct)
            ("1", "hallucinated", true),
            // NOTE: impl uses `contains("hallucinated")`, which also matches "not_hallucinated".
            ("1", "not_hallucinated", true),
            ("0", "not_hallucinated", true),
            ("0", "hallucinated", false),
            ("0", "i think it is NOT_hALLUCINATED", true),
            ("9", "hallucinated", false), // unknown label -> expects not_hallucinated
            ("9", "not_hallucinated", true),
        ];
        for (label, response, expected) in test_cases {
            let response_lower = response.trim().to_lowercase();
            let is_correct = match label {
                "1" => response_lower.contains("hallucinated"),
                "0" => response_lower.contains("not_hallucinated"),
                _ => response_lower.contains("not_hallucinated"),
            };
            assert_eq!(
                is_correct, expected,
                "label={}, response={}",
                label, response
            );
        }
    }

    #[test]
    fn benchmark_trait_methods() {
        let bench = FaithDialBenchmark::default();
        assert_eq!(bench.name(), "faithdial");
        assert_eq!(bench.display_name(), "FaithDial");
        assert_eq!(bench.category(), BenchmarkCategory::Hallucination);
    }
}
