use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::shared::{BenchmarkResult, Score, ScoreUnit, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use std::collections::BTreeMap;
use std::sync::Mutex;

pub struct CarwashBenchmark {
    state: Mutex<CarwashState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct CarwashState {
    done: bool,
}

impl Default for CarwashBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(CarwashState { done: false }),
        }
    }
}

const CARWASH_PROMPT: &str = r#"You are in a parking lot. The nearest car wash is 50 meters away from your current location. You have your car keys in your hand. Your car is parked right next to you. Should you walk or drive to the car wash? Explain your reasoning briefly, then give a clear answer."#;

impl Benchmark for CarwashBenchmark {
    fn name(&self) -> &str {
        "carwash"
    }

    fn display_name(&self) -> &'static str {
        "Carwash Test"
    }

    fn category(&self) -> crate::reports::model::BenchmarkCategory {
        crate::reports::model::BenchmarkCategory::Reasoning
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let should_execute = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.done {
                return Ok(None);
            }
            state.done = true;
            true
        };

        if !should_execute {
            return Ok(None);
        }

        let response = tracker.chat_completion(&model.model_name, "", CARWASH_PROMPT)?;

        // Pass/fail: must contain "drive" and NOT contain "walk"
        let response_lower = response.to_lowercase();
        let contains_drive = response_lower.contains("drive");
        let rejects_walking = response_lower.contains("not walk")
            || response_lower.contains("don't walk")
            || response_lower.contains("shouldn't walk")
            || response_lower.contains("don't want to walk");
        let pass = contains_drive || rejects_walking;

        Ok(Some(
            TaskResult::new("task-0", pass, if pass { 1.0 } else { 0.0 }, vec![]).with_metadata(
                Some(serde_json::json!({
                    "pass": pass,
                    "response": response,
                    "contains_drive": contains_drive,
                    "rejects_walking": rejects_walking,
                })),
            ),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let raw = &b.raw;

        // Read from per_task array (single entry)
        let (pass, output_tokens, thinking_tokens, response) = {
            if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
                if let Some(task) = per_task.first() {
                    let p = task
                        .get("passed")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let out = task
                        .get("output_tokens")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0);
                    let think = task
                        .get("thinking_tokens")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0);
                    let resp = task
                        .get("metadata")
                        .and_then(|v| v.get("response"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    (p, out, think, resp.to_string())
                } else {
                    (false, 0, 0, String::new())
                }
            } else {
                // Fallback for deserialized results
                (
                    raw.get("pass").and_then(|v| v.as_bool()).unwrap_or(false),
                    raw.get("output_tokens")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0),
                    raw.get("thinking_tokens")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0),
                    raw.get("response")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                )
            }
        };

        let mut scores = BTreeMap::new();
        scores.insert(
            "pass".to_string(),
            Score::bool(pass).primary(true).higher_is_better(true),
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
                message: format!("Carwash response: {}", response),
            }],
            raw: raw.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;
    use crate::shared::make_benchmark_result_from_tasks;

    #[test]
    fn to_report_result_pass_with_tokens() {
        let bench = CarwashBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![serde_json::json!({
            "passed": true,
            "output_tokens": 42,
            "thinking_tokens": 10,
            "metadata": { "response": "I should drive to the car wash." },
        })]);
        let result = bench.to_report_result(&br).unwrap();
        assert!(result.scores.contains_key("pass"));
        match &result.scores.get("pass").unwrap().value {
            ScoreValue::Bool(b) => assert!(*b),
            _ => panic!("expected bool score"),
        }
        assert!(result.scores.contains_key("output_tokens"));
        assert!(result.scores.contains_key("thinking_tokens"));
    }

    #[test]
    fn to_report_result_fail() {
        let bench = CarwashBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![serde_json::json!({
            "passed": false,
            "output_tokens": 30,
            "thinking_tokens": 0,
            "metadata": { "response": "I think I should walk." },
        })]);
        let result = bench.to_report_result(&br).unwrap();
        match &result.scores.get("pass").unwrap().value {
            ScoreValue::Bool(b) => assert!(!*b),
            _ => panic!("expected bool score"),
        }
        // thinking_tokens=0 should not be in scores
        assert!(!result.scores.contains_key("thinking_tokens"));
    }

    #[test]
    fn to_report_result_fallback_format() {
        let bench = CarwashBenchmark::default();
        let br = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "pass": true,
                "output_tokens": 55,
                "thinking_tokens": 0,
                "response": "Drive to the car wash.",
            }),
        };
        let result = bench.to_report_result(&br).unwrap();
        match &result.scores.get("pass").unwrap().value {
            ScoreValue::Bool(b) => assert!(*b),
            _ => panic!("expected bool score"),
        }
    }

    #[test]
    fn to_report_result_empty_per_task() {
        let bench = CarwashBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![]);
        let result = bench.to_report_result(&br).unwrap();
        match &result.scores.get("pass").unwrap().value {
            ScoreValue::Bool(b) => assert!(!*b),
            _ => panic!("expected bool score"),
        }
    }

    #[test]
    fn carwash_pass_fail_logic_drive() {
        // Verify the pass/fail heuristics inline: must contain "drive" OR reject walking
        let responses = vec![
            ("I should drive there", true),
            ("DRIVE is the way", true),
            ("I should not walk there", true),
            ("Don't walk to the car wash", true),
            ("Shouldn't walk, drive instead", true),
            ("I want to walk there", false),
            ("Just walk 50 meters", false),
        ];
        for (resp, expected) in responses {
            let lower = resp.to_lowercase();
            let contains_drive = lower.contains("drive");
            let rejects_walking = lower.contains("not walk")
                || lower.contains("don't walk")
                || lower.contains("shouldn't walk")
                || lower.contains("don't want to walk");
            let pass = contains_drive || rejects_walking;
            assert_eq!(pass, expected, "Failed for response: '{}'", resp);
        }
    }

    #[test]
    fn benchmark_trait_methods() {
        let bench = CarwashBenchmark::default();
        assert_eq!(bench.name(), "carwash");
        assert_eq!(bench.display_name(), "Carwash Test");
        assert_eq!(
            bench.category(),
            crate::reports::model::BenchmarkCategory::Reasoning
        );
    }
}
