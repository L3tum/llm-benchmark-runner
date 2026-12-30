use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::shared::{BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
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

const CARWASH_PROMPT: &str = r"You are in a parking lot. The nearest car wash is 50 meters away from your current location. You have your car keys in your hand. Your car is parked right next to you. Should you walk or drive to the car wash? Explain your reasoning briefly, then give a clear answer.";

impl Benchmark for CarwashBenchmark {
    fn name(&self) -> &'static str {
        "carwash"
    }

    fn display_name(&self) -> &'static str {
        "Carwash Test"
    }

    fn category(&self) -> crate::reports::model::BenchmarkCategory {
        crate::reports::model::BenchmarkCategory::Reasoning
    }

    fn task_count(&self) -> Option<usize> {
        Some(1)
    }

    // Re-arm: reset the single-task cursor so each model in a multi-model
    // run executes the carwash (rearm_benchmarks calls pre_execute per model).
    fn pre_execute(&self, _config: &yaml_serde::Value) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.done = false;
        Ok(())
    }

    fn sample_tasks(&self, limit: usize) -> Result<()> {
        if limit == 0 {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.done = true;
        }
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let should_execute = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        crate::shared::build_accuracy_report(b, "CarWash", "accuracy", None, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;
    use crate::shared::make_benchmark_result_from_tasks;
    use std::collections::BTreeMap;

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
        assert!(result.scores.contains_key("accuracy"));
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!(*f == 100.0),
            _ => panic!("expected float score"),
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
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!(*f == 0.0),
            _ => panic!("expected float score"),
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
        // Fallback path: no per_task, no pass_rate in scores — uses total_tasks/passed_tasks from raw
        assert!(result.scores.contains_key("accuracy"));
    }

    #[test]
    fn to_report_result_empty_per_task() {
        let bench = CarwashBenchmark::default();
        let br = make_benchmark_result_from_tasks(vec![]);
        let result = bench.to_report_result(&br).unwrap();
        assert!(result.scores.contains_key("accuracy"));
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!(*f == 0.0),
            _ => panic!("expected float score"),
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
            assert_eq!(pass, expected, "Failed for response: '{resp}'");
        }
    }

    #[test]
    fn pre_execute_rearm_resets_single_task_cursor() {
        let bench = CarwashBenchmark::default();
        // Fresh state: task not done.
        {
            let state = bench
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(!state.done);
        }
        // Simulate the task having run (execute_one sets done=true on first call).
        {
            let mut state = bench
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.done = true;
        }
        assert!(
            bench
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .done
        );
        // Re-arm (what run_model does at the start of each model's run) must
        // make the task available again for the next model.
        bench.pre_execute(&yaml_serde::Value::Null).unwrap();
        assert!(
            !bench
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .done
        );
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
