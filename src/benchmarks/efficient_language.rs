use crate::benchmarks::Benchmark;
use crate::benchmarks::{Difficulty, TranslationState};
use crate::config::Model;
use crate::shared::build_accuracy_report;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use rand::prelude::SeedableRng;
use rand::seq::SliceRandom;
use std::sync::{Mutex, OnceLock};

/// Efficient Language Translation benchmark.
/// The model is given a symbol dictionary and encoded sentences, then must decode to English.
/// Three difficulty levels with independent scoring: Easy, Medium, Hard.
pub struct EfficientLanguageBenchmark {
    state: Mutex<TranslationState<EfficientInstance>>,
}

#[derive(Clone)]
struct EfficientInstance {
    difficulty: Difficulty,
    /// Full symbol dictionary: symbol -> English meaning
    full_dictionary: Vec<(String, String)>,
    /// Dictionary shown to the model (may be partial at higher difficulties)
    shown_dictionary: Vec<(String, String)>,
    /// Encoded sentences with expected English translations
    tests: Vec<(String, String)>,
}

impl<'de> serde::Deserialize<'de> for EfficientInstance {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct Raw {
            difficulty: String,
            full_dictionary: Vec<(String, String)>,
            shown_dictionary: Vec<(String, String)>,
            tests: Vec<(String, String)>,
        }
        let raw = Raw::deserialize(deserializer)?;
        let difficulty = match raw.difficulty.as_str() {
            "Easy" => Difficulty::Easy,
            "Medium" => Difficulty::Medium,
            "Hard" => Difficulty::Hard,
            other => panic!("unknown difficulty: {other}"),
        };
        Ok(EfficientInstance {
            difficulty,
            full_dictionary: raw.full_dictionary,
            shown_dictionary: raw.shown_dictionary,
            tests: raw.tests,
        })
    }
}

impl Default for EfficientLanguageBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(TranslationState::default()),
        }
    }
}

/// Load efficient language instances from embedded JSON fixtures.
/// Uses `include_str!` for compile-time embedding — no runtime I/O.
fn generate_instances() -> &'static Vec<EfficientInstance> {
    static INSTANCES: OnceLock<Vec<EfficientInstance>> = OnceLock::new();
    INSTANCES.get_or_init(|| {
        let raw = include_str!("data/efficient_language_instances.json");
        serde_json::from_str(raw)
            .expect("embedded efficient_language_instances.json must be valid JSON")
    })
}

impl Benchmark for EfficientLanguageBenchmark {
    fn name(&self) -> &'static str {
        "efficient_language"
    }

    fn display_name(&self) -> &'static str {
        "Efficient Language Translation"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Reasoning
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(
            state
                .instances
                .iter()
                .map(|instance| instance.tests.len())
                .sum::<usize>(),
        )
    }

    fn max_parallel(&self) -> usize {
        usize::MAX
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
                let Some(rest) = id.strip_prefix("task-") else {
                    return false;
                };
                let Some((i_s, t_s)) = rest.rsplit_once('-') else {
                    return false;
                };
                let Ok(i) = i_s.parse::<usize>() else {
                    return false;
                };
                let Ok(t) = t_s.parse::<usize>() else {
                    return false;
                };
                state
                    .instances
                    .get(i)
                    .is_some_and(|inst| t < inst.tests.len())
            })
            .count();
        state.completed_ids = ids.clone();
        matched
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let num_samples = crate::config::extract_usize(config, "num_samples");
        let seed = config.get("seed").and_then(yaml_serde::Value::as_u64);

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut instances = generate_instances().clone();

        // Shuffle with optional seed for reproducibility
        // A fixed default keeps the armed order stable across models and
        // checkpoint re-arms; an explicit seed can still customize it.
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed.unwrap_or(42));
        instances.shuffle(&mut rng);

        if let Some(n) = num_samples
            && n < instances.len()
        {
            instances.truncate(n);
        }
        state.instances = instances;
        state.current_idx = 0;
        state.test_idx = 0;
        state.completed_ids.clear();
        drop(state);

        Ok(())
    }

    fn sample_tasks(&self, limit: usize) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if limit == 0 {
            state.instances.clear();
        } else {
            let mut remaining = limit;
            let mut retained_instances = 0;
            for instance in &mut state.instances {
                if remaining == 0 {
                    break;
                }
                let tests_len = instance.tests.len();
                if tests_len <= remaining {
                    remaining -= tests_len;
                } else {
                    instance.tests.truncate(remaining);
                    remaining = 0;
                }
                retained_instances += 1;
                if remaining == 0 {
                    break;
                }
            }
            state.instances.truncate(retained_instances);
        }

        state.current_idx = 0;
        state.test_idx = 0;
        state.completed_ids.clear();
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        // Get the next (instance, test) pair, advancing past multi-test instances
        let Some((instance, test, task_id)) = ({
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            'outer: loop {
                if state.current_idx >= state.instances.len() {
                    break 'outer None;
                }
                let idx = state.current_idx;
                let tests_len = state.instances[idx].tests.len();
                if state.test_idx < tests_len {
                    let tid = state.test_idx;
                    if state.completed_ids.contains(&format!("task-{idx}-{tid}")) {
                        state.test_idx += 1;
                        if state.test_idx >= tests_len {
                            state.current_idx += 1;
                            state.test_idx = 0;
                        }
                        continue 'outer;
                    }
                    let instance = state.instances[idx].clone();
                    let test = instance.tests[tid].clone();
                    // Advance state after cloning all data we need
                    state.test_idx += 1;
                    if state.test_idx >= tests_len {
                        state.current_idx += 1;
                        state.test_idx = 0;
                    }
                    break 'outer Some((instance, test, format!("task-{idx}-{tid}")));
                }
                state.current_idx += 1;
                state.test_idx = 0;
            }
        }) else {
            return Ok(None);
        };

        // Build the prompt
        let mut prompt = String::from(
            "You will be given a shorthand symbol dictionary and an encoded sentence. \
             Decode the encoded sentence to plain English by substituting each symbol with its meaning.\n\n",
        );

        // Add the shown dictionary (may be partial)
        prompt.push_str("### Symbol Dictionary\n");
        for (symbol, meaning) in &instance.shown_dictionary {
            prompt.push_str(&format!("  '{symbol}' → '{meaning}'\n"));
        }

        // If dictionary is partial, note that
        if instance.shown_dictionary.len() < instance.full_dictionary.len() {
            prompt.push_str(
                "\nNote: The dictionary above is partial. Some symbols may not be defined.\n\
                 Use context and your best understanding to decode the sentence.\n",
            );
        }

        // Add the test
        prompt.push_str("\n### Decode this encoded sentence to English:\n");
        prompt.push_str(&format!("  '{}'", test.0));
        prompt.push_str("\n\nYour decoded English (no quotes):\n");

        let response = tracker.chat_completion(&model.model_name, "", &prompt)?;
        let trimmed = response.trim();

        // Evaluate: check if the response contains the expected translation
        let pass = crate::reports::translation_benchmark::fuzzy_match(trimmed, &test.1);

        let difficulty = instance.difficulty.label();

        Ok(Some(
            TaskResult::new(
                task_id,
                pass,
                if pass { 1.0 } else { 0.0 },
                vec![difficulty.to_string()],
            )
            .with_metadata(Some(serde_json::json!({
                "difficulty": difficulty,
                "test_input": test.0,
                "expected": test.1,
                "response": trimmed,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        build_accuracy_report(
            b,
            "Efficient Language Translation",
            "accuracy",
            Some(("By Difficulty", "Accuracy by Difficulty Level")),
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_expected_instance_count() {
        let instances = generate_instances();
        assert_eq!(instances.len(), 30);
        assert_eq!(
            instances
                .iter()
                .filter(|i| i.difficulty == Difficulty::Easy)
                .count(),
            10
        );
        assert_eq!(
            instances
                .iter()
                .filter(|i| i.difficulty == Difficulty::Medium)
                .count(),
            10
        );
        assert_eq!(
            instances
                .iter()
                .filter(|i| i.difficulty == Difficulty::Hard)
                .count(),
            10
        );
    }

    #[test]
    fn each_instance_has_tests() {
        let instances = generate_instances();
        for instance in instances {
            assert!(
                !instance.tests.is_empty(),
                "Instance {} has no tests",
                instance.difficulty.label()
            );
        }
    }

    #[test]
    fn easy_instances_have_full_dictionary() {
        let instances = generate_instances();
        for instance in instances {
            if instance.difficulty == Difficulty::Easy {
                assert_eq!(
                    instance.shown_dictionary.len(),
                    instance.full_dictionary.len(),
                    "Easy instance should show full dictionary"
                );
            }
        }
    }

    #[test]
    fn sample_tasks_truncates_nested_tests_in_execution_order() {
        let make_benchmark = || {
            let bench = EfficientLanguageBenchmark::default();
            let mut state = bench
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.instances = (0..3)
                .map(|instance_idx| EfficientInstance {
                    difficulty: Difficulty::Easy,
                    full_dictionary: vec![],
                    shown_dictionary: vec![],
                    tests: (0..2)
                        .map(|test_idx| {
                            (
                                format!("{instance_idx}-{test_idx}"),
                                format!("expected-{instance_idx}-{test_idx}"),
                            )
                        })
                        .collect(),
                })
                .collect();
            state.current_idx = 2;
            state.test_idx = 1;
            state.completed_ids.insert("task-0-0".to_string());
            drop(state);
            bench
        };

        for (limit, expected) in [
            (0, vec![]),
            (1, vec![1]),
            (2, vec![2]),
            (3, vec![2, 1]),
            (4, vec![2, 2]),
            (5, vec![2, 2, 1]),
            (6, vec![2, 2, 2]),
            (usize::MAX, vec![2, 2, 2]),
        ] {
            let bench = make_benchmark();
            bench.sample_tasks(limit).unwrap();
            let state = bench
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let actual: Vec<usize> = state
                .instances
                .iter()
                .map(|instance| instance.tests.len())
                .collect();
            assert_eq!(actual, expected, "limit {limit}");
            assert_eq!(state.current_idx, 0);
            assert_eq!(state.test_idx, 0);
            assert!(state.completed_ids.is_empty());
        }
    }

    #[test]
    fn hard_instances_have_sparse_dictionary() {
        let instances = generate_instances();
        for instance in instances {
            if instance.difficulty == Difficulty::Hard {
                assert!(
                    instance.shown_dictionary.len() < instance.full_dictionary.len(),
                    "Hard instance should show fewer symbols than the full dictionary"
                );
            }
        }
    }
}
