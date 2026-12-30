use crate::benchmarks::Benchmark;
use crate::benchmarks::{Difficulty, TranslationState};
use crate::config::Model;
use crate::reports::translation_benchmark::fuzzy_match;
use crate::shared::build_accuracy_report;
use crate::shared::{
    BenchmarkCategory, BenchmarkResult, BreakdownTable, Score, ScoreUnit, TaskResult,
};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use rand::prelude::SeedableRng;
use rand::seq::SliceRandom;
use std::sync::{Mutex, OnceLock};

/// The model is given a primer (examples) and must translate fictional sentences to English.
/// Three difficulty levels with independent scoring: Easy, Medium, Hard.
pub struct FictionalLanguageBenchmark {
    state: Mutex<TranslationState<FictionalInstance>>,
}

#[derive(Clone)]
struct FictionalInstance {
    difficulty: Difficulty,
    /// Vocabulary: `fictional_word` -> English word
    vocabulary: Vec<(String, String)>,
    /// Grammar rules shown in the prompt (may be partial at higher difficulties)
    grammar_rules: String,
    /// Primer examples: (fictional sentence, English translation)
    primer: Vec<(String, String)>,
    /// Test questions: (fictional sentence, expected English translation)
    tests: Vec<(String, String)>,
}

impl<'de> serde::Deserialize<'de> for FictionalInstance {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(serde::Deserialize)]
        struct Raw {
            difficulty: String,
            vocabulary: Vec<(String, String)>,
            grammar_rules: String,
            primer: Vec<(String, String)>,
            tests: Vec<(String, String)>,
        }
        let raw = Raw::deserialize(deserializer)?;
        let difficulty = match raw.difficulty.as_str() {
            "Easy" => Difficulty::Easy,
            "Medium" => Difficulty::Medium,
            "Hard" => Difficulty::Hard,
            other => {
                return Err(serde::de::Error::unknown_variant(
                    other,
                    &["Easy", "Medium", "Hard"],
                ));
            }
        };
        Ok(FictionalInstance {
            difficulty,
            vocabulary: raw.vocabulary,
            grammar_rules: raw.grammar_rules,
            primer: raw.primer,
            tests: raw.tests,
        })
    }
}

impl Default for FictionalLanguageBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(TranslationState::default()),
        }
    }
}

/// Load fictional language instances from embedded JSON fixtures.
/// Uses `include_str!` for compile-time embedding — no runtime I/O.
fn generate_instances() -> &'static Vec<FictionalInstance> {
    static INSTANCES: OnceLock<Vec<FictionalInstance>> = OnceLock::new();
    INSTANCES.get_or_init(|| {
        let raw = include_str!("data/fictional_language_instances.json");
        serde_json::from_str(raw)
            .expect("embedded fictional_language_instances.json must be valid JSON")
    })
}

/// Read the fractional per-instance score, with fallbacks for older result
/// files that only contain passed flags or correct/total metadata.
fn fractional_task_score(task: &serde_json::Value) -> f64 {
    let valid_fraction = |value: f64| value.is_finite() && (0.0..=1.0).contains(&value);
    if let Some(score) = task.get("score").and_then(serde_json::Value::as_f64)
        && valid_fraction(score)
    {
        return score;
    }
    if let Some(metadata) = task.get("metadata") {
        let correct = metadata.get("correct").and_then(serde_json::Value::as_f64);
        let total = metadata.get("total").and_then(serde_json::Value::as_f64);
        if let (Some(correct), Some(total)) = (correct, total)
            && total > 0.0
            && correct >= 0.0
            && correct <= total
        {
            let fraction = correct / total;
            if valid_fraction(fraction) {
                return fraction;
            }
        }
    }
    if task
        .get("passed")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
    {
        1.0
    } else {
        0.0
    }
}

/// Aggregate instance-level fractions for both the overall score and each
/// difficulty. The generic accuracy helper intentionally uses `passed`, which
/// would discard partial translation credit.
fn aggregate_fractional_scores(
    per_task: &[serde_json::Value],
) -> (f64, std::collections::BTreeMap<String, (f64, usize, usize)>) {
    let mut total_score = 0.0;
    // score sum, instance count, fully passed count
    let mut difficulty_scores: std::collections::BTreeMap<String, (f64, usize, usize)> =
        std::collections::BTreeMap::new();

    for task in per_task {
        let score = fractional_task_score(task);
        total_score += score;
        let difficulty = task
            .get("categories")
            .and_then(|v| v.as_array())
            .and_then(|categories| categories.first())
            .and_then(|v| v.as_str())
            .or_else(|| {
                task.get("metadata")
                    .and_then(|v| v.get("difficulty"))
                    .and_then(|v| v.as_str())
            })
            .unwrap_or("unknown")
            .to_string();
        let passed = task
            .get("passed")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false)
            || score == 1.0;
        let entry = difficulty_scores.entry(difficulty).or_insert((0.0, 0, 0));
        entry.0 += score;
        entry.1 += 1;
        if passed {
            entry.2 += 1;
        }
    }

    let overall = if per_task.is_empty() {
        0.0
    } else {
        total_score / per_task.len() as f64
    };
    (overall, difficulty_scores)
}

impl Benchmark for FictionalLanguageBenchmark {
    fn name(&self) -> &'static str {
        "fictional_language"
    }

    fn display_name(&self) -> &'static str {
        "Fictional Language Translation"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Reasoning
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.instances.len())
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
                id.strip_prefix("test-")
                    .and_then(|n| n.parse::<usize>().ok())
                    .is_some_and(|n| n < state.instances.len())
            })
            .count();
        state.completed_ids = ids.clone();
        matched
    }

    fn max_parallel(&self) -> usize {
        usize::MAX
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let num_samples = crate::config::extract_usize(config, "num_samples");
        let seed = config.get("seed").and_then(yaml_serde::Value::as_u64);

        let mut rng = seed.map(rand::rngs::StdRng::seed_from_u64);

        let mut instances = generate_instances().clone();

        if let Some(n) = num_samples {
            instances.truncate(n);
        }

        if let Some(ref mut r) = rng {
            instances.shuffle(r);
        }

        println!(
            "Fictional Language: {} instances (seed={})",
            instances.len(),
            seed.map_or("none".to_string(), |s| s.to_string())
        );

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.instances = instances;
        state.current_idx = 0;
        state.completed_ids.clear();
        drop(state);

        Ok(())
    }

    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, instances, limit)
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (instance, idx) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if state.current_idx >= state.instances.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("test-{idx}")) {
                    state.current_idx += 1;
                    continue;
                }
                let instance = state.instances[idx].clone();
                state.current_idx += 1;
                break (instance, idx);
            }
        };

        let system_prompt = "You are a translation expert. Given examples of a fictional language, translate new sentences to English.";

        // Build prompt from vocabulary, grammar rules, and primer
        let mut prompt = String::new();

        prompt.push_str("Here is a fictional language with the following vocabulary:\n");
        for (word, translation) in &instance.vocabulary {
            prompt.push_str(&format!("  {word} -> {translation}\n"));
        }

        prompt.push_str("\nGrammar rules:\n");
        prompt.push_str(&instance.grammar_rules);

        prompt.push_str("\nExamples:\n");
        for (fictional, english) in &instance.primer {
            prompt.push_str(&format!("  '{fictional}' -> '{english}'\n"));
        }

        prompt.push_str("\nNow translate the following sentences:\n");
        let test_prompts: Vec<&str> = instance.tests.iter().map(|t| t.0.as_str()).collect();
        prompt.push_str(&format!("  {}\n", test_prompts.join("\n  ")));
        prompt.push_str("Provide your translations in order, one per line.");

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        // Evaluate responses against expected translations
        let responses: Vec<&str> = response.lines().collect();
        let total = instance.tests.len();
        let mut correct = 0;

        for (i, (_test, expected)) in instance.tests.iter().enumerate() {
            if let Some(response) = responses.get(i)
                && fuzzy_match(response.trim(), expected)
            {
                correct += 1;
            }
        }

        let score = if total > 0 {
            f64::from(correct) / total as f64
        } else {
            0.0
        };

        Ok(Some(
            TaskResult::new(
                format!("test-{idx}"),
                score == 1.0,
                score,
                vec![instance.difficulty.label().to_string()],
            )
            .with_metadata(Some(serde_json::json!({
                "difficulty": instance.difficulty.label(),
                "correct": correct,
                "total": total,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let mut result = build_accuracy_report(
            b,
            "Fictional Language Translation",
            "accuracy",
            Some(("By Difficulty", "Accuracy by Difficulty Level")),
            None,
        )?;

        let Some(per_task) = b.raw.get("per_task").and_then(|v| v.as_array()) else {
            return Ok(result);
        };
        if per_task.is_empty() {
            return Ok(result);
        }

        let (overall, difficulty_stats) = aggregate_fractional_scores(per_task);
        let overall_percent = overall * 100.0;
        result.scores.insert(
            "accuracy".to_string(),
            Score::float(overall_percent, ScoreUnit::Percent)
                .primary(true)
                .higher_is_better(true),
        );
        let passed = difficulty_stats
            .values()
            .map(|stats| stats.2)
            .sum::<usize>();

        // Rebuild difficulty rows from fractional stats. This also handles
        // legacy results that stored difficulty only in metadata.
        let mut table = result
            .breakdowns
            .remove("By Difficulty")
            .unwrap_or_else(|| BreakdownTable {
                title: "Accuracy by Difficulty Level".to_string(),
                rows: Default::default(),
            });
        table
            .rows
            .retain(|difficulty, _| difficulty_stats.contains_key(difficulty));
        for (difficulty, (score_sum, count, fully_passed)) in &difficulty_stats {
            let mean = if *count > 0 {
                *score_sum / *count as f64
            } else {
                0.0
            };
            let percent = mean * 100.0;
            let mut row = table.rows.remove(difficulty).unwrap_or_default();
            row.insert(
                "accuracy".to_string(),
                Score::float(percent, ScoreUnit::Percent).display(format!("{percent:.1}%")),
            );
            row.insert(
                "instances".to_string(),
                Score::integer(*count as i64, ScoreUnit::Count)
                    .display(format!("{fully_passed}/{count}")),
            );
            table.rows.insert(difficulty.clone(), row);
        }
        result.breakdowns.insert("By Difficulty".to_string(), table);

        if let Some(raw) = result.raw.as_object_mut() {
            raw.insert("fractional_score".to_string(), serde_json::json!(overall));
            raw.insert("pass_rate".to_string(), serde_json::json!(overall));
        }
        if let Some(diagnostic) = result.diagnostics.first_mut() {
            diagnostic.message = format!(
                "Fictional Language Translation: mean fractional accuracy {:.1}% ({} fully passed out of {})",
                overall_percent,
                passed,
                per_task.len()
            );
        }
        Ok(result)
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
    fn easy_6_vocabulary_consistent() {
        let instances = generate_instances();
        // Easy 6: Colors and objects — vocabulary must match primer expectations
        let easy_6 = instances
            .iter()
            .enumerate()
            .find(|(_, i)| {
                i.difficulty == Difficulty::Easy && i.tests.iter().any(|t| t.1 == "green car")
            })
            .expect("Easy 6 (colors) instance should exist");
        // "blu" should map to "blue" (not "red")
        assert!(
            easy_6
                .1
                .vocabulary
                .iter()
                .any(|(k, v)| *k == "blu" && *v == "blue"),
            "blu should map to blue"
        );
        // "red" should map to "red" (not "blue")
        assert!(
            easy_6
                .1
                .vocabulary
                .iter()
                .any(|(k, v)| *k == "red" && *v == "red"),
            "red should map to red"
        );
    }

    #[test]
    fn easy_3_arithmetic_correct() {
        let instances = generate_instances();
        // Easy 3: Number words — arithmetic must be correct
        let easy_3 = instances
            .iter()
            .find(|i| {
                i.difficulty == Difficulty::Easy && i.vocabulary.iter().any(|(k, _)| *k == "uno")
            })
            .expect("Easy 3 (numbers) instance should exist");
        // "two plus two equals four" is correct; "two plus two equals three" is wrong
        assert!(
            easy_3
                .primer
                .iter()
                .all(|(_, eng)| eng != "two plus two equals three"),
            "No false arithmetic in primer"
        );
        assert!(
            easy_3
                .primer
                .iter()
                .any(|(_, eng)| eng == "two plus two equals four"),
            "two plus two equals four should be in primer"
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
            assert!(
                !instance.primer.is_empty(),
                "Instance {} has no primer examples",
                instance.difficulty.label()
            );
        }
    }

    #[test]
    fn medium_instances_have_partial_vocabulary() {
        let medium: Vec<_> = generate_instances()
            .iter()
            .filter(|i| i.difficulty == Difficulty::Medium)
            .cloned()
            .collect();
        for inst in &medium {
            assert!(
                !inst.vocabulary.is_empty(),
                "Medium instance should have some vocabulary"
            );
        }
    }

    #[test]
    fn hard_instances_have_sparse_grammar() {
        let hard: Vec<_> = generate_instances()
            .iter()
            .filter(|i| i.difficulty == Difficulty::Hard)
            .cloned()
            .collect();
        for inst in &hard {
            assert!(
                !inst.grammar_rules.is_empty(),
                "Hard instance should have grammar rules (may be sparse)"
            );
        }
    }

    #[test]
    fn report_aggregates_fractional_scores_not_only_passes() {
        use crate::shared::ScoreValue;

        let tasks = vec![
            TaskResult::new("test-0", false, 0.5, vec!["easy".to_string()]),
            TaskResult::new("test-1", true, 1.0, vec!["hard".to_string()]),
            TaskResult::new("test-2", false, 0.25, vec!["easy".to_string()]),
        ];
        let input = BenchmarkResult::from_task_results(tasks);
        let report = FictionalLanguageBenchmark::default()
            .to_report_result(&input)
            .unwrap();

        match &report.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(value) => assert!((value - (58.333_333)).abs() < 0.001),
            other => panic!("expected fractional accuracy, got {other:?}"),
        }
        let easy = report.breakdowns["By Difficulty"].rows["easy"]
            .get("accuracy")
            .unwrap();
        match &easy.value {
            ScoreValue::Float(value) => assert!((value - 37.5).abs() < 0.001),
            other => panic!("expected fractional easy score, got {other:?}"),
        }
        let hard = report.breakdowns["By Difficulty"].rows["hard"]
            .get("accuracy")
            .unwrap();
        assert_eq!(&hard.value, &ScoreValue::Float(100.0));
    }

    #[test]
    fn fractional_score_falls_back_to_metadata() {
        let task = serde_json::json!({
            "passed": false,
            "metadata": {"correct": 1, "total": 4}
        });
        assert_eq!(fractional_task_score(&task), 0.25);
    }

    #[test]
    fn report_uses_metadata_only_difficulty() {
        let tasks = vec![
            TaskResult::new("test-0", false, 0.5, vec![])
                .with_metadata(Some(serde_json::json!({"difficulty": "easy"}))),
        ];
        let input = BenchmarkResult::from_task_results(tasks);
        let report = FictionalLanguageBenchmark::default()
            .to_report_result(&input)
            .unwrap();
        let rows = &report.breakdowns["By Difficulty"].rows;
        assert!(rows.contains_key("easy"));
        assert!(!rows.contains_key("unknown"));
        match &rows["easy"]["accuracy"].value {
            crate::shared::ScoreValue::Float(value) => {
                assert!((value - 50.0).abs() < 0.001);
            }
            other => panic!("expected fractional accuracy, got {other:?}"),
        }
    }

    #[test]
    fn metadata_only_full_pass_is_counted_as_passed() {
        let mut input = BenchmarkResult::from_task_results(vec![
            TaskResult::new("test-0", true, 1.0, vec![]).with_metadata(Some(serde_json::json!({
                "difficulty": "easy",
                "correct": 4,
                "total": 4
            }))),
        ]);
        let per_task = input.raw["per_task"].as_array_mut().unwrap();
        let task = per_task[0].as_object_mut().unwrap();
        task.remove("score");
        task.remove("passed");

        let report = FictionalLanguageBenchmark::default()
            .to_report_result(&input)
            .unwrap();
        assert_eq!(
            report.breakdowns["By Difficulty"].rows["easy"]["instances"]
                .display
                .as_deref(),
            Some("1/1")
        );
    }

    #[test]
    fn invalid_fractional_scores_do_not_exceed_unit_interval() {
        assert_eq!(
            fractional_task_score(&serde_json::json!({"score": 2.0, "passed": false})),
            0.0
        );
        assert_eq!(
            fractional_task_score(&serde_json::json!({"score": -0.5, "passed": false})),
            0.0
        );
        assert_eq!(
            fractional_task_score(&serde_json::json!({
                "passed": false,
                "metadata": {"correct": 5, "total": 2}
            })),
            0.0
        );
    }
}
