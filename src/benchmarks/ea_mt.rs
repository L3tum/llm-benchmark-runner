use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_with_retry_bytes;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::Deserialize;
use std::fs;
use std::sync::Mutex;

pub struct EAMTBenchmark {
    state: Mutex<EAMTState>,
}

struct EAMTState {
    items: Vec<EAItem>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for EAMTBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(EAMTState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct EAItem {
    sentence_id: String,
    source_language: String,
    target_language: String,
    sentence: String, // source sentence
    target: String,   // reference translation
}

/// Raw schema of the current EA-MT per-language JSONL files.
#[derive(Debug, Deserialize)]
struct RawEAItem {
    id: String,
    #[serde(rename = "source_locale")]
    source_language: String,
    #[serde(rename = "target_locale")]
    target_language: String,
    source: String,
    targets: Vec<RawTarget>,
}

#[derive(Debug, Deserialize)]
struct RawTarget {
    translation: String,
}

impl From<RawEAItem> for EAItem {
    fn from(r: RawEAItem) -> Self {
        let target = r
            .targets
            .first()
            .map(|t| t.translation.clone())
            .unwrap_or_default();
        EAItem {
            sentence_id: r.id,
            source_language: r.source_language,
            target_language: r.target_language,
            sentence: r.source,
            target,
        }
    }
}

/// EA-MT test languages available in the `HuggingFace` repo (data/test/<locale>.jsonl).
const EA_MT_TEST_LOCALES: &[&str] = &[
    "ar_AE", "de_DE", "es_ES", "fr_FR", "it_IT", "ja_JP", "ko_KR", "th_TH", "tr_TR", "zh_TW",
];

fn load_eamt_dataset() -> Vec<EAItem> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("ea_mt");
    fs::create_dir_all(&cache_dir).expect("Failed to create cache dir");

    let mut items = Vec::new();
    for locale in EA_MT_TEST_LOCALES {
        let path = cache_dir.join(format!("test-{locale}.jsonl"));
        if !path.exists() {
            println!("  Downloading EA-MT test ({locale})...");
            let url = crate::datasets::EA_MT_URL_TEMPLATE.replace("{0}", locale);
            let bytes = download_with_retry_bytes(&url, 3, 60, "llm-benchmark-runner")
                .expect("Failed to download EA-MT");
            fs::write(&path, &bytes).expect("Failed to save EA-MT");
        }
        let content = fs::read_to_string(&path).expect("Failed to read cached EA-MT");
        for line in content.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let raw: RawEAItem = serde_json::from_str(line).expect("Failed to parse EA-MT line");
            items.push(EAItem::from(raw));
        }
    }
    items
}

impl Benchmark for EAMTBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "ea_mt"
    }

    fn display_name(&self) -> &'static str {
        "EA-MT (Entity-Aware Machine Translation)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Translation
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

    fn pre_execute(&self, _config: &yaml_serde::Value) -> Result<()> {
        let items = load_eamt_dataset();
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.items = items;
        state.current_idx = 0;
        state.completed_ids.clear();
        Ok(())
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.items.len())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (item, idx) = {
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
                let item = state.items[idx].clone();
                state.current_idx += 1;
                break (item, idx);
            }
        };

        let system_prompt = "You are a translation expert. Translate the given sentence into the target language. Pay special attention to named entities — translate them correctly if appropriate.";

        let user_prompt = "Translate from {source_language} to {target_language}:\n\nSource: {sentence}\nTranslation:";
        let prompt = user_prompt
            .replace("{source_language}", &item.source_language)
            .replace("{target_language}", &item.target_language)
            .replace("{sentence}", &item.sentence);

        let response = tracker.chat_completion(&model.model_name, system_prompt, &prompt)?;

        let response = response.trim().to_lowercase();
        let reference = item.target.trim().to_lowercase();
        let is_correct = response == reference;

        let lang_pair = format!("{}-{}", item.source_language, item.target_language);
        let categories = vec![lang_pair];

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                categories,
            )
            .with_metadata(Some(serde_json::json!({
                "sentence_id": item.sentence_id,
                "reference": item.target,
                "response": response,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "EA-MT",
            "accuracy",
            Some(("By Pair", "Accuracy by Pair")),
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;
    use std::collections::BTreeMap;

    #[test]
    fn raw_to_ea_item_single_target() {
        let raw = RawEAItem {
            id: "123".into(),
            source_language: "en".into(),
            target_language: "zh".into(),
            source: "Hello world".into(),
            targets: vec![RawTarget {
                translation: "你好世界".into(),
            }],
        };
        let item: EAItem = EAItem::from(raw);
        assert_eq!(item.sentence_id, "123");
        assert_eq!(item.target, "你好世界");
        assert_eq!(item.source_language, "en");
        assert_eq!(item.target_language, "zh");
        assert_eq!(item.sentence, "Hello world");
    }

    #[test]
    fn raw_to_ea_item_multiple_targets_uses_first() {
        let raw = RawEAItem {
            id: "456".into(),
            source_language: "en".into(),
            target_language: "fr".into(),
            source: "Test".into(),
            targets: vec![
                RawTarget {
                    translation: "premier".into(),
                },
                RawTarget {
                    translation: "second".into(),
                },
            ],
        };
        let item: EAItem = EAItem::from(raw);
        // target should be the first translation
        assert_eq!(item.target, "premier");
    }

    #[test]
    fn raw_to_ea_item_empty_targets_defaults() {
        let raw = RawEAItem {
            id: "789".into(),
            source_language: "en".into(),
            target_language: "de".into(),
            source: "Empty".into(),
            targets: vec![],
        };
        let item: EAItem = EAItem::from(raw);
        assert_eq!(item.target, "");
    }

    #[test]
    fn to_report_result_with_language_pair_breakdown() {
        let bench = EAMTBenchmark::default();
        let raw = serde_json::json!({
            "per_task": [
                {"passed": true, "categories": ["en-zh"], "output_tokens": 10},
                {"passed": false, "categories": ["en-zh"]},
                {"passed": true, "categories": ["en-fr"], "output_tokens": 20},
                {"passed": true, "categories": ["en-fr"]},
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
        // Overall accuracy = 3/4 = 75%
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 75.0).abs() < 0.1),
            _ => panic!("expected float"),
        }
        // Should have breakdowns
        assert!(!result.breakdowns.is_empty());
        assert!(result.breakdowns.contains_key("By Pair"));
    }

    #[test]
    fn to_report_result_empty() {
        let bench = EAMTBenchmark::default();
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
}
