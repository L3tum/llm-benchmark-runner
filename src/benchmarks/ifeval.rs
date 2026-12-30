use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_with_retry_bytes;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::{Context, Result};
use serde::Deserialize;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub struct IFEvalBenchmark {
    state: Mutex<IFEvalState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct IFEvalState {
    items: Vec<IFEvalRow>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for IFEvalBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(IFEvalState {
                items: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

const IFEVAL_URL: &str = crate::datasets::IF_EVAL.url;

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
struct IFEvalRow {
    prompt: String,
    #[serde(rename = "instruction_id_list")]
    instruction_ids: Vec<String>,
}

struct InstructionVerifier {
    id: String,
    check_fn: Arc<dyn Fn(&str) -> bool + Send + Sync>,
}

impl Clone for InstructionVerifier {
    fn clone(&self) -> Self {
        Self {
            id: self.id.clone(),
            check_fn: Arc::clone(&self.check_fn),
        }
    }
}

fn load_ifeval_dataset() -> Result<Vec<IFEvalRow>> {
    let cache_dir = dirs::cache_dir()
        .unwrap_or_default()
        .join("llm-benchmark-runner")
        .join("ifeval");
    load_ifeval_data(&cache_dir, IFEVAL_URL)
}

/// Load `IFEval` from the local cache or download it. A corrupt or truncated
/// cache entry (e.g. from an interrupted download) is replaced by a fresh
/// download instead of failing the run.
///
/// Deliberate design: the WHOLE dataset is parsed into memory as
/// `Vec<IFEvalRow>` — no streaming or lazy loading. For large datasets ×
/// many models this is a dominant memory cost of a run; see the README
/// "Memory usage" section and consider splitting across runs.
fn load_ifeval_data(cache_dir: &Path, url: &str) -> Result<Vec<IFEvalRow>> {
    let path = cache_dir.join("ifeval_input_data.jsonl");

    if path.exists() {
        match fs::read_to_string(&path)
            .with_context(|| format!("read cached IFEval {}", path.display()))
            .and_then(|content| {
                parse_ifeval_jsonl(&content)
                    .with_context(|| format!("parse cached IFEval {}", path.display()))
            }) {
            Ok(rows) if !rows.is_empty() => return Ok(rows),
            Ok(_) => eprintln!("  Warning: IFEval cache is empty, redownloading"),
            Err(e) => eprintln!(
                "  Warning: IFEval cache corrupt, redownloading ({}: {})",
                path.display(),
                e
            ),
        }
    }

    fs::create_dir_all(cache_dir)
        .with_context(|| format!("create IFEval cache dir {}", cache_dir.display()))?;
    println!("  Downloading IFEval dataset...");
    let bytes = download_with_retry_bytes(url, 3, 60, "llm-benchmark-runner")
        .with_context(|| format!("download IFEval from {url}"))?;
    let rows = parse_ifeval_jsonl(&String::from_utf8_lossy(&bytes))
        .with_context(|| format!("parse IFEval download from {url}"))?;
    if rows.is_empty() {
        anyhow::bail!("IFEval download contains no rows");
    }
    let tmp_path = path.with_extension(format!("jsonl.tmp.{}", std::process::id()));
    let write_result = (|| -> Result<()> {
        fs::write(&tmp_path, &bytes)?;
        fs::rename(&tmp_path, &path).context("failed to rename IFEval download")?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result?;
    Ok(rows)
}

/// Parse a JSONL document (one JSON object per line) into rows.
fn parse_ifeval_jsonl(content: &str) -> Result<Vec<IFEvalRow>> {
    content
        .lines()
        .map(|line| -> Result<IFEvalRow> { Ok(serde_json::from_str(line)?) })
        .collect()
}

fn create_verifiers(instruction_ids: &[String], prompt: &str) -> Vec<InstructionVerifier> {
    let keyword = extract_keyword_from_prompt(prompt);
    instruction_ids
        .iter()
        .map(|id| {
            create_single_verifier(id, keyword.as_deref()).unwrap_or_else(|| {
                // Keep unknown instructions in the denominator and make them
                // fail explicitly. Silently dropping them could turn a
                // partially supported response into a perfect score.
                InstructionVerifier {
                    id: id.clone(),
                    check_fn: Arc::new(|_| false),
                }
            })
        })
        .collect()
}

fn create_single_verifier(id: &str, keyword: Option<&str>) -> Option<InstructionVerifier> {
    match id {
        // Length constraints
        "word_count_more_than_20" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| word_count(text) > 20),
        }),
        "word_count_more_than_50" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| word_count(text) > 50),
        }),
        "word_count_more_than_100" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| word_count(text) > 100),
        }),
        "word_count_less_than_20" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| word_count(text) <= 20),
        }),
        "word_count_less_than_50" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| word_count(text) <= 50),
        }),
        "word_count_equal_to_20" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| word_count(text) == 20),
        }),

        // Keyword inclusion (keyword extracted from prompt; fallback to "AI")
        "word_count_keyword_3_times" => {
            let kw = keyword.unwrap_or("AI").to_string();
            Some(InstructionVerifier {
                id: id.to_string(),
                check_fn: Arc::new(move |text| keyword_count(text, &kw) >= 3),
            })
        }
        "word_count_keyword_4_times" => {
            let kw = keyword.unwrap_or("AI").to_string();
            Some(InstructionVerifier {
                id: id.to_string(),
                check_fn: Arc::new(move |text| keyword_count(text, &kw) >= 4),
            })
        }
        "word_count_keyword_2_times" => {
            let kw = keyword.unwrap_or("AI").to_string();
            Some(InstructionVerifier {
                id: id.to_string(),
                check_fn: Arc::new(move |text| keyword_count(text, &kw) >= 2),
            })
        }

        // Keyword exclusion
        "word_count_no_word_the" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| !keyword_count(text, "the").gt(&0)),
        }),
        "word_count_no_word_and" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| !keyword_count(text, "and").gt(&0)),
        }),

        // Structural constraints
        "list_3_items" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| contains_numbered_list(text, 3)),
        }),
        "list_2_items" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| contains_numbered_list(text, 2)),
        }),

        // Format constraints
        "write_in_all_caps" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| text_has_case(text, true)),
        }),
        "write_in_lowercase" => Some(InstructionVerifier {
            id: id.to_string(),
            check_fn: Arc::new(|text| text_has_case(text, false)),
        }),

        _ => None,
    }
}

fn word_count(text: &str) -> usize {
    text.split_whitespace().count()
}

fn keyword_count(text: &str, keyword: &str) -> usize {
    use regex::Regex;
    let text_lower = text.to_lowercase();
    let keyword_lower = keyword.to_lowercase();
    let pattern = format!(r"\b{}\b", regex::escape(&keyword_lower));
    let re = match Regex::new(&pattern) {
        Ok(re) => re,
        Err(_) => return 0,
    };
    re.find_iter(&text_lower).count()
}

/// Extract the target keyword from an `IFEval` prompt.
/// Matches patterns like: keyword 'X', word "X", the keyword 'X', the word "X".
fn extract_keyword_from_prompt(prompt: &str) -> Option<String> {
    use regex::Regex;
    let re = Regex::new(r#"(?:the\s+)?(?:keyword|word)\s+['\"]([A-Za-z0-9_-]+)['\"]"#).ok()?;
    re.captures(prompt)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
}

/// Check the actual case of cased characters. Digits and punctuation are
/// ignored, but at least one upper- or lowercase character is required.
fn text_has_case(text: &str, uppercase: bool) -> bool {
    let mut has_cased_character = false;
    for c in text.chars() {
        if c.is_uppercase() {
            has_cased_character = true;
            if !uppercase {
                return false;
            }
        } else if c.is_lowercase() {
            has_cased_character = true;
            if uppercase {
                return false;
            }
        } else if c.is_alphabetic() {
            // Titlecase and other cased Unicode characters need not report
            // either is_uppercase() or is_lowercase(). If their case mappings
            // differ, they are cased characters and cannot satisfy either
            // uniform-case check. Uncased scripts have identical mappings and
            // are ignored just like punctuation.
            let upper: String = c.to_uppercase().collect();
            let lower: String = c.to_lowercase().collect();
            if upper != lower {
                return false;
            }
        }
    }
    has_cased_character
}

/// Return true for a line with a real list marker and item text. Both
/// numbered/lettered markers (`1.`, `2)`, `a.`) and common bullets are
/// accepted; arbitrary prose beginning with a letter is not a list item.
fn is_list_item_line(line: &str) -> bool {
    let line = line.trim_start();

    for marker in ["-", "*", "+"] {
        if let Some(rest) = line.strip_prefix(marker)
            && rest.chars().next().is_some_and(char::is_whitespace)
            && !rest.trim().is_empty()
        {
            return true;
        }
    }

    let Some(marker_end) = line.find(['.', ')']) else {
        return false;
    };
    let marker = &line[..marker_end];
    let after_marker = &line[marker_end + 1..];
    if !after_marker.chars().next().is_some_and(char::is_whitespace) {
        return false;
    }
    let item_text = after_marker.trim();
    if item_text.is_empty() {
        return false;
    }

    (!marker.is_empty() && marker.chars().all(|c| c.is_ascii_digit()))
        || (marker.len() == 1
            && marker
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic()))
}

fn contains_numbered_list(text: &str, count: usize) -> bool {
    text.lines().filter(|line| is_list_item_line(line)).count() >= count
}

impl Benchmark for IFEvalBenchmark {
    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, items, limit)
    }

    fn name(&self) -> &'static str {
        "ifeval"
    }

    fn display_name(&self) -> &'static str {
        "IFEval"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::InstructionFollowing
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

    fn pre_execute(&self, _config: &yaml_serde::Value) -> Result<()> {
        let dataset = load_ifeval_dataset()?;
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.items = dataset;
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
        let (row, idx) = {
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
                let row = state.items[idx].clone();
                state.current_idx += 1;
                break (row, idx);
            }
        };

        let verifiers = create_verifiers(&row.instruction_ids, &row.prompt);

        // Skip if no verifiers implemented
        if verifiers.is_empty() {
            return Ok(Some(
                TaskResult::new(format!("task-{idx}"), false, 0.0, vec![]).with_metadata(Some(
                    serde_json::json!({
                        "skipped": true,
                        "instruction_ids": row.instruction_ids,
                        "reason": "no verifier implemented",
                    }),
                )),
            ));
        }

        let response = tracker.chat_completion(&model.model_name, "", &row.prompt)?;

        let mut followed = 0;
        let mut total = 0;
        let mut instruction_results = Vec::new();

        for verifier in verifiers {
            let passed = (verifier.check_fn)(&response);
            total += 1;
            if passed {
                followed += 1;
            }
            instruction_results.push(serde_json::json!({
                "instruction_id": verifier.id,
                "passed": passed,
            }));
        }

        let all_followed = followed == total;

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                all_followed,
                f64::from(followed) / f64::from(total),
                row.instruction_ids.clone(),
            )
            .with_metadata(Some(serde_json::json!({
                "instruction_followed": followed,
                "instruction_total": total,
                "instruction_results": instruction_results,
                "response_tail": crate::shared::tail_of(&response, 200),
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "IFEval",
            "accuracy",
            Some(("By Instruction", "Accuracy by Instruction Type")),
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::ScoreValue;
    use std::collections::BTreeMap;

    // --- word_count tests ---

    #[test]
    fn word_count_basic() {
        assert_eq!(word_count("hello world"), 2);
        assert_eq!(word_count("one"), 1);
        assert_eq!(word_count(""), 0);
        assert_eq!(word_count("  spaces  between  words  "), 3);
        assert_eq!(word_count("\t\nwhitespace"), 1);
    }

    // --- keyword_count tests ---

    #[test]
    fn keyword_count_basic() {
        assert_eq!(keyword_count("AI is great. AI helps us.", "AI"), 2);
        assert_eq!(keyword_count("no match here", "xyz"), 0);
        assert_eq!(keyword_count("", "test"), 0);
    }

    #[test]
    fn keyword_count_case_insensitive() {
        assert_eq!(keyword_count("ai AI aI Ai", "AI"), 4);
        assert_eq!(keyword_count("the The THE", "the"), 3);
    }

    // --- contains_numbered_list tests ---

    #[test]
    fn contains_numbered_list_numeric() {
        let text = "1. First item\n2. Second item\n3. Third item";
        assert!(contains_numbered_list(text, 3));
        assert!(contains_numbered_list(text, 2));
        assert!(!contains_numbered_list(text, 4));
    }

    #[test]
    fn contains_numbered_list_letter() {
        let text = "a. First item\nb. Second item\nc. Third item";
        assert!(contains_numbered_list(text, 3));
        assert!(!contains_numbered_list(text, 4));
    }

    #[test]
    fn contains_numbered_list_insufficient() {
        let text = "1. Only one item";
        assert!(!contains_numbered_list(text, 2));
        assert!(contains_numbered_list(text, 1));
    }

    #[test]
    fn contains_numbered_list_empty() {
        assert!(!contains_numbered_list("", 1));
        assert!(!contains_numbered_list("no list here", 1));
        assert!(!contains_numbered_list("This is prose, not a list.", 1));
        assert!(!contains_numbered_list("1. \n2. ", 2));
    }

    #[test]
    fn contains_numbered_list_requires_markers_and_item_text() {
        assert!(contains_numbered_list("1) first\n2) second", 2));
        assert!(contains_numbered_list("- first\n* second", 2));
        assert!(!contains_numbered_list("This is prose 1. not a list", 1));
        assert!(!contains_numbered_list("a. \nb. ", 2));
        assert!(!contains_numbered_list(
            "1.2 is a version\n3.4 is another",
            2
        ));
        assert!(!contains_numbered_list("1.First\n2.Second", 2));
    }

    // --- create_single_verifier tests ---

    #[test]
    fn create_single_verifier_word_count_more_than_20() {
        let verifier = create_single_verifier("word_count_more_than_20", None).unwrap();
        let short = "hello world";
        let long = (0..25)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        assert!(!(verifier.check_fn)(short));
        assert!((verifier.check_fn)(&long));
    }

    #[test]
    fn create_single_verifier_word_count_less_than_20() {
        let verifier = create_single_verifier("word_count_less_than_20", None).unwrap();
        let short = "hello world";
        let long = (0..25)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        assert!((verifier.check_fn)(short));
        assert!(!(verifier.check_fn)(&long));
    }

    #[test]
    fn create_single_verifier_word_count_equal_to_20() {
        let verifier = create_single_verifier("word_count_equal_to_20", None).unwrap();
        let exact = (0..20)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let off_by_one = (0..21)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        assert!((verifier.check_fn)(&exact));
        assert!(!(verifier.check_fn)(&off_by_one));
    }

    #[test]
    fn create_single_verifier_keyword_count() {
        let verifier3 = create_single_verifier("word_count_keyword_3_times", Some("AI")).unwrap();
        let text = "AI AI AI";
        assert!((verifier3.check_fn)(text));
        let too_few = "AI AI";
        assert!(!(verifier3.check_fn)(too_few));
    }

    #[test]
    fn create_single_verifier_no_word_the() {
        let verifier = create_single_verifier("word_count_no_word_the", None).unwrap();
        assert!((verifier.check_fn)("please avoid forbidden terms here"));
        assert!(!(verifier.check_fn)("the cat sat"));
    }

    #[test]
    fn create_single_verifier_no_word_and() {
        let verifier = create_single_verifier("word_count_no_word_and", None).unwrap();
        assert!((verifier.check_fn)("or but nor"));
        assert!(!(verifier.check_fn)("cats and dogs"));
    }

    #[test]
    fn create_single_verifier_list_3_items() {
        let verifier = create_single_verifier("list_3_items", None).unwrap();
        let text = "1. apples\n2. bananas\n3. cherries";
        assert!((verifier.check_fn)(text));
        let insufficient = "1. apples\n2. bananas";
        assert!(!(verifier.check_fn)(insufficient));
    }

    #[test]
    fn create_single_verifier_write_in_all_caps() {
        let verifier = create_single_verifier("write_in_all_caps", None).unwrap();
        assert!((verifier.check_fn)("HELLO WORLD TEST"));
        assert!((verifier.check_fn)("HELLO, WORLD! 123"));
        assert!(!(verifier.check_fn)("hello world test"));
        assert!(!(verifier.check_fn)("HELLO WORLD Test"));
        assert!(!(verifier.check_fn)("!!! ??? ### 123"));
        assert!(!(verifier.check_fn)(""));
    }

    #[test]
    fn create_single_verifier_write_in_lowercase() {
        let verifier = create_single_verifier("write_in_lowercase", None).unwrap();
        assert!((verifier.check_fn)("hello world test"));
        assert!((verifier.check_fn)("hello, world! 123"));
        assert!(!(verifier.check_fn)("HELLO WORLD TEST"));
        assert!(!(verifier.check_fn)("hello WORLD"));
        assert!(!(verifier.check_fn)("123 456 789"));
        assert!(!(verifier.check_fn)(""));
    }

    #[test]
    fn create_single_verifier_unknown_returns_none() {
        assert!(create_single_verifier("unknown_instruction", None).is_none());
    }

    // --- parse_ifeval_jsonl tests ---

    #[test]
    fn parse_ifeval_jsonl_valid() {
        let content = r#"{"prompt": "Say hello", "instruction_id_list": ["write_in_lowercase"]}
{"prompt": "List items", "instruction_id_list": ["list_3_items", "word_count_more_than_20"]}"#;
        let rows = parse_ifeval_jsonl(content).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].prompt, "Say hello");
        assert_eq!(
            rows[0].instruction_ids,
            vec!["write_in_lowercase".to_string()]
        );
        assert_eq!(rows[1].instruction_ids.len(), 2);
    }

    #[test]
    fn parse_ifeval_jsonl_empty() {
        let rows = parse_ifeval_jsonl("").unwrap();
        assert!(rows.is_empty());
    }

    #[test]
    fn parse_ifeval_jsonl_invalid_json() {
        let result = parse_ifeval_jsonl("not valid json");
        assert!(result.is_err());
    }

    // --- create_verifiers tests ---

    #[test]
    fn create_verifiers_keeps_unknown_as_failed_instructions() {
        let ids = vec![
            "word_count_more_than_20".to_string(),
            "unknown_instruction".to_string(),
            "write_in_lowercase".to_string(),
        ];
        let verifiers = create_verifiers(&ids, "");
        assert_eq!(verifiers.len(), 3);
        let unknown = verifiers
            .iter()
            .find(|v| v.id == "unknown_instruction")
            .unwrap();
        assert!(!(unknown.check_fn)("any response"));
    }

    #[test]
    fn create_verifiers_empty() {
        let verifiers = create_verifiers(&[], "");
        assert!(verifiers.is_empty());
    }

    // --- to_report_result tests ---

    #[test]
    fn to_report_result_instruction_following() {
        let bench = IFEvalBenchmark::default();
        let br = make_benchmark_result_with_meta(vec![
            serde_json::json!({
                "passed": true,
                "output_tokens": 50,
                "thinking_tokens": 0,
            }),
            serde_json::json!({
                "passed": false,
                "output_tokens": 30,
                "thinking_tokens": 0,
            }),
        ]);
        let result = bench.to_report_result(&br).unwrap();
        // 1/2 = 50% accuracy (task-level pass rate)
        match &result.scores.get("accuracy").unwrap().value {
            ScoreValue::Float(f) => assert!((f - 50.0).abs() < 0.01),
            _ => panic!("expected float"),
        }
        assert_eq!(
            result.scores.get("total").unwrap().value,
            ScoreValue::Integer(2)
        );
        assert_eq!(
            result.scores.get("correct").unwrap().value,
            ScoreValue::Integer(1)
        );
    }

    #[test]
    fn to_report_result_with_skipped() {
        let bench = IFEvalBenchmark::default();
        let br = make_benchmark_result_with_meta(vec![
            serde_json::json!({
                "skipped": true,
                "instruction_ids": ["unknown_1", "unknown_2"],
            }),
            serde_json::json!({
                "passed": true,
                "output_tokens": 20,
                "thinking_tokens": 0,
            }),
        ]);
        let result = bench.to_report_result(&br).unwrap();
        // 2 tasks total, 1 passed (skipped task counts as not passed)
        assert_eq!(
            result.scores.get("total").unwrap().value,
            ScoreValue::Integer(2)
        );
        assert_eq!(
            result.scores.get("correct").unwrap().value,
            ScoreValue::Integer(1)
        );
        // Diagnostic mentions the accuracy summary
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.message.contains("correct out of"))
        );
    }

    #[test]
    fn benchmark_trait_methods() {
        let bench = IFEvalBenchmark::default();
        assert_eq!(bench.name(), "ifeval");
        assert_eq!(bench.display_name(), "IFEval");
        assert_eq!(bench.category(), BenchmarkCategory::InstructionFollowing);
    }

    // --- corrupt-cache robustness (H6) ---

    #[test]
    fn corrupt_cache_triggers_redownload_ifeval() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        fs::write(
            cache_dir.join("ifeval_input_data.jsonl"),
            b"truncated \x01\x02 junk",
        )
        .unwrap();

        let mut server = mockito::Server::new();
        let mock = server
            .mock("GET", "/ifeval_input_data.jsonl")
            .with_status(200)
            .with_body("{not jsonl at all")
            .create();
        let url = format!("{}/ifeval_input_data.jsonl", server.url());

        // Must not panic: corrupt cache falls through to the download path;
        // the fake body is not JSONL, so the error surfaces instead.
        let err = load_ifeval_data(&cache_dir, &url).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("IFEval"),
            "error should name the dataset: {msg}"
        );
        mock.assert(); // proves the download was attempted (redownload path)
    }

    #[test]
    fn empty_cache_is_replaced_by_a_valid_download() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        let path = cache_dir.join("ifeval_input_data.jsonl");
        fs::write(&path, "").unwrap();
        let row =
            "{\"prompt\":\"write words\",\"instruction_id_list\":[\"word_count_more_than_20\"]}\n";
        let mut server = mockito::Server::new();
        let mock = server
            .mock("GET", "/ifeval_input_data.jsonl")
            .with_status(200)
            .with_body(row)
            .create();
        let loaded = load_ifeval_data(
            &cache_dir,
            &format!("{}/ifeval_input_data.jsonl", server.url()),
        )
        .unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(fs::read_to_string(path).unwrap(), row);
        mock.assert();
    }

    #[test]
    fn valid_cache_is_loaded_without_download_ifeval() {
        let tmp = tempfile::tempdir().unwrap();
        let cache_dir = tmp.path().to_path_buf();
        fs::write(
            cache_dir.join("ifeval_input_data.jsonl"),
            "{\"prompt\": \"write 20 words\", \"instruction_id_list\": [\"word_count_more_than_20\"]}\n",
        )
        .unwrap();

        let loaded = load_ifeval_data(&cache_dir, "https://example.invalid/unused").unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].instruction_ids, vec!["word_count_more_than_20"]);
    }

    // Helpers

    fn make_benchmark_result_with_meta(tasks: Vec<serde_json::Value>) -> BenchmarkResult {
        BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "per_task": tasks,
            }),
        }
    }
}
