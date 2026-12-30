//! Shared types used by both benchmarks and reports modules.
//!
//! These types sit in their own module to avoid a dependency cycle:
//! benchmarks imports from reports (for scoring) and reports imports from
//! benchmarks (for category enumeration). Placing shared types here breaks
//! the cycle.
//!
//! If this module exceeds 20 types, consider splitting into
//! sub-modules (`types/`, `scores/`, `results/`).

use crate::error_classes::WrongAnswerClass;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

// Re-export commonly used types
pub use serde_json::Value as JsonValue;

/// Panic message used when a Mutex protecting benchmark state is poisoned.
pub const MUTEX_PANIC_MSG: &str =
    "mutex poisoned on benchmark state — thread panicked during execution";

/// Unique name for a benchmark (e.g., "`mmlu_pro`", "gpqa")
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct TestName(pub String);

impl TestName {
    /// Validate and construct a `TestName`.
    /// Returns `Err` if the name is empty or contains characters other than
    /// ASCII alphanumeric or underscore.
    pub fn new(name: impl Into<String>) -> Result<Self, String> {
        let s = name.into();
        if !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            Ok(Self(s))
        } else {
            Err(format!(
                "TestName must be non-empty ASCII alphanumeric or underscore, got: {s}"
            ))
        }
    }

    /// Construct a `TestName` without validation.
    /// Only call with compile-time literals that you know are valid.
    /// Dynamic / user-supplied strings should use `TestName::new()` instead.
    #[inline]
    pub fn new_unchecked(name: impl Into<String>) -> Self {
        Self(name.into())
    }
}

/// Top-level benchmark category for grouping and display.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum BenchmarkCategory {
    Knowledge,
    Math,
    ShortContextCoding,
    LongContextCoding,
    Creative,
    Reasoning,
    Research,
    Similarity,
    InstructionFollowing,
    Hallucination,
    Translation,
    Safety,
    Security,
    ToolUse,
    StringManipulation,
    Other(String),
}

impl BenchmarkCategory {
    #[must_use]
    pub fn display(&self) -> String {
        match self {
            Self::Knowledge => "Knowledge".to_string(),
            Self::Math => "Math".to_string(),
            Self::ShortContextCoding => "Short-Context-Coding".to_string(),
            Self::LongContextCoding => "Long-Context-Coding".to_string(),
            Self::Creative => "Creative".to_string(),
            Self::Reasoning => "Reasoning".to_string(),
            Self::Research => "Research".to_string(),
            Self::Similarity => "Similarity".to_string(),
            Self::InstructionFollowing => "Instruction-Following".to_string(),
            Self::Hallucination => "Hallucination".to_string(),
            Self::Translation => "Translation".to_string(),
            Self::Safety => "Safety".to_string(),
            Self::Security => "Security".to_string(),
            Self::ToolUse => "Tool-Use".to_string(),
            Self::StringManipulation => "String-Manipulation".to_string(),
            Self::Other(s) => s.clone(),
        }
    }
}

/// Numeric or textual value for a score metric.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ScoreValue {
    Float(f64),
    Integer(i64),
    Bool(bool),
    Text(String),
    Missing,
}

/// Unit of measurement for a score.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub enum ScoreUnit {
    Percent,
    Count,
    Tokens,
    Seconds,
    Ratio,
    Kld,
    Text,
    None,
}

impl ScoreUnit {
    /// Returns a human-readable unit string for display (e.g., "bits" for KLD).
    #[must_use]
    pub fn display(&self) -> &'static str {
        match self {
            Self::Percent => "%",
            Self::Count => "",
            Self::Tokens => "tokens",
            Self::Seconds => "s",
            Self::Ratio => "",
            Self::Kld => "bits",
            Self::Text => "",
            Self::None => "",
        }
    }
}

/// A single metric score, with formatting hints and directionality.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Score {
    pub value: ScoreValue,
    pub unit: ScoreUnit,
    pub display: Option<String>,
    pub higher_is_better: Option<bool>,
    pub primary: bool,
}

impl Score {
    #[must_use]
    pub fn float(value: f64, unit: ScoreUnit) -> Self {
        Self {
            value: ScoreValue::Float(value),
            unit,
            display: None,
            higher_is_better: None,
            primary: false,
        }
    }

    #[must_use]
    pub fn integer(value: i64, unit: ScoreUnit) -> Self {
        Self {
            value: ScoreValue::Integer(value),
            unit,
            display: None,
            higher_is_better: None,
            primary: false,
        }
    }

    #[must_use]
    pub fn text(value: String) -> Self {
        Self {
            value: ScoreValue::Text(value),
            unit: ScoreUnit::Text,
            display: None,
            higher_is_better: None,
            primary: false,
        }
    }

    #[must_use]
    pub fn missing() -> Self {
        Self {
            value: ScoreValue::Missing,
            unit: ScoreUnit::None,
            display: Some("–".into()),
            higher_is_better: None,
            primary: false,
        }
    }

    /// Create a boolean score (e.g., pass/fail).
    #[must_use]
    pub fn bool(value: bool) -> Self {
        Self {
            value: ScoreValue::Bool(value),
            unit: ScoreUnit::None,
            display: None,
            higher_is_better: None,
            primary: false,
        }
    }

    /// Mark this score as the primary metric.
    #[must_use]
    pub fn primary(mut self, v: bool) -> Self {
        self.primary = v;
        self
    }

    /// Indicate whether higher is better.
    #[must_use]
    pub fn higher_is_better(mut self, v: bool) -> Self {
        self.higher_is_better = Some(v);
        self
    }

    /// Set a pre-formatted display string.
    #[must_use]
    pub fn display(mut self, s: String) -> Self {
        self.display = Some(s);
        self
    }

    /// Display value as percent if primary, otherwise as raw, appending units when appropriate.
    #[must_use]
    pub fn display_value(&self) -> String {
        if let Some(ref d) = self.display {
            d.clone()
        } else {
            let val_str = self.value.display();
            // Append unit indicator if it's not percent (which already has %) and not a text/count type
            match &self.unit {
                ScoreUnit::Kld => format!("{val_str} bits"),
                ScoreUnit::Tokens => format!("{val_str} tokens"),
                _ => val_str,
            }
        }
    }
}

impl ScoreValue {
    #[must_use]
    pub fn display(&self) -> String {
        match self {
            ScoreValue::Float(v) => format!("{v:.1}"),
            ScoreValue::Integer(v) => v.to_string(),
            ScoreValue::Bool(v) => {
                if *v {
                    "✓".to_string()
                } else {
                    "✗".to_string()
                }
            }
            ScoreValue::Text(t) => t.clone(),
            ScoreValue::Missing => "–".to_string(),
        }
    }
}

// Manual PartialEq/PartialOrd because f64 doesn't implement Eq/Ord
impl PartialEq for ScoreValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => a == b,
            (Self::Integer(a), Self::Integer(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Text(a), Self::Text(b)) => a == b,
            (Self::Missing, Self::Missing) => true,
            _ => false,
        }
    }
}

impl PartialOrd for ScoreValue {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => a.partial_cmp(b),
            (Self::Integer(a), Self::Integer(b)) => a.partial_cmp(b),
            (Self::Bool(a), Self::Bool(b)) => a.partial_cmp(b),
            (Self::Text(a), Self::Text(b)) => a.partial_cmp(b),
            (Self::Missing, Self::Missing) => Some(std::cmp::Ordering::Equal),
            _ => None,
        }
    }
}

/// A breakdown table (e.g., per-subject accuracy).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BreakdownTable {
    pub title: String,
    pub rows: BTreeMap<String, BTreeMap<String, Score>>,
}

/// An artifact associated with a benchmark run (file, URL, etc.).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Artifact {
    pub label: String,
    pub path: String,
    pub kind: String,
}

/// A diagnostic message (warning, error).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Diagnostic {
    pub level: String,
    pub message: String,
}

/// Normalized benchmark result with generic scores and optional breakdowns.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkResult {
    /// Generic metrics usable by any report generator.
    pub scores: BTreeMap<String, Score>,
    /// Optional structured benchmark-specific tables.
    pub breakdowns: BTreeMap<String, BreakdownTable>,
    /// Per-error-class breakdown keyed by the enum (used by all benchmarks for error classification).
    pub error_classification: BTreeMap<WrongAnswerClass, i64>,
    pub artifacts: Vec<Artifact>,
    pub diagnostics: Vec<Diagnostic>,
    /// Raw benchmark payload for backwards compatibility and custom renderers.
    pub raw: Value,
}

impl BenchmarkResult {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: Value::Null,
        }
    }

    /// Whether this is the exact empty value returned by the default
    /// `Benchmark::post_execute` hook. Empty post-execution entries are not
    /// useful to reports, so callers can avoid retaining them.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scores.is_empty()
            && self.breakdowns.is_empty()
            && self.error_classification.is_empty()
            && self.artifacts.is_empty()
            && self.diagnostics.is_empty()
            && self.raw.is_null()
    }

    /// Generate standard tool call scores from aggregated counts.
    /// Returns: `tool_calls_total`, `tool_calls_valid`, `tool_calls_invalid`, `tool_call_success_rate`.
    #[must_use]
    pub fn tool_call_scores(total: u64, valid: u64, invalid: u64) -> BTreeMap<String, Score> {
        let mut scores = BTreeMap::new();
        let success_rate = if total > 0 {
            valid as f64 / total as f64 * 100.0
        } else {
            0.0
        };
        scores.insert(
            "tool_call_success".to_string(),
            Score::float(success_rate, ScoreUnit::Percent).higher_is_better(true),
        );
        scores.insert(
            "tool_calls_total".to_string(),
            Score::integer(total as i64, ScoreUnit::Count),
        );
        scores.insert(
            "tool_calls_valid".to_string(),
            Score::integer(valid as i64, ScoreUnit::Count).higher_is_better(true),
        );
        scores.insert(
            "tool_calls_invalid".to_string(),
            Score::integer(invalid as i64, ScoreUnit::Count).higher_is_better(false),
        );
        scores
    }

    /// Number of per-task results this benchmark covers, read from `raw`
    /// (`total_tasks`, falling back to the `per_task` array length). 0 for
    /// results without per-task data (e.g. error results).
    ///
    /// Used by the throttled full-rewrite persistence in `main` to decide how
    /// much new work has accumulated since the last results.json write.
    #[must_use]
    pub fn task_count(&self) -> usize {
        self.raw
            .get("total_tasks")
            .and_then(serde_json::Value::as_u64)
            .map(|n| n as usize)
            .or_else(|| {
                self.raw
                    .get("per_task")
                    .and_then(|v| v.as_array())
                    .map(std::vec::Vec::len)
            })
            .unwrap_or(0)
    }

    /// Build a `BenchmarkResult` from a list of per-task results.
    /// Used by both the runner (`execute_one` path) and individual benchmarks (execute path).
    /// Pre-populates common scores: `pass_rate`, `output_tokens`, `thinking_tokens`,
    /// and `tool_call`_* metrics (when tool calls are present).
    #[must_use]
    pub fn from_task_results(task_results: Vec<TaskResult>) -> Self {
        // Single-pass aggregation
        let total = task_results.len() as i64;
        let mut passed = 0i64;
        let mut total_output_tokens = 0u64;
        let mut total_thinking_tokens = 0u64;
        let mut total_tool_calls = 0u64;
        let mut total_tool_calls_valid = 0u64;
        let mut total_tool_calls_invalid = 0u64;
        for tr in &task_results {
            if tr.passed {
                passed += 1;
            }
            total_output_tokens += tr.output_tokens;
            total_thinking_tokens += tr.thinking_tokens;
            total_tool_calls += tr.tool_calls_total;
            total_tool_calls_valid += tr.tool_calls_valid;
            total_tool_calls_invalid += tr.tool_calls_invalid;
        }

        let mut scores = BTreeMap::new();

        // Always include pass rate
        let pass_rate = if total > 0 {
            passed as f64 / total as f64 * 100.0
        } else {
            0.0
        };
        scores.insert(
            "pass_rate".to_string(),
            Score::float(pass_rate, ScoreUnit::Percent)
                .primary(true)
                .higher_is_better(true),
        );

        // Include token counts when non-zero
        if total_output_tokens > 0 {
            scores.insert(
                "output_tokens".to_string(),
                Score::integer(total_output_tokens as i64, ScoreUnit::Tokens),
            );
        }
        if total_thinking_tokens > 0 {
            scores.insert(
                "thinking_tokens".to_string(),
                Score::integer(total_thinking_tokens as i64, ScoreUnit::Tokens),
            );
        }

        // Auto-include tool call scores when tool calls were made
        if total_tool_calls > 0 {
            scores.extend(Self::tool_call_scores(
                total_tool_calls,
                total_tool_calls_valid,
                total_tool_calls_invalid,
            ));
        }

        Self {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "pass_rate": if total > 0 { passed as f64 / total as f64 } else { 0.0 },
                "total_tasks": total,
                "passed_tasks": passed,
                "output_tokens": total_output_tokens,
                "thinking_tokens": total_thinking_tokens,
                "tool_calls_total": total_tool_calls,
                "tool_calls_valid": total_tool_calls_valid,
                "tool_calls_invalid": total_tool_calls_invalid,
                "per_task": task_results.iter().map(|t| serde_json::json!({
                    "task_id": t.task_id,
                    "passed": t.passed,
                    "score": t.score,
                    "categories": t.categories,
                    "output_tokens": t.output_tokens,
                    "thinking_tokens": t.thinking_tokens,
                    "tool_calls_total": t.tool_calls_total,
                    "tool_calls_valid": t.tool_calls_valid,
                    "tool_calls_invalid": t.tool_calls_invalid,
                    "metadata": t.metadata,
                })).collect::<Vec<_>>(),
            }),
        }
    }
}

/// Per-task result returned by `Benchmark::execute_one()`.
/// Token counts are populated by runner.rs from the `TokenTracker`, not by the benchmark itself.
/// Tool call metrics are populated by runner.rs from the `TokenTracker` for _tools benchmarks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskResult {
    pub task_id: String,
    pub passed: bool,
    pub score: f64,
    /// Categories for breakdown tables (e.g., `["data-processing", "easy"]`)
    pub categories: Vec<String>,
    /// Populated by runner.rs from `TokenTracker` delta
    pub output_tokens: u64,
    /// Populated by runner.rs from `TokenTracker` delta
    pub thinking_tokens: u64,
    /// Populated by runner.rs from `TokenTracker` delta (0 for non-tool benchmarks)
    pub tool_calls_total: u64,
    /// Populated by runner.rs from `TokenTracker` delta (0 for non-tool benchmarks)
    pub tool_calls_valid: u64,
    /// Populated by runner.rs from `TokenTracker` delta (0 for non-tool benchmarks)
    pub tool_calls_invalid: u64,
    /// Optional per-task extras
    pub metadata: Option<Value>,
}

impl TaskResult {
    pub fn new(
        task_id: impl Into<String>,
        passed: bool,
        score: f64,
        categories: Vec<String>,
    ) -> Self {
        Self {
            task_id: task_id.into(),
            passed,
            score,
            categories,
            output_tokens: 0,
            thinking_tokens: 0,
            tool_calls_total: 0,
            tool_calls_valid: 0,
            tool_calls_invalid: 0,
            metadata: None,
        }
    }

    #[must_use]
    pub fn with_metadata(mut self, metadata: Option<Value>) -> Self {
        self.metadata = metadata;
        self
    }
}

/// Aggregate per-test results (pairwise comparisons, global summaries).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TestAggregate {
    pub scores: BTreeMap<String, Score>,
    pub breakdowns: BTreeMap<String, BreakdownTable>,
    pub raw: Value,
}

// ---- Difficulty and TranslationState from translation_benchmark ----

/// Difficulty level for translation benchmark instances.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Difficulty {
    Easy,
    Medium,
    Hard,
}

impl Difficulty {
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Easy => "easy",
            Self::Medium => "medium",
            Self::Hard => "hard",
        }
    }
}

/// Shared state for translation benchmarks.
///
/// Holds a list of instances and tracks the current execution index.
/// Uses `Mutex` for interior mutability so that `execute_one` can take `&self`.
#[derive(Clone)]
pub struct TranslationState<T> {
    pub instances: Vec<T>,
    pub current_idx: usize,
    /// Inner test index for instances with multiple tests.
    pub test_idx: usize,
    /// Task ids completed in a previous (checkpointed) run, used to resume.
    pub completed_ids: std::collections::HashSet<String>,
}

impl<T> TranslationState<T> {
    #[must_use]
    pub fn new(instances: Vec<T>) -> Self {
        Self {
            instances,
            current_idx: 0,
            test_idx: 0,
            completed_ids: std::collections::HashSet::new(),
        }
    }
}

impl<T> Default for TranslationState<T> {
    fn default() -> Self {
        Self {
            instances: Vec::new(),
            current_idx: 0,
            test_idx: 0,
            completed_ids: std::collections::HashSet::new(),
        }
    }
}

/// Wrap a prompt value in XML fence tags to mitigate prompt injection attacks.
/// The value is XML-escaped so that `& < > " '` cannot break out of the fence.
/// Example: `fence_prompt_value("hello")` → `"<value>hello</value>"`
#[must_use]
pub fn fence_prompt_value(value: &str) -> String {
    let escaped = value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;");
    format!("<value>{escaped}</value>")
}

/// Truncate a string to `max_chars` characters, appending '…' if truncated.
/// Uses character-aware truncation (not byte-aware) for correct Unicode handling.
#[must_use]
pub fn truncate(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    let mut out: String = value.chars().take(max_chars).collect();
    out.push('…');
    out
}

/// Keep only the LAST `max_chars` characters of a string (Unicode-safe).
/// Used to store a bounded `response_tail` in task metadata so per-task
/// answers are auditable without bloating results.json/checkpoints with
/// full `CoT` transcripts.
#[must_use]
pub fn tail_of(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    let start = value
        .char_indices()
        .nth(value.chars().count() - max_chars)
        .map_or(0, |(i, _)| i);
    value[start..].to_string()
}

#[cfg(test)]
mod tail_of_tests {
    use super::tail_of;

    #[test]
    fn returns_whole_string_when_short_enough() {
        assert_eq!(tail_of("abc", 5), "abc");
        assert_eq!(tail_of("abc", 3), "abc");
        assert_eq!(tail_of("", 10), "");
    }

    #[test]
    fn keeps_last_n_chars() {
        assert_eq!(tail_of("hello world", 5), "world");
        assert_eq!(tail_of("abcdefghijklmnop", 4), "mnop");
    }

    #[test]
    fn unicode_safe() {
        // Multi-byte chars must not split mid-codepoint.
        // Chars: a → b → c → d → e (9 chars); last 3 are d → e.
        let s = "a→b→c→d→e";
        let t = tail_of(s, 3);
        assert_eq!(t, "d→e");
        assert_eq!(t.chars().count(), 3);
    }
}

/// Gracefully kill a process and its process group on Unix.
/// Sends SIGTERM, waits 1 second, then SIGKILL.
/// On non-Unix, falls back to libc calls.
/// This is the single canonical implementation used by both runner.rs
/// and main.rs to stop model processes.
#[cfg(unix)]
pub fn graceful_kill_process(pid: u32) {
    use nix::sys::signal::{Signal, kill as nix_kill};
    use nix::unistd::Pid;

    let pid_raw = Pid::from_raw(pid as i32);
    let pgid = Pid::from_raw(-(pid as i32));

    // SIGTERM to process and process group
    let _ = nix_kill(pid_raw, Signal::SIGTERM);
    let _ = nix_kill(pgid, Signal::SIGTERM);
    std::thread::sleep(std::time::Duration::from_secs(1));

    // SIGKILL to process and process group
    let _ = nix_kill(pid_raw, Signal::SIGKILL);
    let _ = nix_kill(pgid, Signal::SIGKILL);
}

#[cfg(not(unix))]
pub fn graceful_kill_process(pid: u32) {
    unsafe {
        libc::kill(pid as libc::pid_t, libc::SIGTERM);
    }
    std::thread::sleep(std::time::Duration::from_secs(1));
    unsafe {
        libc::kill(pid as libc::pid_t, libc::SIGKILL);
    }
}

#[cfg(test)]
mod fence_prompt_value_tests {
    use super::*;

    #[test]
    fn fence_prompt_value_wraps_correctly() {
        assert_eq!(fence_prompt_value("hello"), "<value>hello</value>");
    }

    #[test]
    fn fence_prompt_value_empty() {
        assert_eq!(fence_prompt_value(""), "<value></value>");
    }

    #[test]
    fn fence_prompt_value_with_html_chars() {
        assert_eq!(
            fence_prompt_value("<script>alert('xss')</script>"),
            "<value>&lt;script&gt;alert(&apos;xss&apos;)&lt;/script&gt;</value>"
        );
    }
}

#[cfg(test)]
mod truncate_tests {
    use super::*;

    #[test]
    fn truncate_short_string_unchanged() {
        assert_eq!(truncate("hello", 10), "hello");
    }

    #[test]
    fn truncate_exact_length_unchanged() {
        assert_eq!(truncate("12345", 5), "12345");
    }

    #[test]
    fn truncate_long_string_appends_ellipsis() {
        assert_eq!(truncate("hello world", 5), "hello…");
    }

    #[test]
    fn truncate_unicode_characters() {
        assert_eq!(truncate("你好世界", 2), "你好…");
    }

    #[test]
    fn truncate_empty_string() {
        assert_eq!(truncate("", 5), "");
    }

    #[test]
    fn truncate_zero_max() {
        assert_eq!(truncate("hello", 0), "…");
    }
}

#[cfg(test)]
mod from_task_results_tests {
    use super::*;

    fn pass_result(id: &str) -> TaskResult {
        TaskResult::new(id, true, 1.0, vec![])
    }
    fn fail_result(id: &str) -> TaskResult {
        TaskResult::new(id, false, 0.0, vec![])
    }

    #[test]
    fn from_task_results_empty() {
        let result = BenchmarkResult::from_task_results(Vec::new());
        assert_eq!(
            result.scores.get("pass_rate").unwrap().value,
            ScoreValue::Float(0.0)
        );
        assert!(!result.scores.contains_key("output_tokens"));
        assert!(!result.scores.contains_key("tool_call_success"));
    }

    #[test]
    fn from_task_results_single_pass() {
        let result = BenchmarkResult::from_task_results(vec![pass_result("t1")]);
        assert_eq!(
            result.scores.get("pass_rate").unwrap().value,
            ScoreValue::Float(100.0)
        );
    }

    #[test]
    fn from_task_results_single_fail() {
        let result = BenchmarkResult::from_task_results(vec![fail_result("t1")]);
        assert_eq!(
            result.scores.get("pass_rate").unwrap().value,
            ScoreValue::Float(0.0)
        );
    }

    #[test]
    fn from_task_results_mixed() {
        let results = vec![pass_result("t1"), pass_result("t2"), fail_result("t3")];
        let result = BenchmarkResult::from_task_results(results);
        // 2/3 = 66.67%
        let rate = match result.scores.get("pass_rate").unwrap().value {
            ScoreValue::Float(f) => f,
            _ => panic!("expected float"),
        };
        assert!((rate - 66.67).abs() < 0.1);
    }

    #[test]
    fn from_task_results_token_aggregation() {
        let mut t1 = pass_result("t1");
        t1.output_tokens = 100;
        t1.thinking_tokens = 50;
        let mut t2 = fail_result("t2");
        t2.output_tokens = 200;
        t2.thinking_tokens = 75;
        let result = BenchmarkResult::from_task_results(vec![t1, t2]);
        let raw_output = result.raw.get("output_tokens").unwrap().as_u64().unwrap();
        assert_eq!(raw_output, 300);
        let raw_thinking = result.raw.get("thinking_tokens").unwrap().as_u64().unwrap();
        assert_eq!(raw_thinking, 125);
    }

    #[test]
    fn from_task_results_tool_calls_included() {
        let mut t = pass_result("t1");
        t.tool_calls_total = 10;
        t.tool_calls_valid = 8;
        t.tool_calls_invalid = 2;
        let result = BenchmarkResult::from_task_results(vec![t]);
        assert!(result.scores.contains_key("tool_call_success"));
        assert!(result.scores.contains_key("tool_calls_total"));
    }

    #[test]
    fn from_task_results_tool_calls_omitted_when_zero() {
        let result = BenchmarkResult::from_task_results(vec![pass_result("t1")]);
        assert!(!result.scores.contains_key("tool_call_success"));
        assert!(!result.scores.contains_key("tool_calls_total"));
    }
}

#[cfg(test)]
mod testname_tests {
    use super::*;

    #[test]
    fn testname_valid_alphanumeric() {
        let name = TestName::new("mmlu_pro").unwrap();
        assert_eq!(name.0, "mmlu_pro");
    }

    #[test]
    fn testname_valid_underscore_only() {
        let name = TestName::new("_").unwrap();
        assert_eq!(name.0, "_");
    }

    #[test]
    fn testname_rejects_spaces() {
        let result = TestName::new("hello world");
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .contains("TestName must be non-empty ASCII alphanumeric")
        );
    }

    #[test]
    fn testname_rejects_hyphens() {
        let result = TestName::new("hello-world");
        assert!(result.is_err());
    }

    #[test]
    fn testname_rejects_empty() {
        let result = TestName::new("");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("non-empty ASCII alphanumeric"));
    }

    #[test]
    fn testname_rejects_non_ascii() {
        for name in ["café", "benchmark_日本", "𝟙"] {
            assert!(
                TestName::new(name).is_err(),
                "non-ASCII name should be rejected: {name}"
            );
        }
    }

    #[test]
    fn testname_new_unchecked_skips_validation() {
        // new_unchecked should NOT validate — it's for known-good literals
        let name = TestName::new_unchecked("any-name");
        assert_eq!(name.0, "any-name");
    }
}

/// Create a `BenchmarkResult` from a list of per-task JSON values.
/// Used in benchmark tests to construct result objects from mock task data.
#[cfg(test)]
#[must_use]
pub fn make_benchmark_result_from_tasks(tasks: Vec<serde_json::Value>) -> BenchmarkResult {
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

// Re-export report-funneling helpers for backward compatibility (moved to reports::accuracy in P6.1)
pub use crate::reports::accuracy::{
    build_accuracy_report, report_result_keys, to_report_scores_from_result,
};
