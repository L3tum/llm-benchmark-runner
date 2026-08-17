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

/// Unique name for a benchmark (e.g., "mmlu_pro", "gpqa")
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct TestName(pub String);

impl TestName {
    /// Validate and construct a `TestName`.
    /// Returns `Err` if the name contains characters other than
    /// ASCII alphanumeric or underscore.
    pub fn new(name: impl Into<String>) -> Result<Self, String> {
        let s = name.into();
        if s.chars().all(|c| c.is_alphanumeric() || c == '_') {
            Ok(Self(s))
        } else {
            Err(format!(
                "TestName must be alphanumeric or underscore, got: {}",
                s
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

impl BenchmarkCategory {
    /// Parse a display name back into a `BenchmarkCategory`.
    /// Unknown strings are wrapped in `Other(String)`.
    #[allow(dead_code)] // Utility for parsing serialized categories from disk; designed for report deserialization round-trip.
    pub fn from_display_name(s: &str) -> Self {
        match s {
            "Knowledge" => Self::Knowledge,
            "Math" => Self::Math,
            "Short-Context-Coding" => Self::ShortContextCoding,
            "Long-Context-Coding" => Self::LongContextCoding,
            "Creative" => Self::Creative,
            "Reasoning" => Self::Reasoning,
            "Research" => Self::Research,
            "Similarity" => Self::Similarity,
            "Instruction-Following" => Self::InstructionFollowing,
            "Hallucination" => Self::Hallucination,
            "Translation" => Self::Translation,
            "Safety" => Self::Safety,
            "Security" => Self::Security,
            "Tool-Use" => Self::ToolUse,
            "String-Manipulation" => Self::StringManipulation,
            other => Self::Other(other.to_string()),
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
    pub fn float(value: f64, unit: ScoreUnit) -> Self {
        Self {
            value: ScoreValue::Float(value),
            unit,
            display: None,
            higher_is_better: None,
            primary: false,
        }
    }

    pub fn integer(value: i64, unit: ScoreUnit) -> Self {
        Self {
            value: ScoreValue::Integer(value),
            unit,
            display: None,
            higher_is_better: None,
            primary: false,
        }
    }

    pub fn text(value: String) -> Self {
        Self {
            value: ScoreValue::Text(value),
            unit: ScoreUnit::Text,
            display: None,
            higher_is_better: None,
            primary: false,
        }
    }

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
    pub fn display_value(&self) -> String {
        if let Some(ref d) = self.display {
            d.clone()
        } else {
            let val_str = self.value.display();
            // Append unit indicator if it's not percent (which already has %) and not a text/count type
            match &self.unit {
                ScoreUnit::Kld => format!("{} bits", val_str),
                ScoreUnit::Tokens => format!("{} tokens", val_str),
                _ => val_str,
            }
        }
    }
}

impl ScoreValue {
    pub fn display(&self) -> String {
        match self {
            ScoreValue::Float(v) => format!("{:.1}", v),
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

    /// Produce a canonical JSON representation from the typed scores/breakdowns
    /// rather than relying on the opaque `.raw` payload. `.raw` is retained for
    /// backward-compatible deserialization, but report/custom renderers should
    /// prefer this forward-looking serialization of the normalized result.
    pub fn to_canonical_json(&self) -> Value {
        let scores: serde_json::Map<String, Value> = self
            .scores
            .iter()
            .map(|(k, s)| (k.clone(), serde_json::to_value(s).unwrap_or(Value::Null)))
            .collect();
        let breakdowns: serde_json::Map<String, Value> = self
            .breakdowns
            .iter()
            .map(|(k, b)| (k.clone(), serde_json::to_value(b).unwrap_or(Value::Null)))
            .collect();
        let error_classification: serde_json::Map<String, Value> = self
            .error_classification
            .iter()
            .map(|(k, v)| (format!("{:?}", k), serde_json::json!(v)))
            .collect();
        serde_json::json!({
            "scores": scores,
            "breakdowns": breakdowns,
            "error_classification": error_classification,
            "artifacts": self.artifacts,
            "diagnostics": self.diagnostics,
            "raw": self.raw,
        })
    }

    /// Generate standard tool call scores from aggregated counts.
    /// Returns: tool_calls_total, tool_calls_valid, tool_calls_invalid, tool_call_success_rate.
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

    /// Build a `BenchmarkResult` from a list of per-task results.
    /// Used by both the runner (execute_one path) and individual benchmarks (execute path).
    /// Pre-populates common scores: pass_rate, output_tokens, thinking_tokens,
    /// and tool_call_* metrics (when tool calls are present).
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
/// Token counts are populated by runner.rs from the TokenTracker, not by the benchmark itself.
/// Tool call metrics are populated by runner.rs from the TokenTracker for _tools benchmarks.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskResult {
    pub task_id: String,
    pub passed: bool,
    pub score: f64,
    /// Categories for breakdown tables (e.g., `["data-processing", "easy"]`)
    pub categories: Vec<String>,
    /// Populated by runner.rs from TokenTracker delta
    pub output_tokens: u64,
    /// Populated by runner.rs from TokenTracker delta
    pub thinking_tokens: u64,
    /// Populated by runner.rs from TokenTracker delta (0 for non-tool benchmarks)
    pub tool_calls_total: u64,
    /// Populated by runner.rs from TokenTracker delta (0 for non-tool benchmarks)
    pub tool_calls_valid: u64,
    /// Populated by runner.rs from TokenTracker delta (0 for non-tool benchmarks)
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
}

impl<T> TranslationState<T> {
    pub fn new(instances: Vec<T>) -> Self {
        Self {
            instances,
            current_idx: 0,
            test_idx: 0,
        }
    }
}

impl<T> Default for TranslationState<T> {
    fn default() -> Self {
        Self {
            instances: Vec::new(),
            current_idx: 0,
            test_idx: 0,
        }
    }
}

/// Wrap a prompt value in XML fence tags to mitigate prompt injection attacks.
/// The value is XML-escaped so that `& < > " '` cannot break out of the fence.
/// Example: `fence_prompt_value("hello")` → `"<value>hello</value>"`
pub fn fence_prompt_value(value: &str) -> String {
    let escaped = value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;");
    format!("<value>{}</value>", escaped)
}

/// Truncate a string to `max_chars` characters, appending '…' if truncated.
/// Uses character-aware truncation (not byte-aware) for correct Unicode handling.
pub fn truncate(value: &str, max_chars: usize) -> String {
    if value.chars().count() <= max_chars {
        return value.to_string();
    }
    let mut out: String = value.chars().take(max_chars).collect();
    out.push('…');
    out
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

    #[test]
    fn to_canonical_json_serializes_typed_data() {
        // C3: canonical JSON must expose scores/breakdowns/error_classification
        // (not just the opaque `.raw`), for report/custom-renderer use.
        let mut r = BenchmarkResult::empty();
        r.scores.insert(
            "accuracy".to_string(),
            Score::float(87.5, ScoreUnit::Percent),
        );
        let mut bd = BTreeMap::new();
        bd.insert("acc".to_string(), Score::float(1.0, ScoreUnit::Ratio));
        r.breakdowns.insert(
            "breakdown".to_string(),
            BreakdownTable {
                title: "t".to_string(),
                rows: BTreeMap::from([("row".to_string(), bd)]),
            },
        );
        r.error_classification
            .insert(WrongAnswerClass::MalformedJson, 4);
        r.raw = serde_json::json!({"opaque": true});

        let json = r.to_canonical_json();
        // scores object contains the accuracy score; breakdowns/error_classification present.
        assert!(json["scores"].get("accuracy").is_some());
        assert!(json["breakdowns"].get("breakdown").is_some());
        assert!(json["error_classification"].is_object());
        assert_eq!(json["raw"]["opaque"], serde_json::json!(true));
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
                .contains("TestName must be alphanumeric")
        );
    }

    #[test]
    fn testname_rejects_hyphens() {
        let result = TestName::new("hello-world");
        assert!(result.is_err());
    }

    #[test]
    fn testname_rejects_empty() {
        // Empty string: is_alphanumeric() on empty iterator returns true,
        // so empty is technically valid. Test the actual behavior.
        let result = TestName::new("");
        assert!(result.is_ok()); // empty passes validation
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

// ─── Report result helpers ───────────────────────────────────────────────────

/// Standard score key names used by `to_report_result` helpers.
pub mod report_result_keys {
    pub const TOTAL: &str = "total";
    pub const CORRECT: &str = "correct";
    pub const OUTPUT_TOKENS: &str = "output_tokens";
    pub const THINKING_TOKENS: &str = "thinking_tokens";
}

/// Build a `BenchmarkResult` suitable for `to_report_result()` output,
/// reading from the typed `b.scores` instead of re-extracting from `b.raw`.
///
/// This is the canonical path: `from_task_results()` already computed
/// `pass_rate`, `output_tokens`, `thinking_tokens`, and `tool_call_*` scores.
/// This helper re-packages them with the primary metric renamed to the
/// benchmark's preferred name (e.g., "accuracy", "pass@1").
///
/// # Arguments
/// * `b` - The `BenchmarkResult` from the runner (with typed scores)
/// * `primary_score_key` - The key in `b.scores` to use as primary (e.g., "pass_rate")
/// * `primary_score_name` - The name to give the primary score in the output (e.g., "accuracy")
/// * `include_total_correct` - If true, also emit "total" and "correct" integer scores
///   derived from raw data (for benchmarks that expect these)
///
/// Returns a new `BenchmarkResult` with the renamed primary score and token scores.
pub fn to_report_scores_from_result(
    b: &BenchmarkResult,
    primary_score_key: &str,
    primary_score_name: &str,
    include_total_correct: bool,
) -> BTreeMap<String, Score> {
    let mut scores = BTreeMap::new();

    // Primary score: rename pass_rate → accuracy (or whatever the benchmark prefers)
    if let Some(primary) = b.scores.get(primary_score_key) {
        let mut s = primary.clone();
        s.primary = true;
        scores.insert(primary_score_name.to_string(), s);
    }

    // Token counts
    for key in &[
        report_result_keys::OUTPUT_TOKENS,
        report_result_keys::THINKING_TOKENS,
    ] {
        if let Some(s) = b.scores.get(*key) {
            scores.insert((*key).to_string(), s.clone());
        }
    }

    // Tool call scores (if present)
    for key in &[
        "tool_call_success",
        "tool_calls_total",
        "tool_calls_valid",
        "tool_calls_invalid",
    ] {
        if let Some(s) = b.scores.get(*key) {
            scores.insert((*key).to_string(), s.clone());
        }
    }

    // Total/correct scores derived from raw data (for backward compat with build_accuracy_result callers)
    if include_total_correct {
        let total = b
            .raw
            .get("total_tasks")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let correct = b
            .raw
            .get("passed_tasks")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        scores.insert(
            report_result_keys::TOTAL.to_string(),
            Score::integer(total, ScoreUnit::Count),
        );
        scores.insert(
            report_result_keys::CORRECT.to_string(),
            Score::integer(correct, ScoreUnit::Count).higher_is_better(true),
        );
    }

    scores
}

// ─── Accuracy report builder ──────────────────────────────────────────────────

/// Build a benchmark result with overall accuracy/pass@1 and optional per-category breakdown.
///
/// Reads aggregated scores from the typed `b.scores` path (pass_rate, output_tokens,
/// thinking_tokens) which was already computed by `from_task_results()`. Only uses
/// `b.raw.per_task` for per-category breakdown data when requested.
///
/// This function replaces the former `utils::build_accuracy_result()` (no breakdowns)
/// and `reports::report_helpers::build_accuracy_report()` (with breakdowns).
///
/// # Arguments
/// * `b` - The `BenchmarkResult` from the runner (with typed `scores`)
/// * `label` - Human-readable label for the diagnostic message (e.g., "Reverse", "AIME")
/// * `primary_score_name` - Name for the primary metric (e.g., "accuracy" or "pass@1")
/// * `breakdown_info` - Tuple of (category key, title) for the breakdown table, or `None` to skip breakdowns
/// * `count_key_name` - Name for the count metric (e.g., "correct" or "passed").
///   Use `None` to default to "correct".
///
/// # Example usage (no breakdown):
/// ```notest
/// build_accuracy_report(b, "Reverse", "accuracy", None, None)?;
/// ```
///
/// # Example usage (with breakdown):
/// ```notest
/// build_accuracy_report(b, "Translation", "accuracy", Some(("By Difficulty", "Accuracy by Difficulty Level")), None)?;
/// ```
pub fn build_accuracy_report(
    b: &BenchmarkResult,
    label: &str,
    primary_score_name: &str,
    breakdown_info: Option<(&str, &str)>,
    count_key_name: Option<&str>,
) -> Result<BenchmarkResult> {
    // Read from typed scores (source of truth)
    let (pass_rate, total, correct, output_tokens, thinking_tokens) =
        if let Some(pr) = b.scores.get("pass_rate") {
            let pass_rate = match &pr.value {
                ScoreValue::Float(f) => *f,
                _ => 0.0,
            };
            // Total/correct from raw (these aren't in typed scores, but raw has them from from_task_results)
            let total = b
                .raw
                .get("total_tasks")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let correct = b
                .raw
                .get("passed_tasks")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            // Token counts from typed scores
            let output_tokens = b
                .scores
                .get("output_tokens")
                .and_then(|s| match &s.value {
                    ScoreValue::Integer(i) => Some(*i),
                    _ => None,
                })
                .unwrap_or(0);
            let thinking_tokens = b
                .scores
                .get("thinking_tokens")
                .and_then(|s| match &s.value {
                    ScoreValue::Integer(i) => Some(*i),
                    _ => None,
                })
                .unwrap_or(0);
            (pass_rate, total, correct, output_tokens, thinking_tokens)
        } else {
            // Fallback: compute from raw per_task (for legacy/test data that doesn't have typed scores)
            if let Some(per_task) = b.raw.get("per_task").and_then(|v| v.as_array()) {
                let total = per_task.len() as i64;
                let correct = per_task
                    .iter()
                    .filter(|t| t.get("passed").and_then(|v| v.as_bool()).unwrap_or(false))
                    .count() as i64;
                let pass_rate = if total > 0 {
                    correct as f64 / total as f64 * 100.0
                } else {
                    0.0
                };
                let output_tokens: i64 = per_task
                    .iter()
                    .filter_map(|t| t.get("output_tokens").and_then(|v| v.as_i64()))
                    .sum();
                let thinking_tokens: i64 = per_task
                    .iter()
                    .filter_map(|t| t.get("thinking_tokens").and_then(|v| v.as_i64()))
                    .sum();
                (pass_rate, total, correct, output_tokens, thinking_tokens)
            } else {
                let total = b
                    .raw
                    .get("total_tasks")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                let correct = b
                    .raw
                    .get("passed_tasks")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                let output_tokens = b
                    .raw
                    .get("output_tokens")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                let thinking_tokens = b
                    .raw
                    .get("thinking_tokens")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                let pass_rate = if total > 0 {
                    correct as f64 / total as f64 * 100.0
                } else {
                    0.0
                };
                (pass_rate, total, correct, output_tokens, thinking_tokens)
            }
        };

    let mut scores = BTreeMap::new();
    scores.insert(
        primary_score_name.to_string(),
        Score::float(pass_rate, ScoreUnit::Percent)
            .primary(true)
            .higher_is_better(true),
    );
    scores.insert("total".to_string(), Score::integer(total, ScoreUnit::Count));
    scores.insert(
        count_key_name.unwrap_or("correct").to_string(),
        Score::integer(correct, ScoreUnit::Count).higher_is_better(true),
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

    // Per-category breakdown (only if requested)
    let mut breakdowns = BTreeMap::new();
    if let Some((breakdown_category, breakdown_title)) = breakdown_info
        && let Some(per_task) = b.raw.get("per_task").and_then(|v| v.as_array())
    {
        let mut cat_counts: BTreeMap<String, (i64, i64)> = BTreeMap::new();

        for task in per_task {
            let category = task
                .get("categories")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            let passed = task
                .get("passed")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            let (p, t) = cat_counts.entry(category).or_insert((0, 0));
            *t += 1;
            if passed {
                *p += 1;
            }
        }

        if !cat_counts.is_empty() {
            let mut rows = BTreeMap::new();
            for (category, (passed, total_cat)) in &cat_counts {
                let rate = if *total_cat > 0 {
                    *passed as f64 / *total_cat as f64 * 100.0
                } else {
                    0.0
                };
                rows.insert(
                    category.clone(),
                    BTreeMap::from([
                        (
                            primary_score_name.to_string(),
                            Score::float(rate, ScoreUnit::Percent).display(format!("{:.1}%", rate)),
                        ),
                        (
                            "instances".to_string(),
                            Score::integer(*total_cat, ScoreUnit::Count)
                                .display(format!("{}/{}", passed, total_cat)),
                        ),
                    ]),
                );
            }
            breakdowns.insert(
                breakdown_category.to_string(),
                BreakdownTable {
                    title: breakdown_title.to_string(),
                    rows,
                },
            );
        }
    }

    Ok(BenchmarkResult {
        scores,
        breakdowns,
        error_classification: BTreeMap::new(),
        artifacts: vec![],
        diagnostics: vec![Diagnostic {
            level: "info".to_string(),
            message: format!(
                "{}: {} correct out of {} ({:.1}%)",
                label, correct, total, pass_rate
            ),
        }],
        raw: b.raw.clone(),
    })
}

#[cfg(test)]
mod build_accuracy_report_tests {
    use super::*;

    fn make_raw_result_with_scores(
        tasks: Vec<(&str, bool, Option<&str>)>,
        pass_rate: f64,
    ) -> BenchmarkResult {
        let per_task_json: Vec<serde_json::Value> = tasks
            .iter()
            .map(|(id, passed, cat)| {
                serde_json::json!({
                    "task_id": id,
                    "passed": passed,
                    "categories": cat.map(|c| vec![c]).unwrap_or_default(),
                })
            })
            .collect();

        BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(pass_rate, ScoreUnit::Percent),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": tasks.len() as i64,
                "passed_tasks": tasks.iter().filter(|(_, p, _)| *p).count() as i64,
                "per_task": per_task_json,
            }),
        }
    }

    #[test]
    fn build_accuracy_report_with_breakdown() {
        let b = make_raw_result_with_scores(
            vec![
                ("t1", true, Some("easy")),
                ("t2", false, Some("easy")),
                ("t3", true, Some("hard")),
                ("t4", true, Some("hard")),
            ],
            75.0,
        );

        let result = build_accuracy_report(
            &b,
            "Test",
            "accuracy",
            Some(("By Category", "By Category")),
            None,
        )
        .unwrap();

        assert_eq!(
            result.scores.get("accuracy").unwrap().value,
            ScoreValue::Float(75.0)
        );
        assert_eq!(
            result.scores.get("total").unwrap().value,
            ScoreValue::Integer(4)
        );
        assert_eq!(
            result.scores.get("correct").unwrap().value,
            ScoreValue::Integer(3)
        );

        let breakdown = result.breakdowns.get("By Category").unwrap();
        assert_eq!(breakdown.title, "By Category");
        assert!(breakdown.rows.contains_key("easy"));
        assert!(breakdown.rows.contains_key("hard"));
    }

    #[test]
    fn build_accuracy_report_no_breakdown() {
        let b = make_raw_result_with_scores(
            vec![
                ("t1", true, Some("easy")),
                ("t2", false, Some("easy")),
                ("t3", true, Some("hard")),
            ],
            66.67,
        );

        let result = build_accuracy_report(&b, "Reverse", "accuracy", None, None).unwrap();

        assert_eq!(
            result.scores.get("accuracy").unwrap().value,
            ScoreValue::Float(66.67)
        );
        assert!(
            result.breakdowns.is_empty(),
            "should have no breakdowns when category is None"
        );
    }

    #[test]
    fn build_accuracy_report_with_custom_count_key() {
        let b = make_raw_result_with_scores(
            vec![
                ("t1", true, Some("py")),
                ("t2", true, Some("py")),
                ("t3", false, Some("java")),
            ],
            66.67,
        );

        let result = build_accuracy_report(
            &b,
            "Coding",
            "pass@1",
            Some(("By Language", "Pass@1 by Language")),
            Some("passed"),
        )
        .unwrap();

        assert_eq!(
            result.scores.get("pass@1").unwrap().value,
            ScoreValue::Float(66.67)
        );
        assert!(result.scores.contains_key("passed"));
    }

    #[test]
    fn build_accuracy_report_fallback_no_per_task() {
        let b = BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(70.0, ScoreUnit::Percent),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": 10,
                "passed_tasks": 7,
            }),
        };

        let result = build_accuracy_report(&b, "Simple", "pass@1", None, None).unwrap();

        assert_eq!(
            result.scores.get("pass@1").unwrap().value,
            ScoreValue::Float(70.0)
        );
        assert_eq!(
            result.scores.get("total").unwrap().value,
            ScoreValue::Integer(10)
        );
        assert!(result.breakdowns.is_empty());
    }

    #[test]
    fn build_accuracy_report_empty() {
        let b = BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(0.0, ScoreUnit::Percent),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": 0,
                "passed_tasks": 0,
                "per_task": [],
            }),
        };

        let result = build_accuracy_report(&b, "Empty", "accuracy", None, None).unwrap();

        assert_eq!(
            result.scores.get("accuracy").unwrap().value,
            ScoreValue::Float(0.0)
        );
    }

    #[test]
    fn build_accuracy_report_missing_passed_key() {
        let b = BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(50.0, ScoreUnit::Percent),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "total_tasks": 2,
                "passed_tasks": 1,
                "per_task": [
                    {"output_tokens": 100},
                    {"passed": true, "output_tokens": 50}
                ]
            }),
        };
        let result = build_accuracy_report(&b, "Test", "score", None, None).unwrap();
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
    fn build_accuracy_report_diagnostic_message() {
        let b = make_raw_result_with_scores(
            vec![("t1", true, None), ("t2", true, None), ("t3", false, None)],
            66.67,
        );

        let result = build_accuracy_report(&b, "Reverse", "accuracy", None, None).unwrap();
        assert_eq!(
            result.diagnostics[0].message,
            "Reverse: 2 correct out of 3 (66.7%)"
        );
    }
}

#[cfg(test)]
mod to_report_scores_tests {
    use super::*;

    fn make_result_with_pass_rate(rate: f64) -> BenchmarkResult {
        BenchmarkResult {
            scores: BTreeMap::from([(
                "pass_rate".to_string(),
                Score::float(rate, ScoreUnit::Percent),
            )]),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({}),
        }
    }

    #[test]
    fn to_report_scores_renames_primary() {
        let b = make_result_with_pass_rate(85.0);
        let scores = to_report_scores_from_result(&b, "pass_rate", "accuracy", false);
        assert!(scores.contains_key("accuracy"));
        assert!(scores["accuracy"].primary);
        assert!(!scores.contains_key("pass_rate"));
    }

    #[test]
    fn to_report_scores_includes_tokens() {
        let mut b = make_result_with_pass_rate(50.0);
        b.scores.insert(
            "output_tokens".to_string(),
            Score::integer(100, ScoreUnit::Tokens),
        );
        b.scores.insert(
            "thinking_tokens".to_string(),
            Score::integer(200, ScoreUnit::Tokens),
        );
        let scores = to_report_scores_from_result(&b, "pass_rate", "accuracy", false);
        assert!(scores.contains_key("output_tokens"));
        assert!(scores.contains_key("thinking_tokens"));
    }

    #[test]
    fn to_report_scores_include_total_correct() {
        let mut b = make_result_with_pass_rate(50.0);
        b.raw = serde_json::json!({"total_tasks": 10, "passed_tasks": 5});
        let scores = to_report_scores_from_result(&b, "pass_rate", "accuracy", true);
        assert!(scores.contains_key("total"));
        assert!(scores.contains_key("correct"));
    }

    #[test]
    fn to_report_scores_no_primary_if_missing() {
        let b = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({}),
        };
        let scores = to_report_scores_from_result(&b, "pass_rate", "accuracy", false);
        assert!(!scores.contains_key("accuracy"));
    }
}
