//! Unified parameterized benchmark for encode/decode string transformations.
//!
//! Replaces the individual base64, hex, morse_code, and reverse benchmark files.
//! All four share the same structure: take input, transform it, compare with expected.

use crate::benchmarks::Benchmark;
use crate::config;
use crate::config::Model;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// A single encode/decode test instance.
#[derive(Clone, Serialize, Deserialize)]
pub struct EncodeInstance {
    pub input: String,
    pub expected: String,
    pub is_encode: bool,
}

/// Shared state for the parameterized benchmark.
#[derive(Clone, Serialize, Deserialize)]
pub struct EncodeState {
    pub instances: Vec<EncodeInstance>,
    pub current_idx: usize,
    pub completed_ids: std::collections::HashSet<String>,
}

/// Configuration for a parameterized encode/decode benchmark instance.
#[derive(Clone)]
pub struct EncodeDecodeConfig {
    pub name: &'static str,
    pub display_name: &'static str,
    pub use_tools: bool,
    /// Always-succeeds encode function.
    pub encode_fn: fn(&str) -> String,
    /// Decode function (None for single-direction benchmarks like reverse).
    pub decode_fn: Option<fn(&str) -> Result<String>>,
    /// Prompt template for encode direction. `{input}` is replaced.
    pub encode_prompt: &'static str,
    /// Prompt template for decode direction. `{input}` is replaced.
    pub decode_prompt: &'static str,
    /// Normalize a response string before comparison.
    pub normalize: fn(&str) -> String,
    /// Default input words when no config override.
    pub default_words: &'static [&'static str],
    /// YAML config key for custom word list.
    pub config_key: &'static str,
    /// System prompt for tools variant.
    pub tool_system: Option<&'static str>,
    /// Tool definitions JSON for tools variant.
    pub tool_defs: Option<Vec<serde_json::Value>>,
    /// Tool name for encode action.
    pub tool_encode_name: Option<&'static str>,
    /// Tool name for decode action.
    pub tool_decode_name: Option<&'static str>,
    /// Parameter name for encode tool.
    pub tool_encode_param: Option<&'static str>,
    /// Parameter name for decode tool.
    pub tool_decode_param: Option<&'static str>,
}

/// The unified parameterized benchmark struct.
pub struct EncodeDecodeBenchmark {
    cfg: EncodeDecodeConfig,
    state: Mutex<EncodeState>,
}

impl EncodeDecodeBenchmark {
    pub fn new(cfg: EncodeDecodeConfig) -> Self {
        Self {
            cfg,
            state: Mutex::new(EncodeState {
                instances: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

impl Default for EncodeDecodeBenchmark {
    fn default() -> Self {
        // Unreachable — always constructed via new(). Satisfy trait bound.
        panic!("EncodeDecodeBenchmark must be constructed with new()")
    }
}

fn build_instances(
    words: &[String],
    encode_fn: fn(&str) -> String,
    decode_fn: Option<fn(&str) -> Result<String>>,
) -> Vec<EncodeInstance> {
    let mut instances = Vec::new();
    for word in words {
        let encoded = encode_fn(word);
        instances.push(EncodeInstance {
            input: word.clone(),
            expected: encoded.clone(),
            is_encode: true,
        });
        if let Some(_decode_fn) = decode_fn {
            instances.push(EncodeInstance {
                input: encoded,
                expected: word.clone(),
                is_encode: false,
            });
        }
    }
    instances
}

fn load_words(state: &mut EncodeState, config: &yaml_serde::Value, cfg: &EncodeDecodeConfig) {
    let custom = config::extract_string_vec(config, cfg.config_key);
    let num_samples = config::extract_usize(config, "num_samples");

    let words: Vec<String> =
        custom.unwrap_or_else(|| cfg.default_words.iter().map(|s| s.to_string()).collect());

    state.instances = build_instances(&words, cfg.encode_fn, cfg.decode_fn);

    if let Some(n) = num_samples
        && n < state.instances.len()
    {
        state.instances.truncate(n);
    }
    state.current_idx = 0;
    state.completed_ids.clear();
}

impl Benchmark for EncodeDecodeBenchmark {
    fn name(&self) -> &str {
        self.cfg.name
    }

    fn display_name(&self) -> &'static str {
        self.cfg.display_name
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::StringManipulation
    }

    fn supports_task_resume(&self) -> bool {
        true
    }

    fn load_completed_ids(&self, ids: &std::collections::HashSet<String>) -> usize {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let matched = ids.iter().filter(|id| {
            id.strip_prefix("task-")
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n < state.instances.len())
        }).count();
        state.completed_ids = ids.clone();
        matched
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        load_words(&mut state, config, &self.cfg);
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (instance, task_id) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if state.current_idx >= state.instances.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{}", idx)) {
                    state.current_idx += 1;
                    continue;
                }
                let instance = state.instances[idx].clone();
                state.current_idx += 1;
                break (instance, format!("task-{}", idx));
            }
        };

        if self.cfg.use_tools {
            self.execute_one_tools(model, tracker, &instance, &task_id)
        } else {
            self.execute_one_direct(model, tracker, &instance, &task_id)
        }
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        if self.cfg.use_tools {
            let scores = b.scores.clone();
            Ok(BenchmarkResult {
                scores,
                breakdowns: BTreeMap::new(),
                error_classification: BTreeMap::new(),
                artifacts: vec![],
                diagnostics: vec![crate::reports::model::Diagnostic {
                    level: "info".to_string(),
                    message: format!(
                        "{} (Tools): {} correct out of {}",
                        self.cfg.display_name,
                        b.raw
                            .get("passed_tasks")
                            .and_then(|v| v.as_i64())
                            .unwrap_or(0),
                        b.raw
                            .get("total_tasks")
                            .and_then(|v| v.as_i64())
                            .unwrap_or(0),
                    ),
                }],
                raw: b.raw.clone(),
            })
        } else {
            crate::shared::build_accuracy_report(b, self.cfg.display_name, "accuracy", None, None)
        }
    }
}

impl EncodeDecodeBenchmark {
    fn execute_one_direct(
        &self,
        model: &Model,
        tracker: &mut TokenTracker,
        instance: &EncodeInstance,
        task_id: &str,
    ) -> Result<Option<TaskResult>> {
        let prompt = if instance.is_encode {
            self.cfg.encode_prompt.replace("{input}", &instance.input)
        } else {
            self.cfg.decode_prompt.replace("{input}", &instance.input)
        };

        let response = tracker.chat_completion(&model.model_name, "", &prompt)?;
        let trimmed = response.trim();

        let pass = (self.cfg.normalize)(trimmed) == (self.cfg.normalize)(&instance.expected);

        let direction = if instance.is_encode {
            "encode"
        } else {
            "decode"
        };

        Ok(Some(
            TaskResult::new(
                task_id,
                pass,
                if pass { 1.0 } else { 0.0 },
                vec![direction.to_string()],
            )
            .with_metadata(Some(serde_json::json!({
                "input": instance.input,
                "expected": instance.expected,
                "direction": direction,
                "response": trimmed,
            }))),
        ))
    }

    fn execute_one_tools(
        &self,
        model: &Model,
        tracker: &mut TokenTracker,
        instance: &EncodeInstance,
        task_id: &str,
    ) -> Result<Option<TaskResult>> {
        let prompt = if instance.is_encode {
            self.cfg.encode_prompt.replace("{input}", &instance.input)
        } else {
            self.cfg.decode_prompt.replace("{input}", &instance.input)
        };

        let system = self
            .cfg
            .tool_system
            .unwrap_or("Use the provided tool to complete the task.");
        let tools = self.cfg.tool_defs.clone().unwrap_or_default();

        let (text, tool_calls) = tracker.chat_completion_with_tools(
            &model.model_name,
            system,
            &prompt,
            tools.clone(),
            None,
            false,
        )?;

        tracker.record_tool_calls(&tool_calls, &tools);

        let expected_normalized = (self.cfg.normalize)(&instance.expected);
        let mut pass = false;
        let mut tool_name = String::new();
        let mut tool_input = String::new();

        if let Some(tc) = tool_calls.first() {
            tool_name = tc.name.clone();
            let is_encode_call =
                Some(&tc.name) == self.cfg.tool_encode_name.map(|s| s.to_string()).as_ref();
            let param_name = if is_encode_call {
                self.cfg.tool_encode_param.unwrap_or("text")
            } else {
                self.cfg.tool_decode_param.unwrap_or("text")
            };

            if let Some(input) = tc.arguments.get(param_name).and_then(|v| v.as_str()) {
                tool_input = input.to_string();
                if is_encode_call {
                    let result = (self.cfg.encode_fn)(input);
                    tracker.append_tool_result(&tc.id, &result);
                    pass = (self.cfg.normalize)(&result) == expected_normalized;
                } else if let Some(decode_fn) = self.cfg.decode_fn
                    && let Ok(result) = decode_fn(input)
                {
                    tracker.append_tool_result(&tc.id, &result);
                    pass = (self.cfg.normalize)(&result) == expected_normalized;
                }
            }
        } else {
            let trimmed = text.trim();
            pass = (self.cfg.normalize)(trimmed) == expected_normalized;
        }

        let direction = if instance.is_encode {
            "encode"
        } else {
            "decode"
        };

        Ok(Some(
            TaskResult::new(
                task_id,
                pass,
                if pass { 1.0 } else { 0.0 },
                vec![direction.to_string()],
            )
            .with_metadata(Some(serde_json::json!({
                "input": instance.input,
                "expected": instance.expected,
                "direction": direction,
                "response": text.trim(),
                "tool_called": !tool_calls.is_empty(),
                "tool_name": tool_name,
                "tool_input": tool_input,
            }))),
        ))
    }
}

// ─── Benchmark-specific helpers ───────────────────────────────────────────────

// Base64
fn b64_encode(input: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(input.as_bytes())
}
fn b64_decode(input: &str) -> Result<String> {
    use base64::Engine;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(input.trim())
        .map_err(|e| anyhow::anyhow!(e))?;
    String::from_utf8(bytes).map_err(|e| anyhow::anyhow!(e))
}
fn identity(s: &str) -> String {
    s.to_string()
}

// Hex
fn hex_encode(input: &str) -> String {
    input
        .as_bytes()
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect()
}
fn hex_decode(input: &str) -> Result<String> {
    let input = input.trim().replace([' ', ':', '\n'], "");
    let input = input.strip_prefix("0x").unwrap_or(&input);
    let mut bytes = Vec::with_capacity(input.len() / 2);
    for i in (0..input.len()).step_by(2) {
        if i + 1 >= input.len() {
            return Err(anyhow::anyhow!("Odd-length hex string"));
        }
        let byte = u8::from_str_radix(&input[i..i + 2], 16)
            .map_err(|e| anyhow::anyhow!("Invalid hex: {}", e))?;
        bytes.push(byte);
    }
    String::from_utf8(bytes).map_err(|e| anyhow::anyhow!(e))
}
fn hex_normalize(s: &str) -> String {
    let t = s.trim().to_lowercase();
    t.replace([' ', ':', '\n'], "")
        .strip_prefix("0x")
        .unwrap_or(&t)
        .to_string()
}

// Morse
fn get_morse_dict() -> &'static std::collections::HashMap<char, &'static str> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static DICT: OnceLock<HashMap<char, &str>> = OnceLock::new();
    DICT.get_or_init(|| {
        HashMap::from([
            ('A', ".-"),
            ('B', "-..."),
            ('C', "-.-."),
            ('D', "-.."),
            ('E', "."),
            ('F', "..-."),
            ('G', "--."),
            ('H', "...."),
            ('I', ".."),
            ('J', ".---"),
            ('K', "-.-"),
            ('L', ".-.."),
            ('M', "--"),
            ('N', "-."),
            ('O', "---"),
            ('P', ".--."),
            ('Q', "--.-"),
            ('R', ".-."),
            ('S', "..."),
            ('T', "-"),
            ('U', "..-"),
            ('V', "...-"),
            ('W', ".--"),
            ('X', "-..-"),
            ('Y', "-.--"),
            ('Z', "--.."),
            ('0', "-----"),
            ('1', ".----"),
            ('2', "..---"),
            ('3', "...--"),
            ('4', "....-"),
            ('5', "....."),
            ('6', "-...."),
            ('7', "--..."),
            ('8', "---.."),
            ('9', "----."),
            (' ', "/"),
        ])
    })
}
fn morse_encode(input: &str) -> String {
    let dict = get_morse_dict();
    input
        .chars()
        .map(|c| {
            dict.get(&c.to_uppercase().next().unwrap_or(c))
                .copied()
                .unwrap_or("?")
        })
        .collect::<Vec<&str>>()
        .join(" ")
}
fn morse_decode(input: &str) -> Result<String> {
    let dict = get_morse_dict();
    let reverse: std::collections::HashMap<&str, char> =
        dict.iter().map(|(&ch, &code)| (code, ch)).collect();
    let result = input
        .split('/')
        .map(|word| {
            word.split_whitespace()
                .map(|code| reverse.get(code).copied().unwrap_or('?'))
                .collect::<String>()
        })
        .collect::<Vec<String>>()
        .join(" ");
    Ok(result)
}
fn morse_normalize(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<&str>>()
        .join(" ")
        .to_uppercase()
}

// Reverse
fn reverse_str(input: &str) -> String {
    input.chars().rev().collect()
}
fn ci_normalize(s: &str) -> String {
    s.trim().to_lowercase()
}

// Default word lists
static B64_WORDS: &[&str] = &[
    "hello",
    "world",
    "test data",
    "base64 encoding",
    "benchmark",
    "pelican",
    "moonwalk",
    "science machine",
    "learning language",
    "computer programming",
    "developer challenge",
    "function variable",
    "constant iterator",
    "generator callback",
    "promise recursive",
    "asynchronous polymorphic",
    "interface abstraction",
    "encapsulation inheritance",
    "composition dependency",
    "framework middleware",
    "singleton prototype",
    "observer factory",
    "strategy decorator",
    "adapter proxy facade",
    "bridge pattern",
];

static HEX_WORDS: &[&str] = &[
    "hello",
    "world",
    "test",
    "data",
    "hex",
    "encode",
    "decode",
    "pelican",
    "moonwalk",
    "benchmark",
    "science",
    "machine",
    "learning",
    "language",
    "computer",
    "developer",
    "challenge",
    "function",
    "variable",
    "constant",
    "iterator",
    "generator",
    "callback",
    "promise",
    "recursive",
];

static MORSE_WORDS: &[&str] = &[
    "HELLO", "WORLD", "TEST", "DATA", "CODE", "BENCH", "MARK", "REVERSE", "MORSE", "SIGNAL",
    "MESSAGE", "ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL", "INDIA",
    "JULIET", "KILO", "LIMA", "MIKE", "NOVEMBER", "OSCAR", "PAPA", "QUEBEC", "ROMEO", "SIERRA",
    "TANGO", "UNIFORM", "VICTOR", "WHISKEY", "XRAY", "YANKEE", "ZULU", "PELICAN", "MOONWALK",
    "SCIENCE", "MACHINE", "LEARNING",
];

static REVERSE_WORDS: &[&str] = &[
    "cat",
    "dog",
    "hello",
    "world",
    "test",
    "data",
    "reversed",
    "algorithm",
    "pelican",
    "moonwalk",
    "benchmark",
    "science",
    "machine",
    "learning",
    "language",
    "computer",
    "programming",
    "developer",
    "challenge",
    "difficulty",
    "function",
    "variable",
    "constant",
    "iterator",
    "generator",
    "callback",
    "promise",
    "recursive",
    "asynchronous",
    "polymorphic",
    "interface",
    "abstraction",
    "encapsulation",
    "inheritance",
    "composition",
    "dependency",
    "framework",
    "middleware",
    "singleton",
    "prototype",
    "observer",
    "factory",
    "strategy",
    "decorator",
    "adapter",
    "proxy",
    "facade",
    "bridge",
];

// ─── Factory functions for registry ──────────────────────────────────────────

pub fn base64_benchmark() -> EncodeDecodeBenchmark {
    EncodeDecodeBenchmark::new(EncodeDecodeConfig {
        name: "base64",
        display_name: "Base64 Encoding/Decoding",
        use_tools: false,
        encode_fn: b64_encode,
        decode_fn: Some(b64_decode),
        encode_prompt: "Base64 encode this text: '{input}'\nReturn only the base64 encoded string.",
        decode_prompt: "Base64 decode this string: '{input}'\nReturn only the decoded text.",
        normalize: identity,
        default_words: B64_WORDS,
        config_key: "text_samples",
        tool_system: None,
        tool_defs: None,
        tool_encode_name: None,
        tool_decode_name: None,
        tool_encode_param: None,
        tool_decode_param: None,
    })
}

pub fn base64_tools_benchmark() -> EncodeDecodeBenchmark {
    EncodeDecodeBenchmark::new(EncodeDecodeConfig {
        name: "base64_tools",
        display_name: "Base64 Encoding/Decoding (Tools)",
        use_tools: true,
        encode_fn: b64_encode,
        decode_fn: Some(b64_decode),
        encode_prompt: "Base64 encode this text: '{input}'",
        decode_prompt: "Base64 decode this string: '{input}'",
        normalize: identity,
        default_words: B64_WORDS,
        config_key: "text_samples",
        tool_system: Some(
            "You have tools to base64 encode and decode text. Use the appropriate tool to complete the task.",
        ),
        tool_defs: Some(vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "base64_encode",
                    "description": "Encode text to base64.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": { "type": "string", "description": "The text to encode" }
                        },
                        "required": ["text"]
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "base64_decode",
                    "description": "Decode base64 to text.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "encoded": { "type": "string", "description": "The base64 string to decode" }
                        },
                        "required": ["encoded"]
                    }
                }
            }),
        ]),
        tool_encode_name: Some("base64_encode"),
        tool_decode_name: Some("base64_decode"),
        tool_encode_param: Some("text"),
        tool_decode_param: Some("encoded"),
    })
}

pub fn hex_benchmark() -> EncodeDecodeBenchmark {
    EncodeDecodeBenchmark::new(EncodeDecodeConfig {
        name: "hex",
        display_name: "Hex Encoding/Decoding",
        use_tools: false,
        encode_fn: hex_encode,
        decode_fn: Some(hex_decode),
        encode_prompt: "Convert this text to hex encoding: '{input}'\nReturn only the hex string (lowercase, no spaces).",
        decode_prompt: "Convert this hex string to text: '{input}'\nReturn only the decoded text.",
        normalize: hex_normalize,
        default_words: HEX_WORDS,
        config_key: "text_samples",
        tool_system: None,
        tool_defs: None,
        tool_encode_name: None,
        tool_decode_name: None,
        tool_encode_param: None,
        tool_decode_param: None,
    })
}

pub fn hex_tools_benchmark() -> EncodeDecodeBenchmark {
    EncodeDecodeBenchmark::new(EncodeDecodeConfig {
        name: "hex_tools",
        display_name: "Hex Encoding/Decoding (Tools)",
        use_tools: true,
        encode_fn: hex_encode,
        decode_fn: Some(hex_decode),
        encode_prompt: "Convert this text to hex encoding: '{input}'",
        decode_prompt: "Convert this hex string to text: '{input}'",
        normalize: hex_normalize,
        default_words: HEX_WORDS,
        config_key: "text_samples",
        tool_system: Some(
            "You have tools to hex encode and decode text. Use the appropriate tool to complete the task.",
        ),
        tool_defs: Some(vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "hex_encode",
                    "description": "Encode text to hex string.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": { "type": "string", "description": "The text to encode" }
                        },
                        "required": ["text"]
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "hex_decode",
                    "description": "Decode hex string to text.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "hex_string": { "type": "string", "description": "The hex string to decode" }
                        },
                        "required": ["hex_string"]
                    }
                }
            }),
        ]),
        tool_encode_name: Some("hex_encode"),
        tool_decode_name: Some("hex_decode"),
        tool_encode_param: Some("text"),
        tool_decode_param: Some("hex_string"),
    })
}

pub fn morse_benchmark() -> EncodeDecodeBenchmark {
    EncodeDecodeBenchmark::new(EncodeDecodeConfig {
        name: "morse_code",
        display_name: "Morse Code Translation",
        use_tools: false,
        encode_fn: morse_encode,
        decode_fn: Some(morse_decode),
        encode_prompt: "Convert this text to Morse code: '{input}'\nReturn only the Morse code.",
        decode_prompt: "Convert this Morse code to text: '{input}'\nReturn only the text.",
        normalize: morse_normalize,
        default_words: MORSE_WORDS,
        config_key: "text_samples",
        tool_system: None,
        tool_defs: None,
        tool_encode_name: None,
        tool_decode_name: None,
        tool_encode_param: None,
        tool_decode_param: None,
    })
}

pub fn morse_tools_benchmark() -> EncodeDecodeBenchmark {
    EncodeDecodeBenchmark::new(EncodeDecodeConfig {
        name: "morse_code_tools",
        display_name: "Morse Code Translation (Tools)",
        use_tools: true,
        encode_fn: morse_encode,
        decode_fn: Some(morse_decode),
        encode_prompt: "Convert this text to Morse code: '{input}'",
        decode_prompt: "Convert this Morse code to text: '{input}'",
        normalize: morse_normalize,
        default_words: MORSE_WORDS,
        config_key: "text_samples",
        tool_system: Some(
            "You have tools to encode text to Morse code and decode Morse code to text. Use the appropriate tool to complete the task.",
        ),
        tool_defs: Some(vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "encode_morse",
                    "description": "Encode text to Morse code.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": { "type": "string", "description": "The text to encode" }
                        },
                        "required": ["text"]
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "decode_morse",
                    "description": "Decode Morse code to text.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "morse": { "type": "string", "description": "The Morse code to decode" }
                        },
                        "required": ["morse"]
                    }
                }
            }),
        ]),
        tool_encode_name: Some("encode_morse"),
        tool_decode_name: Some("decode_morse"),
        tool_encode_param: Some("text"),
        tool_decode_param: Some("morse"),
    })
}

pub fn reverse_benchmark() -> EncodeDecodeBenchmark {
    EncodeDecodeBenchmark::new(EncodeDecodeConfig {
        name: "reverse",
        display_name: "Reverse Writing",
        use_tools: false,
        encode_fn: reverse_str,
        decode_fn: None, // single direction
        encode_prompt: "Write the word '{input}' in reverse.",
        decode_prompt: "", // unused
        normalize: ci_normalize,
        default_words: REVERSE_WORDS,
        config_key: "words",
        tool_system: None,
        tool_defs: None,
        tool_encode_name: None,
        tool_decode_name: None,
        tool_encode_param: None,
        tool_decode_param: None,
    })
}

pub fn reverse_tools_benchmark() -> EncodeDecodeBenchmark {
    EncodeDecodeBenchmark::new(EncodeDecodeConfig {
        name: "reverse_tools",
        display_name: "Reverse Writing (Tools)",
        use_tools: true,
        encode_fn: reverse_str,
        decode_fn: None,
        encode_prompt: "Reverse the following word: '{input}'",
        decode_prompt: "",
        normalize: ci_normalize,
        default_words: REVERSE_WORDS,
        config_key: "words",
        tool_system: Some("You have a tool to reverse strings. Use it to complete the task."),
        tool_defs: Some(vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "reverse_string",
                "description": "Reverse the given string character by character.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input": { "type": "string", "description": "The string to reverse" }
                    },
                    "required": ["input"]
                }
            }
        })]),
        tool_encode_name: Some("reverse_string"),
        tool_decode_name: None,
        tool_encode_param: Some("input"),
        tool_decode_param: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip() {
        assert_eq!(b64_encode("hello"), "aGVsbG8=");
        assert_eq!(b64_decode("aGVsbG8=").unwrap(), "hello");
    }

    #[test]
    fn hex_round_trip() {
        assert_eq!(hex_encode("hello"), "68656c6c6f");
        assert_eq!(hex_decode("68656c6c6f").unwrap(), "hello");
    }

    #[test]
    fn hex_normalize_strips_prefix() {
        assert_eq!(hex_normalize("0x6865 6c6c6f"), "68656c6c6f");
    }

    #[test]
    fn morse_round_trip() {
        assert_eq!(morse_encode("HELLO"), ".... . .-.. .-.. ---");
        assert_eq!(morse_decode(".... . .-.. .-.. ---").unwrap(), "HELLO");
    }

    #[test]
    fn reverse_basic() {
        assert_eq!(reverse_str("hello"), "olleh");
    }

    #[test]
    fn build_instances_encode_only() {
        let words = vec!["hi".to_string()];
        let insts = build_instances(&words, b64_encode, None);
        assert_eq!(insts.len(), 1);
        assert!(insts[0].is_encode);
        assert_eq!(insts[0].expected, "aGk=");
    }

    #[test]
    fn build_instances_encode_decode() {
        let words = vec!["hi".to_string()];
        let insts = build_instances(&words, b64_encode, Some(b64_decode));
        assert_eq!(insts.len(), 2);
        assert!(insts[0].is_encode);
        assert!(!insts[1].is_encode);
        assert_eq!(insts[1].input, "aGk=");
        assert_eq!(insts[1].expected, "hi");
    }

    #[test]
    fn state_serializes() {
        let state = EncodeState {
            instances: vec![EncodeInstance {
                input: "test".into(),
                expected: "dGVzdA==".into(),
                is_encode: true,
            }],
            current_idx: 0,
            completed_ids: std::collections::HashSet::new(),
        };
        let json = serde_json::to_string(&state).unwrap();
        let back: EncodeState = serde_json::from_str(&json).unwrap();
        assert_eq!(back.instances.len(), 1);
    }

    // ── Edge-case tests ported from the old base64/hex/morse_code/reverse files ──

    #[test]
    fn base64_rejects_invalid_input() {
        assert!(b64_decode("###not valid base64###").is_err());
    }

    #[test]
    fn base64_empty_round_trip() {
        assert_eq!(b64_encode(""), "");
        assert_eq!(b64_decode("").unwrap(), "");
    }

    #[test]
    fn hex_decode_rejects_odd_length() {
        assert!(hex_decode("6865c").is_err());
    }

    #[test]
    fn hex_decode_rejects_invalid_digits() {
        assert!(hex_decode("zz").is_err());
    }

    #[test]
    fn hex_decode_tolerates_spaces() {
        assert_eq!(hex_decode("41 42").unwrap(), "AB");
    }

    #[test]
    fn morse_unknown_char_falls_back_to_question() {
        // Characters not in the table map to '?'.
        assert_eq!(morse_encode("hi#"), ".... .. ?");
    }

    #[test]
    fn morse_round_trip_mixed_case() {
        let encoded = morse_encode("Hello World");
        assert_eq!(morse_decode(&encoded).unwrap(), "HELLO WORLD");
    }

    #[test]
    fn reverse_is_case_sensitive() {
        // Scoring compares case-insensitively, but the reversal itself is exact.
        assert_eq!(reverse_str("Hello"), "olleH");
    }

    #[test]
    fn reverse_handles_unicode_scalars() {
        assert_eq!(reverse_str("héllo"), "olléh");
    }

    // ── Identity / parameterization tests for the unified benchmark ──

    #[test]
    fn base64_benchmark_reports_identity() {
        let b = base64_benchmark();
        assert_eq!(b.name(), "base64");
        assert_eq!(b.display_name(), "Base64 Encoding/Decoding");
        assert_eq!(b.category(), BenchmarkCategory::StringManipulation);
    }

    #[test]
    fn hex_benchmark_reports_identity() {
        let b = hex_benchmark();
        assert_eq!(b.name(), "hex");
        assert_eq!(b.display_name(), "Hex Encoding/Decoding");
    }

    #[test]
    fn morse_benchmark_reports_identity() {
        let b = morse_benchmark();
        assert_eq!(b.name(), "morse_code");
        assert_eq!(b.display_name(), "Morse Code Translation");
    }

    #[test]
    fn reverse_benchmark_reports_identity() {
        let b = reverse_benchmark();
        assert_eq!(b.name(), "reverse");
        assert_eq!(b.display_name(), "Reverse Writing");
    }

    #[test]
    fn tools_variants_report_tools_suffix_names() {
        assert_eq!(base64_tools_benchmark().name(), "base64_tools");
        assert_eq!(hex_tools_benchmark().name(), "hex_tools");
        assert_eq!(morse_tools_benchmark().name(), "morse_code_tools");
        assert_eq!(reverse_tools_benchmark().name(), "reverse_tools");
    }

    #[test]
    fn reverse_is_single_direction_only() {
        // Reverse has no decode_fn, so build_instances yields only encode tasks.
        let words = vec!["abc".to_string()];
        let insts = build_instances(&words, reverse_str, None);
        assert_eq!(insts.len(), 1);
        assert!(insts[0].is_encode);
        assert_eq!(insts[0].expected, "cba");
    }

    #[test]
    fn hex_normalize_lowercases_and_strips_prefix() {
        assert_eq!(hex_normalize("0X6865 6C6C6F"), "68656c6c6f");
        assert_eq!(hex_normalize("AB"), "ab");
    }

    #[test]
    fn ci_normalize_trims_and_lowercases() {
        assert_eq!(ci_normalize("  HELLO  "), "hello");
        assert_eq!(ci_normalize("WoRlD"), "world");
    }
}
