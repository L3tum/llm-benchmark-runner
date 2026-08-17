use crate::benchmarks::Benchmark;
use crate::config;
use crate::config::Model;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// Hex encoding/decoding benchmark.
/// Direct prompt variant.
pub struct HexBenchmark {
    state: Mutex<HexState>,
}

/// Hex encoding/decoding benchmark using tools.
/// Tool-calling variant.
pub struct HexToolsBenchmark {
    state: Mutex<HexState>,
}

#[derive(Clone, Serialize, Deserialize)]
struct HexState {
    instances: Vec<HexInstance>,
    current_idx: usize,
}

#[derive(Clone, Serialize, Deserialize)]
struct HexInstance {
    plaintext: String,
    hex_encoded: String,
    direction: HexDirection,
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
enum HexDirection {
    Encode,
    Decode,
}

const DEFAULT_PLAINTEXTS: &[&str] = &[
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

impl Default for HexBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(HexState {
                instances: Vec::new(),
                current_idx: 0,
            }),
        }
    }
}

impl Default for HexToolsBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(HexState {
                instances: Vec::new(),
                current_idx: 0,
            }),
        }
    }
}

fn hex_encode(input: &str) -> String {
    input
        .as_bytes()
        .iter()
        .map(|b| format!("{:02x}", b))
        .collect()
}

fn hex_decode(input: &str) -> Result<String> {
    let input = input.trim().replace(" ", "");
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

fn build_instances(text_list: &[String]) -> Vec<HexInstance> {
    let mut instances = Vec::new();
    for text in text_list {
        let hex_encoded = hex_encode(text);
        instances.push(HexInstance {
            plaintext: text.clone(),
            hex_encoded: hex_encoded.clone(),
            direction: HexDirection::Encode,
        });
        instances.push(HexInstance {
            plaintext: text.clone(),
            hex_encoded,
            direction: HexDirection::Decode,
        });
    }
    instances
}

/// Typed config for the hex benchmark. Migrated from manual `extract_*` helpers
/// to `extract_typed` so missing/misspelled keys don't silently produce `None`.
#[derive(Deserialize)]
struct HexConfig {
    #[serde(default)]
    text_samples: Option<Vec<String>>,
    #[serde(default)]
    num_samples: Option<usize>,
}

fn load_config(state: &mut HexState, config: &yaml_serde::Value) {
    let cfg: Option<HexConfig> = config::extract_typed(config);
    let custom_texts = cfg.as_ref().and_then(|c| c.text_samples.clone());
    let num_samples = cfg.as_ref().and_then(|c| c.num_samples);

    let text_list =
        custom_texts.unwrap_or_else(|| DEFAULT_PLAINTEXTS.iter().map(|s| s.to_string()).collect());

    state.instances = build_instances(&text_list);

    if let Some(n) = num_samples
        && n < state.instances.len()
    {
        state.instances.truncate(n);
    }
    state.current_idx = 0;
}

impl Benchmark for HexBenchmark {
    fn name(&self) -> &str {
        "hex"
    }

    fn display_name(&self) -> &'static str {
        "Hex Encoding/Decoding"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::StringManipulation
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        load_config(
            &mut self.state.lock().unwrap_or_else(|p| p.into_inner()),
            config,
        );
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
            if state.current_idx >= state.instances.len() {
                return Ok(None);
            }
            let instance = state.instances[state.current_idx].clone();
            let idx = state.current_idx;
            state.current_idx += 1;
            (instance, format!("task-{}", idx))
        };

        let (prompt, expected) = match instance.direction {
            HexDirection::Encode => (
                format!(
                    "Convert this text to hex encoding: '{}'\nReturn only the hex string (lowercase, no spaces).",
                    instance.plaintext
                ),
                instance.hex_encoded.clone(),
            ),
            HexDirection::Decode => (
                format!(
                    "Convert this hex string to text: '{}'\nReturn only the decoded text.",
                    instance.hex_encoded
                ),
                instance.plaintext.clone(),
            ),
        };

        let response = tracker.chat_completion(&model.model_name, "", &prompt)?;
        let trimmed = response.trim().to_lowercase();

        // Normalize: remove spaces, colons, 0x prefix
        let normalized = trimmed
            .replace([' ', ':', '\n'], "")
            .strip_prefix("0x")
            .unwrap_or(&trimmed)
            .to_string();
        let pass = normalized == expected;

        let direction = match instance.direction {
            HexDirection::Encode => "encode",
            HexDirection::Decode => "decode",
        };

        Ok(Some(
            TaskResult::new(
                task_id,
                pass,
                if pass { 1.0 } else { 0.0 },
                vec![direction.to_string()],
            )
            .with_metadata(Some(serde_json::json!({
                "plaintext": instance.plaintext,
                "hex_encoded": instance.hex_encoded,
                "direction": direction,
                "response": trimmed,
                "expected": expected,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(b, "Hex", "accuracy", None, None)
    }
}

impl Benchmark for HexToolsBenchmark {
    fn name(&self) -> &str {
        "hex_tools"
    }

    fn display_name(&self) -> &'static str {
        "Hex Encoding/Decoding (Tools)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::StringManipulation
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        load_config(
            &mut self.state.lock().unwrap_or_else(|p| p.into_inner()),
            config,
        );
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
            if state.current_idx >= state.instances.len() {
                return Ok(None);
            }
            let instance = state.instances[state.current_idx].clone();
            let idx = state.current_idx;
            state.current_idx += 1;
            (instance, format!("task-{}", idx))
        };

        let system = "You have tools to hex encode and decode text. Use the appropriate tool to complete the task.";

        let tools: Vec<serde_json::Value> = vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "hex_encode",
                    "description": "Encode text to hex string.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {
                                "type": "string",
                                "description": "The text to encode"
                            }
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
                            "hex_string": {
                                "type": "string",
                                "description": "The hex string to decode"
                            }
                        },
                        "required": ["hex_string"]
                    }
                }
            }),
        ];

        let (prompt, expected) = match instance.direction {
            HexDirection::Encode => (
                format!(
                    "Convert this text to hex encoding: '{}'",
                    instance.plaintext
                ),
                instance.hex_encoded.clone(),
            ),
            HexDirection::Decode => (
                format!(
                    "Convert this hex string to text: '{}'",
                    instance.hex_encoded
                ),
                instance.plaintext.clone(),
            ),
        };

        let (text, tool_calls) = tracker.chat_completion_with_tools(
            &model.model_name,
            system,
            &prompt,
            tools.clone(),
            None,
            false,
        )?;

        tracker.record_tool_calls(&tool_calls, &tools);

        let mut pass = false;
        let mut tool_name = String::new();
        let mut tool_input = String::new();

        if let Some(tc) = tool_calls.first() {
            tool_name = tc.name.clone();
            match tc.name.as_str() {
                "hex_encode" => {
                    if let Some(input) = tc.arguments.get("text").and_then(|v| v.as_str()) {
                        tool_input = input.to_string();
                        let encoded = hex_encode(input);
                        tracker.append_tool_result(&tc.id, &encoded);
                        pass = encoded == expected;
                    }
                }
                "hex_decode" => {
                    if let Some(input) = tc.arguments.get("hex_string").and_then(|v| v.as_str()) {
                        tool_input = input.to_string();
                        if let Ok(decoded) = hex_decode(input) {
                            tracker.append_tool_result(&tc.id, &decoded);
                            pass = decoded == expected;
                        }
                    }
                }
                _ => {}
            }
        } else {
            let trimmed = text.trim().to_lowercase();
            let normalized = trimmed
                .replace([' ', ':', '\n'], "")
                .strip_prefix("0x")
                .unwrap_or(&trimmed)
                .to_string();
            pass = normalized == expected;
        }

        let direction = match instance.direction {
            HexDirection::Encode => "encode",
            HexDirection::Decode => "decode",
        };

        Ok(Some(
            TaskResult::new(
                task_id,
                pass,
                if pass { 1.0 } else { 0.0 },
                vec![direction.to_string()],
            )
            .with_metadata(Some(serde_json::json!({
                "plaintext": instance.plaintext,
                "hex_encoded": instance.hex_encoded,
                "direction": direction,
                "response": text.trim(),
                "expected": expected,
                "tool_called": !tool_calls.is_empty(),
                "tool_name": tool_name,
                "tool_input": tool_input,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let scores = b.scores.clone();

        Ok(BenchmarkResult {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![crate::reports::model::Diagnostic {
                level: "info".to_string(),
                message: format!(
                    "Hex (Tools): {} correct out of {}",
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_encode_round_trip() {
        assert_eq!(hex_encode("hello"), "68656c6c6f");
        assert_eq!(hex_encode(""), "");
        assert_eq!(hex_encode("AB"), "4142");
    }

    #[test]
    fn hex_decode_round_trip() {
        assert_eq!(hex_decode("68656c6c6f").unwrap(), "hello");
        assert_eq!(hex_decode("").unwrap(), "");
        assert_eq!(hex_decode("41 42").unwrap(), "AB"); // spaces tolerated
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
    fn build_instances_pairs_encode_and_decode() {
        let texts = vec!["xy".to_string(), "hello".to_string()];
        let inst = build_instances(&texts);
        assert_eq!(inst.len(), 4);
        let enc = inst
            .iter()
            .find(|i| i.plaintext == "xy" && i.direction == HexDirection::Encode)
            .unwrap();
        assert_eq!(enc.hex_encoded, "7879");
    }
}
