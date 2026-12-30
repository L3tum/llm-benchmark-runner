use crate::benchmarks::Benchmark;
use crate::config;
use crate::config::Model;
use crate::shared::{Artifact, BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// SVG generation: flamingo moonwalking on a beach.
pub struct SvgMoonwalkBenchmark {
    state: Mutex<SvgState>,
}

/// SVG generation: pelican riding a bike.
pub struct SvgBikeBenchmark {
    state: Mutex<SvgState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct SvgState {
    done: bool,
    output_dir: PathBuf,
    #[serde(default)]
    run_id: String,
}

static NEXT_SVG_RUN: AtomicU64 = AtomicU64::new(0);

fn svg_run_id(config: &yaml_serde::Value) -> String {
    for key in ["run_id", "run_name"] {
        if let Some(value) = config::extract_string(config, key)
            && !value.trim().is_empty()
        {
            return value;
        }
    }
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    let sequence = NEXT_SVG_RUN.fetch_add(1, Ordering::Relaxed);
    format!("run-{}-{timestamp}-{sequence}", std::process::id())
}

fn svg_path_component(value: &str) -> String {
    let component: String = value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let component = if component.is_empty() || component == "." || component == ".." {
        "unknown".to_string()
    } else {
        component
    };
    if component == value {
        return component;
    }

    // Sanitization alone can map different model/run names to the same
    // directory (for example `a/b` and `a?b`).  Retain a stable digest when
    // escaping was necessary so those artifacts cannot collide.
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    format!("{}-{:016x}", component, hasher.finish())
}

fn svg_output_path(output_dir: &Path, run_id: &str, model_name: &str, filename: &str) -> PathBuf {
    let run_id = if run_id.is_empty() { "run" } else { run_id };
    output_dir
        .join(svg_path_component(run_id))
        .join(svg_path_component(model_name))
        .join(filename)
}

fn configure_svg_state(state: &mut SvgState, config: &yaml_serde::Value) -> Result<()> {
    let output_dir =
        config::extract_string(config, "output_dir").unwrap_or_else(|| "output".to_string());
    let output_dir = PathBuf::from(output_dir);
    let explicit_run_id = ["run_id", "run_name"].into_iter().find_map(|key| {
        config::extract_string(config, key).filter(|value| !value.trim().is_empty())
    });
    let reuse_run_id =
        explicit_run_id.is_none() && !state.run_id.is_empty() && state.output_dir == output_dir;
    state.done = false;
    state.output_dir = output_dir;
    state.run_id = match explicit_run_id {
        Some(run_id) => run_id,
        None if reuse_run_id => state.run_id.clone(),
        None => svg_run_id(config),
    };
    fs::create_dir_all(&state.output_dir)?;
    Ok(())
}

const MOONWALK_PROMPT: &str = r"Generate a valid SVG image of a flamingo moonwalking on a beach. The SVG should include:
- A flamingo with pink feathers and long legs
- The flamingo in a moonwalking pose (one leg forward, one back)
- A beach scene with sand and ocean in the background
- A sunset or daytime sky

The SVG must be well-formed XML, use viewBox, and render correctly. Output ONLY the SVG code, nothing else.";

const BIKE_PROMPT: &str = r"Generate a valid SVG image of a pelican riding a bicycle. The SVG should include:
- A pelican with a large beak/pouch
- A bicycle with two wheels, handlebars, and frame
- The pelican positioned as if riding the bike
- A simple background (road, sky, or grass)

The SVG must be well-formed XML, use viewBox, and render correctly. Output ONLY the SVG code, nothing else.";

macro_rules! impl_svg_benchmark {
    ($ty:ty, $name:literal, $display:literal, $prompt:expr, $filename:literal) => {
        impl Default for $ty {
            fn default() -> Self {
                Self {
                    state: Mutex::new(SvgState {
                        done: false,
                        output_dir: PathBuf::from("output"),
                        run_id: String::new(),
                    }),
                }
            }
        }

        impl Benchmark for $ty {
            fn name(&self) -> &str {
                $name
            }

            fn display_name(&self) -> &'static str {
                $display
            }

            fn category(&self) -> BenchmarkCategory {
                BenchmarkCategory::Creative
            }

            fn task_count(&self) -> Option<usize> {
                Some(1)
            }

            fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
                let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                // Re-arm for each model while retaining the configured run context.
                configure_svg_state(&mut state, config)
            }

            fn sample_tasks(&self, limit: usize) -> Result<()> {
                if limit == 0 {
                    let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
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

                let response = tracker.chat_completion(&model.model_name, "", $prompt)?;
                let svg_content = extract_svg(&response);

                let (output_dir, run_id) = {
                    let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    (state.output_dir.clone(), state.run_id.clone())
                };
                let model_name = if model.model_name.trim().is_empty() {
                    &model.display_name
                } else {
                    &model.model_name
                };
                let svg_path = svg_output_path(
                    &output_dir,
                    &run_id,
                    model_name,
                    $filename,
                );
                if let Some(parent) = svg_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&svg_path, &svg_content)?;

                let is_valid = validate_svg(&svg_content);
                let pass = is_valid;

                Ok(Some(
                    TaskResult::new("task-0", pass, if pass { 1.0 } else { 0.0 }, vec![]).with_metadata(
                        Some(serde_json::json!({
                            "valid_svg": is_valid,
                            "svg_length": svg_content.len(),
                            "svg_path": svg_path.to_string_lossy().to_string(),
                        })),
                    ),
                ))
            }

            fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
                let mut result = crate::shared::build_accuracy_report(
                    b,
                    $display,
                    "accuracy",
                    None,
                    None,
                )?;

                // Restore SVG artifact link from per-task metadata
                if let Some(svg_path) = b
                    .raw
                    .get("per_task")
                    .and_then(|v| v.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|t| t.get("metadata"))
                    .and_then(|m| m.get("svg_path"))
                    .and_then(|v| v.as_str())
                    && std::path::Path::new(svg_path).exists()
                {
                    result.artifacts.push(Artifact {
                        label: "SVG Output".to_string(),
                        path: svg_path.to_string(),
                        kind: "svg".to_string(),
                    });
                }

                Ok(result)
            }
        }
    };
}

impl_svg_benchmark!(
    SvgMoonwalkBenchmark,
    "svg_moonwalk",
    "SVG: Flamingo Moonwalking",
    MOONWALK_PROMPT,
    "flamingo_moonwalk.svg"
);
impl_svg_benchmark!(
    SvgBikeBenchmark,
    "svg_bike",
    "SVG: Pelican Riding a Bike",
    BIKE_PROMPT,
    "pelican_bike.svg"
);

/// Extract SVG content from a response, handling markdown code blocks.
fn extract_svg(response: &str) -> String {
    if let Some(start) = response.find("```") {
        let after_backticks = &response[start + 3..];
        let after_lang = if let Some(newline) = after_backticks.find('\n') {
            &after_backticks[newline + 1..]
        } else {
            after_backticks
        };

        if let Some(end) = after_lang.rfind("```") {
            return after_lang[..end].trim().to_string();
        }
    }

    if let Some(start) = response.find("<svg") {
        let from_svg = &response[start..];
        if let Some(end) = from_svg.find("</svg>") {
            return from_svg[..end + 6].to_string();
        }
    }

    response.trim().to_string()
}

/// Validate that the SVG is well-formed XML using quick-xml.
fn validate_svg(svg: &str) -> bool {
    let trimmed = svg.trim();

    if !trimmed.starts_with("<svg") {
        return false;
    }

    if !trimmed.ends_with("</svg>") {
        return false;
    }

    // Parse with quick-xml reader to check well-formedness
    let mut reader = quick_xml::Reader::from_str(trimmed);
    let mut valid = true;
    let mut depth = 0i32;
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Start(_)) => {
                depth += 1;
            }
            // Self-closing tags (Empty) do not change nesting depth.
            Ok(quick_xml::events::Event::Empty(_)) => {}
            Ok(quick_xml::events::Event::End(_)) => {
                depth -= 1;
            }
            Ok(quick_xml::events::Event::Eof) => break,
            Ok(_) => {}
            Err(_) => {
                valid = false;
                break;
            }
        }
    }
    valid && depth == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::{BenchmarkResult, TaskResult};

    #[test]
    fn svg_artifact_paths_are_run_and_model_scoped() {
        let tmp = tempfile::tempdir().unwrap();
        let first = svg_output_path(
            tmp.path(),
            "run/one",
            "provider/model-a",
            "flamingo_moonwalk.svg",
        );
        let second = svg_output_path(
            tmp.path(),
            "run/one",
            "provider/model-b",
            "flamingo_moonwalk.svg",
        );
        let other_run = svg_output_path(
            tmp.path(),
            "run/two",
            "provider/model-a",
            "flamingo_moonwalk.svg",
        );
        assert_ne!(first, second);
        assert_ne!(first, other_run);
        assert_ne!(
            svg_output_path(tmp.path(), "run", "a/b", "x.svg"),
            svg_output_path(tmp.path(), "run", "a?b", "x.svg")
        );
        for (path, contents) in [
            (&first, "first"),
            (&second, "second"),
            (&other_run, "third"),
        ] {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, contents).unwrap();
        }
        assert_eq!(fs::read_to_string(first).unwrap(), "first");
        assert_eq!(fs::read_to_string(second).unwrap(), "second");
        assert_eq!(fs::read_to_string(other_run).unwrap(), "third");
    }

    #[test]
    fn test_extract_svg_raw_svg() {
        let input = "<svg xmlns='http://www.w3.org/2000/svg'>\n  <rect/>\n</svg>";
        let result = extract_svg(input);
        assert!(result.starts_with("<svg"));
        assert!(result.ends_with("</svg>"));
    }

    #[test]
    fn test_extract_svg_from_markdown_code_block() {
        let input = "```xml\n<svg viewBox='0 0 100 100'><circle/></svg>\n```";
        let result = extract_svg(input);
        assert!(result.starts_with("<svg"));
        assert!(result.ends_with("</svg>"));
        assert!(!result.contains("```"));
    }

    #[test]
    fn test_extract_svg_with_prefix_and_suffix() {
        let input = "Here is your SVG:\n<svg><line/></svg>\nHope this works!";
        let result = extract_svg(input);
        assert!(result.starts_with("<svg"));
        assert!(result.ends_with("</svg>"));
        assert!(!result.contains("Here is"));
    }

    #[test]
    fn test_extract_svg_fallback_to_trim() {
        let input = "   no svg tags here   ";
        let result = extract_svg(input);
        assert_eq!(result, "no svg tags here");
    }

    #[test]
    fn test_extract_svg_partial_match() {
        let input = "<svg width='100'><circle/></svg><svg><extra/></svg>";
        let result = extract_svg(input);
        // extract_svg captures up to the FIRST </svg>
        assert!(result.starts_with("<svg"));
        assert!(result.ends_with("</svg>"));
        assert!(!result.contains("<extra/>"));
    }

    #[test]
    fn test_validate_svg_valid() {
        assert!(validate_svg("<svg><rect/></svg>"));
    }

    #[test]
    fn test_validate_svg_valid_with_viewbox() {
        let svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><rect x='10' y='10' width='80' height='80'/></svg>";
        assert!(validate_svg(svg));
    }

    #[test]
    fn test_validate_svg_missing_closing() {
        // Missing </rect> -> unbalanced (depth != 0)
        assert!(!validate_svg("<svg><rect></svg>"));
    }

    #[test]
    fn test_validate_svg_not_starting_with_svg() {
        assert!(!validate_svg("<html><svg></svg></html>"));
    }

    #[test]
    fn test_validate_svg_not_ending_with_close_svg() {
        assert!(!validate_svg("<svg><rect/></g>"));
    }

    #[test]
    fn test_validate_svg_empty() {
        assert!(!validate_svg(""));
    }

    #[test]
    fn test_validate_svg_unbalanced_tags() {
        // extra open tag
        assert!(!validate_svg("<svg><g><rect/></svg>"));
    }

    #[test]
    fn test_validate_svg_self_closing_tags() {
        let svg = "<svg><rect/><line/><circle/></svg>";
        // Self-closing (Empty) tags do not change nesting depth, so this is valid.
        assert!(validate_svg(svg));
    }

    #[test]
    fn test_svg_moonwalk_to_report_result() {
        let bench = SvgMoonwalkBenchmark::default();
        let tasks = vec![TaskResult::new("task-0", true, 1.0, vec![])];
        let br = BenchmarkResult::from_task_results(tasks);

        let result = bench.to_report_result(&br).unwrap();

        // Unified helper produces "accuracy" score (pass_rate as percent)
        let accuracy = result.scores.get("accuracy").unwrap();
        assert!(accuracy.primary);
        assert!(accuracy.higher_is_better.is_some_and(|v| v));
    }

    #[test]
    fn test_svg_bike_to_report_result() {
        let bench = SvgBikeBenchmark::default();
        let tasks = vec![TaskResult::new("task-0", false, 0.0, vec![])];
        let br = BenchmarkResult::from_task_results(tasks);

        let result = bench.to_report_result(&br).unwrap();

        let accuracy = result.scores.get("accuracy").unwrap();
        assert_eq!(accuracy.value, crate::shared::ScoreValue::Float(0.0));
    }

    #[test]
    fn test_svg_to_report_result_scores() {
        let bench = SvgMoonwalkBenchmark::default();
        let tasks = vec![TaskResult::new("task-0", true, 1.0, vec![])];
        let br = BenchmarkResult::from_task_results(tasks);

        let result = bench.to_report_result(&br).unwrap();

        // Unified helper produces accuracy, total, and correct scores
        assert!(result.scores.contains_key("accuracy"));
        assert!(result.scores.contains_key("total"));
        assert!(result.scores.contains_key("correct"));
    }

    #[test]
    fn rearm_reuses_run_id_only_for_the_same_output_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let config: yaml_serde::Value =
            yaml_serde::from_str(&format!("output_dir: {}", tmp.path().display())).unwrap();
        let bench = SvgMoonwalkBenchmark::default();
        bench.pre_execute(&config).unwrap();
        let first = bench.state.lock().unwrap().run_id.clone();
        assert!(!first.is_empty());
        bench.pre_execute(&config).unwrap();
        assert_eq!(bench.state.lock().unwrap().run_id, first);

        let other = tempfile::tempdir().unwrap();
        let other_config: yaml_serde::Value =
            yaml_serde::from_str(&format!("output_dir: {}", other.path().display())).unwrap();
        bench.pre_execute(&other_config).unwrap();
        assert_ne!(bench.state.lock().unwrap().run_id, first);
    }

    #[test]
    fn pre_execute_rearm_resets_single_task_cursor() {
        // Moonwalk: re-arming (what run_model does per model) must make the
        // task available again for the next model.
        let bench = SvgMoonwalkBenchmark::default();
        {
            let mut state = bench
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.done = true;
        }
        bench.pre_execute(&yaml_serde::Value::Null).unwrap();
        assert!(
            !bench
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .done
        );

        // Bike: same contract.
        let bench = SvgBikeBenchmark::default();
        {
            let mut state = bench
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.done = true;
        }
        bench.pre_execute(&yaml_serde::Value::Null).unwrap();
        assert!(
            !bench
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .done
        );
    }
}
