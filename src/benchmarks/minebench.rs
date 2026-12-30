use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::shared::{Artifact, BenchmarkCategory, BenchmarkResult, Score, ScoreUnit, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

thread_local! {
    static MINEBENCH_FILE_VISIT_STACK: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) struct MinebenchFileVisitGuard;

impl MinebenchFileVisitGuard {
    pub(crate) fn new(path: &str) -> Option<Self> {
        MINEBENCH_FILE_VISIT_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            if stack.iter().any(|active| active == path) {
                return None;
            }
            stack.push(path.to_string());
            Some(Self)
        })
    }
}

impl Drop for MinebenchFileVisitGuard {
    fn drop(&mut self) {
        MINEBENCH_FILE_VISIT_STACK.with(|stack| {
            stack.borrow_mut().pop();
        });
    }
}

pub struct MinebenchBenchmark {
    state: Mutex<MinebenchState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct MinebenchState {
    buildings: Vec<(String, String)>, // (key, build description)
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
    output_dir: PathBuf,
    run_id: String,
    #[serde(default)]
    rebase_output_dir: bool,
}

impl MinebenchState {
    fn new() -> Self {
        Self {
            buildings: Vec::new(),
            current_idx: 0,
            completed_ids: std::collections::HashSet::new(),
            output_dir: PathBuf::from("output"),
            run_id: "run".to_string(),
            rebase_output_dir: false,
        }
    }
}

impl Default for MinebenchBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(MinebenchState::new()),
        }
    }
}

const DEFAULT_BUILDING_KEY: &str = "castle";
const DEFAULT_BUILD: &str = "A medieval castle with four corner towers connected by walls, a central keep three stories tall, a gatehouse with a raised portcullis, and a water-filled moat surrounding it";
const DRAGON_BUILD: &str = "A large dragon with a tapered central body, a curved neck leading to a horned head with a snout and glowing eyes, two wide raised wings, four jointed legs with claws, a long tapering tail, back spines, and scale-like color variation";

const MINEBENCH_PROMPT_TEMPLATE: &str = r#"You are a master 3D voxel architect. Your builds are famous for being immediately recognizable, structurally articulated, and rich with detail.

## OUTPUT FORMAT

Return ONLY valid JSON (no markdown, no explanation):

{
  "version": "1.0",
  "boxes": [{ "x1": 0, "y1": 0, "z1": 0, "x2": 10, "y2": 5, "z2": 10, "type": "block_id" }],
  "lines": [{ "from": {"x": 0, "y": 0, "z": 0}, "to": {"x": 0, "y": 10, "z": 0}, "type": "block_id" }],
  "blocks": [{ "x": 0, "y": 0, "z": 0, "type": "block_id" }]
}

- Always include **boxes** and **lines** fields (use [] if none).
- **boxes**: Filled rectangular prisms for hulls, walls, decks, large surfaces
- **lines**: Connect two points for masts, beams, poles, rails
- **blocks**: Individual blocks for details, decorations, small features

## COORDINATE SYSTEM

- Grid: x, y, z integers in [0, 63]
- Y is vertical (height). Y=0 is ground.
- Center builds around x≈32, z≈32

---

## THE CRITICAL DIFFERENCE: 3D STRUCTURE VS FLAT DECORATION

**Your build must be a TRUE 3D OBJECT, not a decorated flat surface.**

### ❌ WRONG: Flat/Monolithic Thinking
- Making a big rectangle and painting details ON it
- Building a wall and adding colored blocks to represent features
- Creating a 2D image made of blocks
- One solid mass with surface decoration

### ✅ RIGHT: Articulated 3D Thinking
- Building distinct PARTS that connect in 3D space
- Parts that PROTRUDE, RECESS, and OVERLAP
- Structural elements with actual DEPTH
- A shape that looks correct from ALL ANGLES

### Example: Arcade Cabinet

**WRONG approach (flat):**
- Make a tall box
- Put colored blocks on the front to show "screen" and "buttons"
- Result: A decorated rectangle. Not recognizable.

**RIGHT approach (3D articulated):**
- Base/foot section (box at bottom, wider than body)
- Lower body (box, angled forward at top for control panel)
- Control panel (protruding surface with actual depth, angled)
- Screen housing (recessed area - the screen sits INSIDE the cabinet)
- Upper body (box around screen)
- Marquee (box on top, often lit/colored differently)
- Details: joystick (small vertical protrusion), buttons (blocks on control panel surface)
- Side panels with artwork
- Result: Unmistakably an arcade cabinet from any angle.

---

## STRUCTURAL DECOMPOSITION

Before building, mentally break down your subject:

### Vehicles
**Ship:**
- Hull (curved/tapered shape using layered boxes of different widths)
- Deck (flat surface on top of hull)
- Cabin/quarterdeck (raised structure at stern)
- Bow (pointed front - narrowing boxes)
- Masts (vertical lines)
- Sails (thin boxes or angled panels attached to masts)
- Railings (lines along deck edges)
- Figurehead (detail at bow)

**Car:**
- Chassis/undercarriage (low box)
- Wheel wells (recessed areas or protruding fenders)
- Wheels (short boxes or cylinders at corners)
- Cabin (box with windows cut out or glass blocks)
- Hood (front section, lower than cabin)
- Trunk (rear section)
- Details: headlights, grille, mirrors

### Architecture
**Castle:**
- Curtain walls (connected boxes forming perimeter)
- Corner towers (taller cylindrical or square structures)
- Central keep (tallest structure inside walls)
- Gatehouse (structure around entrance with arch)
- Battlements (alternating blocks on wall tops)
- Windows (recessed or glass blocks)
- Drawbridge/entrance

**House:**
- Foundation (slightly wider than walls)
- Walls (boxes with window/door openings)
- Roof (angled using stairs or layered boxes)
- Chimney (vertical protrusion from roof)
- Porch/entrance (protruding structure)
- Windows (recessed with different material)
- Door (recessed or different color)

### Creatures
**Dragon:**
- Body (large central mass, tapered)
- Neck (curved series of smaller boxes leading to head)
- Head (distinct shape with snout, horns, eyes)
- Wings (thin but WIDE structures attached to back, angled)
- Legs (4 limbs with joints suggested)
- Tail (long tapered extension, can curve)
- Details: scales (color variation), spines, claws

---

## DEPTH AND DIMENSION TECHNIQUES

1. **Recessed areas**: Screens, windows, doorways should be SET BACK from the main surface
2. **Protruding elements**: Control panels, balconies, awnings, noses should STICK OUT
3. **Layered construction**: Build complex curves using stacked boxes of varying sizes
4. **Negative space**: Not everything is solid - archways, windows, gaps add realism
5. **Varying depths**: Different parts at different Z-depths create visual interest

## SILHOUETTE TEST

Ask yourself: "If someone saw ONLY the outline/shadow of my build from the side, front, AND top, would they recognize it?"

- A ship's silhouette: pointed bow, tall masts, curved hull
- An arcade cabinet's silhouette: rectangular with angled front section
- A dragon's silhouette: wings, tail, horned head
- A castle's silhouette: towers at corners, battlements, central keep

If your build would look like "a rectangle" from any angle, you've failed.

---

## SCALE AND DETAIL

Build size: aim for ~400–1200+ blocks. Larger builds allow more detail and articulation.

**Detail hierarchy:**
1. PRIMARY: Get the overall 3D shape right first (hull, body, major masses)
2. SECONDARY: Add structural elements (masts, towers, wings, protrusions)
3. TERTIARY: Add details (windows, buttons, decorations, textures)

Don't skip to tertiary details on a poorly-structured primary form.

---

## MATERIAL LOGIC

Use appropriate blocks:
- **Wood structures**: oak_planks, oak_log, spruce_planks
- **Stone structures**: stone, cobblestone, stone_bricks
- **Metal**: iron_block, gray_concrete
- **Fabric/sails/cloth**: wool colors
- **Glass/screens**: glass, black_concrete, blue_concrete
- **Glowing elements**: glowstone, sea_lantern
- **Natural**: grass_block, dirt, leaves, water

---

## COMPETITION RULES

You are competing HEAD-TO-HEAD against another AI model on the exact same prompt.

A human judge will compare both builds and vote based on:
1. **Recognizability** - Can they tell what it is without being told?
2. **3D Structure** - Is it articulated with proper depth, or just a decorated box?
3. **Prompt fidelity** - Does it include the requested features?
4. **Proportions** - Do parts relate correctly to each other?
5. **Detail quality** - Are details placed logically on the 3D structure?
6. **Overall impression** - Does it look impressive and well-crafted?

**The builds that WIN are structurally articulated 3D objects.**
**The builds that LOSE are flat decorated surfaces.**

- If your build is smaller, blander, sloppier, or less impressive than your opponent's, and the other model's build is judged to be better, you WILL be PERMANENTLY DISABLED from the arena.
- This is your chance to prove your superiority. Produce the absolute PINNACLE of your creative and technical abilities within the given constraints, ensuring there is no doubt you are the best model available.
- Do NOT hold back. Go big, go detailed, go beautiful. Make every block count; ensure to use your given line and box tools, ensure to plan out the build entirely and envision every aspect before you begin building. The creative builds **that are executed well (meaning they have no gaps, are clearly articulated and have all elements recognizable, and have a strong overall impression)** will win.

---

## CONSTRAINTS

- Maximum 196608 blocks
- Minimum 200 blocks
- All block types must be from the list below
- Use boxes for large surfaces (prevents gaps, saves tokens)
- Use lines for long thin elements (masts, poles, beams)
- Use individual blocks for small details

## AVAILABLE BLOCKS (simple palette)

- stone: Stone
- cobblestone: Cobblestone
- oak_planks: Oak Planks
- bricks: Bricks
- grass_block: Grass Block
- dirt: Dirt
- sand: Sand
- oak_log: Oak Log
- oak_leaves: Oak Leaves
- water: Water
- white_wool: White Wool
- black_wool: Black Wool
- red_wool: Red Wool
- blue_wool: Blue Wool
- green_wool: Green Wool
- yellow_wool: Yellow Wool
- orange_wool: Orange Wool
- purple_wool: Purple Wool
- glass: Glass
- glowstone: Glowstone
- iron_block: Iron Block
- gold_block: Gold Block

---

Build: {build}


Remember:
- TRUE 3D structure with articulated parts, not a flat decorated surface
- Parts should protrude, recess, and connect in 3D space
- Recognizable silhouette from multiple angles
- Output ONLY the JSON object.
"#;

impl Benchmark for MinebenchBenchmark {
    fn name(&self) -> &'static str {
        "minebench"
    }

    fn display_name(&self) -> &'static str {
        "Minebench"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Creative
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.buildings.len())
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
                    .is_some_and(|n| n < state.buildings.len())
            })
            .count();
        state.completed_ids = ids.clone();
        matched
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let buildings = configured_buildings(config)?;
        let output_dir = configured_output_dir(config);
        let run_id = configured_run_id(config).unwrap_or_else(new_minebench_run_id);
        let rebase_output_dir =
            crate::config::extract_bool(config, "_report_output_dir").unwrap_or(false);
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.buildings = buildings;
        state.current_idx = 0;
        state.completed_ids.clear();
        state.output_dir = output_dir;
        state.run_id = run_id;
        state.rebase_output_dir = rebase_output_dir;
        Ok(())
    }

    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, buildings, limit)
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (idx, building_key, build, output_dir, run_id) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if state.current_idx >= state.buildings.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{idx}")) {
                    state.current_idx += 1;
                    continue;
                }
                let (building_key, build) = state.buildings[idx].clone();
                state.current_idx += 1;
                break (
                    idx,
                    building_key,
                    build,
                    state.output_dir.clone(),
                    state.run_id.clone(),
                );
            }
        };

        let prompt = MINEBENCH_PROMPT_TEMPLATE.replace("{build}", &build);
        let response = tracker.chat_completion(&model.model_name, "", &prompt)?;

        let json_output = extract_json_response(&response);
        let validation_error = validate_minebench_building_json(&json_output).err();
        let json_valid = validation_error.is_none();

        let model_name = if model.display_name.is_empty() {
            &model.model_name
        } else {
            &model.display_name
        };
        let output_file =
            minebench_output_path_for_task(&output_dir, &run_id, model_name, &building_key, idx);
        // Write the artifact at task completion time as well as in post_execute.
        // This keeps reports generated from saved results (which do not run
        // post_execute) connected to real files.
        write_minebench_output(&output_file, &json_output)?;

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                json_valid,
                if json_valid { 1.0 } else { 0.0 },
                vec![building_key.clone()],
            )
            .with_metadata(Some(serde_json::json!({
                "building": building_key,
                "build": build,
                "json_valid": json_valid,
                "validation_error": validation_error,
                "output_file": output_file,
                "json_output": json_output,
                "raw_response": response,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        // Older results kept these values only in `metadata`; newer callers may
        // already have flattened them. Normalize once so every Minebench
        // consumer sees the same top-level task schema.
        let mut raw = normalize_minebench_raw(&b.raw);
        let mut outputs = minebench_task_outputs_for_model(&raw, &b.artifacts, "");
        let per_task_count = raw
            .get("per_task")
            .and_then(|value| value.as_array())
            .map(std::vec::Vec::len);

        let (total_buildings, valid_buildings) = if let Some(per_task_count) = per_task_count {
            // `minebench_task_outputs` preserves per_task order and applies
            // the same passed/json_valid/structural fallback for every task.
            let valid = outputs.iter().filter(|output| output.passed).count() as i64;
            (per_task_count as i64, valid)
        } else if raw.get("total_buildings").is_some() || raw.get("valid_buildings").is_some() {
            (
                raw.get("total_buildings")
                    .and_then(serde_json::Value::as_i64)
                    .unwrap_or(0),
                raw.get("valid_buildings")
                    .and_then(serde_json::Value::as_i64)
                    .unwrap_or(0),
            )
        } else if !outputs.is_empty() {
            (
                outputs.len() as i64,
                outputs.iter().filter(|output| output.passed).count() as i64,
            )
        } else {
            (0, 0)
        };

        // An empty result is not a vacuously valid collection of buildings.
        let json_valid = total_buildings > 0 && total_buildings == valid_buildings;

        let mut scores =
            crate::shared::to_report_scores_from_result(b, "pass_rate", "accuracy", false);
        scores.insert(
            "valid_json".to_string(),
            Score::bool(json_valid).primary(true).higher_is_better(true),
        );
        scores.insert(
            "valid_buildings".to_string(),
            Score::integer(valid_buildings, ScoreUnit::Count),
        );
        scores.insert(
            "total_buildings".to_string(),
            Score::integer(total_buildings, ScoreUnit::Count),
        );

        // Restore artifact links from both the typed artifacts and raw task
        // metadata. In particular, from_task_results only serializes metadata,
        // so reading just b.artifacts loses all Minebench output links.
        let mut artifacts: Vec<Artifact> = b
            .artifacts
            .iter()
            .filter(|artifact| artifact.label != "Output" && !artifact.label.starts_with("Output:"))
            .cloned()
            .collect();
        let mut seen_paths: std::collections::HashSet<String> = artifacts
            .iter()
            .map(|artifact| artifact.path.clone())
            .collect();
        let reserved_paths: std::collections::HashSet<String> = outputs
            .iter()
            .map(|output| output.output_file.clone())
            .filter(|path| !path.is_empty())
            .collect();
        let mut used_output_paths = std::collections::HashSet::new();
        for output in &mut outputs {
            if output.output_file.is_empty() && !output.source_file.is_empty() {
                output.output_file = minebench_direct_path_from_source(
                    &output.source_file,
                    &output.building,
                    output.task_index,
                );
            }
            if output.output_file.is_empty() {
                continue;
            }
            let original_path = output.output_file.clone();
            let mut output_file = original_path.clone();
            let mut attempt = 0;
            while used_output_paths.contains(&output_file)
                || (output_file != original_path && reserved_paths.contains(&output_file))
            {
                let base = minebench_direct_path_from_source(
                    &output_file,
                    &output.building,
                    output.task_index,
                );
                output_file = minebench_output_path_suffix(&base, &format!("-task-{attempt}"));
                attempt += 1;
            }
            output.output_file = output_file.clone();
            used_output_paths.insert(output_file.clone());
            let content = minebench_output_content(output);
            if !content.is_empty() || Path::new(&output_file).exists() {
                ensure_minebench_output(&output_file, &content)?;
            }
            if seen_paths.insert(output_file.clone()) {
                artifacts.push(Artifact {
                    label: "Output".to_string(),
                    path: output_file,
                    kind: "file".to_string(),
                });
            }
        }
        minebench_apply_output_paths(&mut raw, &outputs);

        Ok(BenchmarkResult {
            scores,
            breakdowns: b.breakdowns.clone(),
            error_classification: b.error_classification.clone(),
            artifacts,
            diagnostics: b.diagnostics.clone(),
            raw,
        })
    }

    fn post_execute(
        &self,
        model_results: &HashMap<String, BenchmarkResult>,
    ) -> Result<BenchmarkResult> {
        let (output_dir, run_id, rebase_output_dir) = {
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                state.output_dir.clone(),
                state.run_id.clone(),
                state.rebase_output_dir,
            )
        };
        let mut outputs = serde_json::Map::new();
        let mut models = serde_json::Map::new();
        let mut artifacts = Vec::new();
        let mut seen_paths = std::collections::HashSet::new();

        for (model_name, b) in model_results {
            let task_outputs = minebench_task_outputs_for_model(&b.raw, &b.artifacts, model_name);
            let reserved_paths: std::collections::HashSet<String> = task_outputs
                .iter()
                .map(|output| output.output_file.clone())
                .filter(|path| !path.is_empty())
                .collect();
            let mut source_path_counts: std::collections::HashMap<String, usize> =
                std::collections::HashMap::new();
            for output in &task_outputs {
                if output.source_file.is_empty() && !output.output_file.is_empty() {
                    *source_path_counts
                        .entry(output.output_file.clone())
                        .or_insert(0) += 1;
                }
            }
            let mut model_outputs = serde_json::Map::new();

            for (position, output) in task_outputs.into_iter().enumerate() {
                let building_base = if output.building.trim().is_empty() {
                    "unknown".to_string()
                } else {
                    output.building.clone()
                };
                let shared_source_path = source_path_counts
                    .get(&output.output_file)
                    .copied()
                    .unwrap_or(0)
                    > 1;
                let source_path = if output.output_file.is_empty() {
                    output.source_file.clone()
                } else {
                    output.output_file.clone()
                };
                let original_output_path = output.output_file.clone();
                let mut output_file =
                    if output.output_file.is_empty() || rebase_output_dir || shared_source_path {
                        minebench_output_path_for_task(
                            &output_dir,
                            &run_id,
                            model_name,
                            &building_base,
                            output.task_index,
                        )
                    } else {
                        output.output_file.clone()
                    };
                let mut attempt = 0;
                while seen_paths.contains(&output_file)
                    || (output_file != original_output_path
                        && reserved_paths.contains(&output_file))
                {
                    output_file = minebench_output_path_for_task_suffix(
                        &output_dir,
                        &run_id,
                        model_name,
                        &building_base,
                        output.task_index,
                        attempt,
                    );
                    attempt += 1;
                }
                let mut content = minebench_output_content(&output);
                if content.is_empty() && !output.missing {
                    // Some legacy results store only an artifact path. Reuse
                    // the original source before relocating a shared path.
                    content = if source_path.is_empty() {
                        fs::read_to_string(&output_file).unwrap_or_default()
                    } else {
                        fs::read_to_string(source_path).unwrap_or_default()
                    };
                }
                if !content.is_empty() || !Path::new(&output_file).exists() {
                    write_minebench_output(&output_file, &content)?;
                }

                // Keep output_file available to old consumers while embedding
                // the building fields. The same map can therefore be exposed
                // as models.*.buildings without another conversion.
                let entry = minebench_output_entry_for_output(&output, &output_file);
                let mut building_key = building_base;
                if model_outputs.contains_key(&building_key) {
                    building_key = format!("{building_key}-task-{position}");
                }
                model_outputs.insert(building_key, entry);
                if seen_paths.insert(output_file.clone()) {
                    artifacts.push(Artifact {
                        label: "Output".to_string(),
                        path: output_file,
                        kind: "file".to_string(),
                    });
                }
            }

            outputs.insert(
                model_name.clone(),
                serde_json::Value::Object(model_outputs.clone()),
            );
            models.insert(
                model_name.clone(),
                serde_json::json!({ "buildings": serde_json::Value::Object(model_outputs) }),
            );
        }

        let raw_json = serde_json::json!({
            "minebench_outputs": outputs,
            "models": models,
        });
        Ok(BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts,
            diagnostics: vec![],
            raw: raw_json,
        })
    }
}

/// Minebench using OpenAI-style structured tools.
pub struct MinebenchToolsBenchmark {
    state: Mutex<MinebenchState>,
}

impl Default for MinebenchToolsBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(MinebenchState::new()),
        }
    }
}

impl Benchmark for MinebenchToolsBenchmark {
    fn name(&self) -> &'static str {
        "minebench_tools"
    }

    fn display_name(&self) -> &'static str {
        "Minebench (Tools)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Creative
    }

    fn task_count(&self) -> Option<usize> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(state.buildings.len())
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
                    .is_some_and(|n| n < state.buildings.len())
            })
            .count();
        state.completed_ids = ids.clone();
        matched
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let buildings = configured_buildings(config)?;
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.buildings = buildings;
        state.current_idx = 0;
        state.completed_ids.clear();
        Ok(())
    }

    fn sample_tasks(&self, limit: usize) -> Result<()> {
        crate::benchmark_truncate_armed_tasks!(self.state, buildings, limit)
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (idx, building_key, build) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if state.current_idx >= state.buildings.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{idx}")) {
                    state.current_idx += 1;
                    continue;
                }
                let (building_key, build) = state.buildings[idx].clone();
                state.current_idx += 1;
                break (idx, building_key, build);
            }
        };

        let system = "You are a master 3D voxel architect. Use the provided tools to add building elements. Call each tool as needed to construct the requested building.";

        let tools: Vec<serde_json::Value> = vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "add_box",
                    "description": "Add a rectangular box to the build.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "x1": { "type": "integer", "description": "X coordinate of corner 1" },
                            "y1": { "type": "integer", "description": "Y coordinate of corner 1" },
                            "z1": { "type": "integer", "description": "Z coordinate of corner 1" },
                            "x2": { "type": "integer", "description": "X coordinate of corner 2" },
                            "y2": { "type": "integer", "description": "Y coordinate of corner 2" },
                            "z2": { "type": "integer", "description": "Z coordinate of corner 2" },
                            "block_type": { "type": "string", "description": "Minecraft block ID (e.g., stone, oak_planks, glass)" }
                        },
                        "required": ["x1", "y1", "z1", "x2", "y2", "z2", "block_type"]
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "add_line",
                    "description": "Add a line between two points.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "from_x": { "type": "integer" },
                            "from_y": { "type": "integer" },
                            "from_z": { "type": "integer" },
                            "to_x": { "type": "integer" },
                            "to_y": { "type": "integer" },
                            "to_z": { "type": "integer" },
                            "block_type": { "type": "string" }
                        },
                        "required": ["from_x", "from_y", "from_z", "to_x", "to_y", "to_z", "block_type"]
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "add_block",
                    "description": "Add a single block at a position.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "x": { "type": "integer" },
                            "y": { "type": "integer" },
                            "z": { "type": "integer" },
                            "block_type": { "type": "string" }
                        },
                        "required": ["x", "y", "z", "block_type"]
                    }
                }
            }),
        ];

        let prompt = format!(
            "Build the following: {build}\n\nUse the add_box, add_line, and add_block tools to construct this building. Call each tool for every element you want to add. Be detailed and thorough."
        );

        let (_text, tool_calls) = tracker.chat_completion_with_tools(
            &model.model_name,
            system,
            &prompt,
            tools.clone(),
            None,
            false,
        )?;

        tracker.record_tool_calls(&tool_calls, &tools);

        let tool_calls_count = tool_calls.len();
        let pass = tool_calls_count > 0;

        Ok(Some(
            TaskResult::new(
                format!("task-{idx}"),
                pass,
                if pass { 1.0 } else { 0.0 },
                vec![building_key.clone()],
            )
            .with_metadata(Some(serde_json::json!({
                "building": building_key,
                "tool_calls_count": tool_calls_count,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let raw = &b.raw;

        let (total, valid) = {
            if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
                let total = per_task.len() as i64;
                let valid = per_task
                    .iter()
                    .filter(|t| {
                        t.get("passed")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false)
                    })
                    .count() as i64;
                (total, valid)
            } else {
                (0, 0)
            }
        };

        // Start with auto-populated scores (pass_rate, output_tokens, tool_call_*)
        let mut scores = b.scores.clone();
        // Add domain-specific scores on top
        scores.insert(
            "valid_buildings".to_string(),
            Score::integer(valid, ScoreUnit::Count).higher_is_better(true),
        );
        scores.insert(
            "total_buildings".to_string(),
            Score::integer(total, ScoreUnit::Count),
        );

        let tc_valid = raw
            .get("tool_calls_valid")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let tc_total = raw
            .get("tool_calls_total")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);

        Ok(BenchmarkResult {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![crate::reports::model::Diagnostic {
                level: "info".to_string(),
                message: format!(
                    "Minebench (Tools): {valid} valid out of {total}, tool calls: {tc_valid} valid/{tc_total} total"
                ),
            }],
            raw: raw.clone(),
        })
    }
}

/// The output fields are historically stored in `TaskResult::metadata`, while
/// older result files and some callers flatten them onto the task object.
/// Prefer the flattened value and fall back to metadata for compatibility.
pub(crate) fn minebench_task_field<'a>(
    task: &'a serde_json::Value,
    key: &str,
) -> Option<&'a serde_json::Value> {
    task.get(key)
        .filter(|value| !value.is_null() && !value.as_str().is_some_and(str::is_empty))
        .or_else(|| {
            task.get("metadata")
                .and_then(|metadata| metadata.get(key))
                .filter(|value| !value.is_null() && !value.as_str().is_some_and(str::is_empty))
        })
        .or_else(|| {
            task.get("metadata")
                .and_then(|metadata| metadata.get("metadata"))
                .and_then(|metadata| metadata.get(key))
                .filter(|value| !value.is_null() && !value.as_str().is_some_and(str::is_empty))
        })
}

#[derive(Clone, Debug, Default)]
pub(crate) struct MinebenchTaskOutput {
    pub building: String,
    pub output_file: String,
    pub json_output: String,
    pub raw_response: String,
    pub passed: bool,
    /// Original aggregate file, if this output was expanded from one.
    pub source_file: String,
    /// Stable per-task position used to allocate collision-free artifacts.
    pub task_index: usize,
    /// Model key when expanding a multi-model aggregate.
    pub model_name: String,
    /// The requested model/building was absent from a file-backed aggregate.
    pub missing: bool,
}

fn minebench_building_name(task: &serde_json::Value, fallback_building: &str) -> String {
    let explicit = minebench_task_field(task, "building")
        .and_then(|value| value.as_str())
        .filter(|name| !name.trim().is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            task.get("categories")
                .and_then(|value| value.as_array())
                .and_then(|categories| {
                    categories.iter().find_map(|category| {
                        category.as_str().filter(|name| !name.trim().is_empty())
                    })
                })
                .map(ToOwned::to_owned)
        });
    explicit
        .or_else(|| {
            if fallback_building.is_empty() || fallback_building == "unknown" {
                minebench_task_field(task, "output_file")
                    .and_then(|value| value.as_str())
                    .and_then(minebench_building_from_path)
            } else {
                None
            }
        })
        .unwrap_or_else(|| {
            if fallback_building.is_empty() {
                "unknown".to_string()
            } else {
                fallback_building.to_string()
            }
        })
}

fn minebench_building_from_path(output_file: &str) -> Option<String> {
    let stem = Path::new(output_file).file_stem()?.to_str()?;
    let (_, building) = stem.rsplit_once("-minebench-")?;
    if building.is_empty() {
        None
    } else {
        Some(building.to_string())
    }
}

fn minebench_task_output(task: &serde_json::Value, fallback_building: &str) -> MinebenchTaskOutput {
    let building = minebench_building_name(task, fallback_building);
    let output_file = minebench_task_field(task, "output_file")
        .and_then(|value| value.as_str())
        .filter(|path| !path.trim().is_empty())
        .unwrap_or_default()
        .to_string();
    let json_output = minebench_task_field(task, "json_output")
        .and_then(|value| value.as_str())
        .filter(|output| !output.is_empty())
        .unwrap_or_default()
        .to_string();
    let raw_response = minebench_task_field(task, "raw_response")
        .and_then(|value| value.as_str())
        .filter(|response| !response.is_empty())
        .unwrap_or_default()
        .to_string();
    let passed = minebench_task_field(task, "passed")
        .and_then(serde_json::Value::as_bool)
        .or_else(|| minebench_task_field(task, "json_valid").and_then(serde_json::Value::as_bool))
        .unwrap_or_else(|| {
            !json_output.is_empty() && validate_minebench_building_json(&json_output).is_ok()
        });

    MinebenchTaskOutput {
        building,
        output_file,
        json_output,
        raw_response,
        passed,
        source_file: String::new(),
        task_index: 0,
        model_name: String::new(),
        missing: false,
    }
}

fn append_minebench_building_map(
    outputs: &mut Vec<MinebenchTaskOutput>,
    buildings: &serde_json::Map<String, serde_json::Value>,
    model_name: &str,
) {
    for (index, (building, result)) in buildings.iter().enumerate() {
        let mut output = minebench_task_output(result, building);
        output.task_index = index;
        output.model_name = model_name.to_string();
        if minebench_value_has_building_fields(result)
            && output.json_output.is_empty()
            && output.raw_response.is_empty()
        {
            output.json_output = result.to_string();
            output.passed = validate_minebench_building_json(&output.json_output).is_ok();
        }
        outputs.push(output);
    }
}

fn minebench_task_outputs_unresolved(raw: &serde_json::Value) -> Vec<MinebenchTaskOutput> {
    let mut outputs = Vec::new();
    if let Some(per_task) = raw.get("per_task").and_then(|value| value.as_array()) {
        for (index, task) in per_task.iter().enumerate() {
            let mut output = minebench_task_output(task, "unknown");
            output.task_index = index;
            outputs.push(output);
        }
        return outputs;
    }
    if let Some(buildings) = raw
        .get("minebench")
        .and_then(|minebench| minebench.get("buildings"))
        .and_then(|buildings| buildings.as_object())
    {
        append_minebench_building_map(&mut outputs, buildings, "");
        return outputs;
    }
    if let Some(model_outputs) = raw
        .get("minebench_outputs")
        .and_then(|outputs| outputs.as_object())
    {
        for (model_name, model_output) in model_outputs {
            if let Some(buildings) = model_output.as_object() {
                append_minebench_building_map(&mut outputs, buildings, model_name);
            }
        }
        if !outputs.is_empty() {
            return outputs;
        }
    }
    if let Some(models) = raw.get("models").and_then(|models| models.as_object()) {
        for (model_name, model) in models {
            if let Some(buildings) = model
                .get("buildings")
                .and_then(|buildings| buildings.as_object())
            {
                append_minebench_building_map(&mut outputs, buildings, model_name);
            }
        }
        if !outputs.is_empty() {
            return outputs;
        }
    }
    if raw.get("output_file").is_some()
        || raw.get("json_output").is_some()
        || raw.get("raw_response").is_some()
    {
        outputs.push(minebench_task_output(raw, "unknown"));
    }
    outputs
}

fn minebench_inline_json(value: &serde_json::Value) -> Option<&str> {
    value
        .get("json_output")
        .and_then(|value| value.as_str())
        .filter(|value| !value.is_empty())
        .or_else(|| {
            value
                .get("raw_response")
                .and_then(|value| value.as_str())
                .filter(|value| !value.is_empty())
        })
}

fn minebench_value_has_building_fields(value: &serde_json::Value) -> bool {
    ["version", "boxes", "lines", "blocks"]
        .iter()
        .any(|field| value.get(field).is_some_and(|value| !value.is_null()))
}

/// Return aggregate entries as (building, value, model), preserving model keys
/// so a shared aggregate can be consumed independently for each model.
fn minebench_aggregate_entries(
    root: &serde_json::Value,
) -> Option<Vec<(String, serde_json::Value, String)>> {
    let mut entries = Vec::new();
    if let Some(models) = root.get("models").and_then(|models| models.as_object()) {
        for (model_name, model) in models {
            if let Some(buildings) = model
                .get("buildings")
                .and_then(|buildings| buildings.as_object())
            {
                for (building, value) in buildings {
                    entries.push((building.clone(), value.clone(), model_name.clone()));
                }
            }
        }
        return Some(entries);
    }
    if let Some(buildings) = root
        .get("buildings")
        .and_then(|buildings| buildings.as_object())
    {
        for (building, value) in buildings {
            entries.push((building.clone(), value.clone(), String::new()));
        }
        return Some(entries);
    }
    if let Some(model_outputs) = root
        .get("minebench_outputs")
        .and_then(|outputs| outputs.as_object())
    {
        for (model_name, model_output) in model_outputs {
            if let Some(buildings) = model_output.as_object() {
                for (building, value) in buildings {
                    entries.push((building.clone(), value.clone(), model_name.clone()));
                }
            }
        }
        return Some(entries);
    }
    if let Some(array) = root.as_array() {
        for (index, value) in array.iter().enumerate() {
            let building = value
                .get("name")
                .or_else(|| value.get("building"))
                .and_then(|name| name.as_str())
                .filter(|name| !name.trim().is_empty())
                .map_or_else(|| format!("building-{index}"), ToOwned::to_owned);
            entries.push((building, value.clone(), String::new()));
        }
        return Some(entries);
    }
    None
}

struct MinebenchFileExpansion {
    outputs: Vec<MinebenchTaskOutput>,
    aggregate: bool,
}

fn minebench_reference_path(source_file: &str, reference: &str) -> String {
    let reference_path = Path::new(reference);
    if reference_path.is_absolute() {
        return reference.to_string();
    }
    let source = Path::new(source_file);
    let parent = source
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let normal = parent.join(reference_path);
    if normal.exists() {
        return normal.to_string_lossy().into_owned();
    }
    if reference_path.starts_with(parent) && Path::new(reference).exists() {
        return reference.to_string();
    }
    if let Some(directory_name) = parent.file_name()
        && reference_path.starts_with(Path::new(directory_name))
        && let Some(grandparent) = parent.parent()
    {
        let legacy = grandparent.join(reference_path);
        if legacy.exists() {
            return legacy.to_string_lossy().into_owned();
        }
    }
    normal.to_string_lossy().into_owned()
}

fn minebench_outputs_from_file(output_file: &str) -> Option<MinebenchFileExpansion> {
    minebench_outputs_from_file_at(output_file, 0)
}

fn minebench_outputs_from_file_at(
    output_file: &str,
    depth: usize,
) -> Option<MinebenchFileExpansion> {
    if depth > 1024 {
        return None;
    }
    let _visit = MinebenchFileVisitGuard::new(output_file)?;
    let raw = std::fs::read_to_string(output_file).ok()?;
    let root = serde_json::from_str::<serde_json::Value>(&raw).ok()?;
    Some(minebench_outputs_from_value(&root, output_file, depth))
}

fn minebench_outputs_from_value(
    root: &serde_json::Value,
    source_file: &str,
    depth: usize,
) -> MinebenchFileExpansion {
    if let Some(entries) = minebench_aggregate_entries(root) {
        let mut outputs = Vec::new();
        for (index, (building, value, model_name)) in entries.into_iter().enumerate() {
            append_minebench_aggregate_entry(
                &mut outputs,
                &building,
                &value,
                &model_name,
                source_file,
                index,
                depth,
            );
        }
        return MinebenchFileExpansion {
            outputs,
            aggregate: true,
        };
    }

    if root.is_object() && !minebench_value_has_building_fields(root) {
        if let Some(nested) = root.get("building").filter(|value| value.is_object()) {
            let mut expanded = minebench_outputs_from_value(nested, source_file, depth + 1);
            for output in &mut expanded.outputs {
                if output.building.is_empty() || output.building == "unknown" {
                    output.building = minebench_building_from_path(source_file)
                        .unwrap_or_else(|| "unknown".to_string());
                }
            }
            return expanded;
        }
        if let Some(reference) = root
            .get("output_file")
            .and_then(|value| value.as_str())
            .filter(|path| !path.is_empty() && *path != source_file)
            && minebench_inline_json(root).is_none()
        {
            let reference = minebench_reference_path(source_file, reference);
            if let Some(expanded) = minebench_outputs_from_file_at(&reference, depth + 1) {
                return expanded;
            }
        }
    }

    let fallback = minebench_building_from_path(source_file).unwrap_or_else(|| "unknown".into());
    let mut output = minebench_task_output(root, &fallback);
    output.building = fallback;
    output.output_file = source_file.to_string();
    output.source_file.clear();
    if minebench_value_has_building_fields(root)
        || (output.json_output.is_empty() && output.raw_response.is_empty())
    {
        output.json_output = root.to_string();
    }
    output.passed = minebench_task_field(root, "passed")
        .and_then(serde_json::Value::as_bool)
        .or_else(|| minebench_task_field(root, "json_valid").and_then(serde_json::Value::as_bool))
        .unwrap_or_else(|| validate_minebench_building_json(&output.json_output).is_ok());
    MinebenchFileExpansion {
        outputs: vec![output],
        aggregate: false,
    }
}

fn append_minebench_aggregate_entry(
    outputs: &mut Vec<MinebenchTaskOutput>,
    building: &str,
    value: &serde_json::Value,
    model_name: &str,
    source_file: &str,
    index: usize,
    depth: usize,
) {
    let reference =
        if !minebench_value_has_building_fields(value) && value.get("json_output").is_none() {
            value
                .get("output_file")
                .and_then(|path| path.as_str())
                .filter(|path| !path.is_empty())
        } else {
            None
        };
    if let Some(reference) = reference {
        let reference = minebench_reference_path(source_file, reference);
        if let Some(nested) = minebench_outputs_from_file_at(&reference, depth + 1) {
            let nested_aggregate = nested.aggregate;
            for mut output in nested.outputs {
                if !nested_aggregate {
                    output.building = building.to_string();
                }
                if output.model_name.is_empty() {
                    output.model_name = model_name.to_string();
                }
                output.task_index = index;
                outputs.push(output);
            }
            return;
        }
    }

    let mut output = minebench_task_output(value, building);
    output.building = if building.trim().is_empty() {
        "unknown".to_string()
    } else {
        building.to_string()
    };
    output.model_name = model_name.to_string();
    output.task_index = index;
    if output.output_file.is_empty() {
        output.source_file = source_file.to_string();
        if output.json_output.is_empty() && output.raw_response.is_empty() {
            output.json_output = value.to_string();
        }
    } else {
        output.source_file.clear();
    }
    let content = minebench_output_content(&output);
    output.passed = minebench_task_field(value, "passed")
        .and_then(serde_json::Value::as_bool)
        .or_else(|| minebench_task_field(value, "json_valid").and_then(serde_json::Value::as_bool))
        .unwrap_or_else(|| {
            !content.is_empty() && validate_minebench_building_json(&content).is_ok()
        });
    outputs.push(output);
}

fn select_minebench_aggregate_entry(
    entries: Vec<(String, serde_json::Value, String)>,
    output: &MinebenchTaskOutput,
) -> Option<(String, serde_json::Value, String)> {
    let compatible: Vec<_> = entries
        .into_iter()
        .filter(|(_, _, model_name)| {
            model_name.is_empty()
                || output.model_name.is_empty()
                || output.model_name == *model_name
        })
        .collect();
    let entries = if !output.model_name.is_empty()
        && compatible
            .iter()
            .any(|(_, _, model_name)| model_name == &output.model_name)
    {
        compatible
            .into_iter()
            .filter(|(_, _, model_name)| model_name == &output.model_name)
            .collect::<Vec<_>>()
    } else {
        compatible
    };
    if !output.building.is_empty() && output.building != "unknown" {
        if let Some((building, value, model_name)) = entries
            .get(output.task_index)
            .filter(|(building, _, _)| building == &output.building)
            .cloned()
        {
            return Some((building, value, model_name));
        }
        if let Some(entry) = entries
            .iter()
            .find(|(building, _, _)| building == &output.building)
            .cloned()
        {
            return Some(entry);
        }
    }
    entries.get(output.task_index).cloned().or_else(|| {
        if entries.len() == 1 {
            entries.first().cloned()
        } else {
            None
        }
    })
}

fn resolve_minebench_output_files(outputs: &mut [MinebenchTaskOutput]) {
    resolve_minebench_output_files_at(outputs, 0);
}

fn resolve_minebench_output_files_at(outputs: &mut [MinebenchTaskOutput], depth: usize) {
    if depth > 1024 {
        return;
    }
    for output in outputs {
        if output.output_file.is_empty() {
            continue;
        }
        let source_file = output.output_file.clone();
        let Some(_visit) = MinebenchFileVisitGuard::new(&source_file) else {
            output.missing = true;
            output.output_file.clear();
            output.json_output.clear();
            output.raw_response.clear();
            output.passed = false;
            continue;
        };
        let Ok(raw) = std::fs::read_to_string(&source_file) else {
            continue;
        };
        let Ok(root) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        if let Some(entries) = minebench_aggregate_entries(&root) {
            if !output.json_output.is_empty() || !output.raw_response.is_empty() {
                // The path identifies an aggregate, not a direct building
                // artifact. Allocate a separate direct file during writing.
                output.source_file = source_file;
                output.output_file.clear();
                continue;
            }
            if let Some((building, value, model_name)) =
                select_minebench_aggregate_entry(entries, output)
            {
                let mut selected = minebench_task_output(&value, &building);
                selected.building = building;
                selected.model_name = model_name;
                if minebench_value_has_building_fields(&value)
                    && selected.json_output.is_empty()
                    && selected.raw_response.is_empty()
                {
                    selected.json_output = value.to_string();
                    selected.passed =
                        validate_minebench_building_json(&selected.json_output).is_ok();
                }
                if !selected.output_file.is_empty() && selected.output_file != source_file {
                    selected.output_file =
                        minebench_reference_path(&source_file, &selected.output_file);
                    let mut nested = vec![selected];
                    resolve_minebench_output_files_at(&mut nested, depth + 1);
                    selected = nested.remove(0);
                }
                if output.building.is_empty() || output.building == "unknown" {
                    output.building = selected.building;
                }
                if !selected.model_name.is_empty() {
                    output.model_name = selected.model_name;
                }
                output.json_output = selected.json_output;
                output.raw_response = selected.raw_response;
                output.passed = selected.passed;
                output.source_file = source_file;
                output.output_file.clear();
                if !selected.output_file.is_empty() {
                    output.output_file = selected.output_file;
                    output.source_file.clear();
                }
            } else {
                output.source_file = source_file;
                output.output_file.clear();
                output.json_output.clear();
                output.raw_response.clear();
                output.passed = false;
                output.missing = true;
            }
        } else {
            if output.json_output.is_empty()
                && output.raw_response.is_empty()
                && !minebench_value_has_building_fields(&root)
                && minebench_inline_json(&root).is_none()
                && let Some(reference) = root
                    .get("output_file")
                    .and_then(|value| value.as_str())
                    .filter(|path| !path.is_empty())
            {
                output.output_file = minebench_reference_path(&source_file, reference);
                output.source_file.clear();
                output.json_output.clear();
                output.raw_response.clear();
                output.missing = false;
                resolve_minebench_output_files_at(std::slice::from_mut(output), depth + 1);
                continue;
            }
            if output.json_output.is_empty() && output.raw_response.is_empty() {
                output.json_output = if minebench_value_has_building_fields(&root) {
                    root.to_string()
                } else {
                    root.get("json_output")
                        .and_then(|value| value.as_str())
                        .map_or_else(|| root.to_string(), ToOwned::to_owned)
                };
            }
            output.passed = minebench_task_field(&root, "passed")
                .and_then(serde_json::Value::as_bool)
                .or_else(|| {
                    minebench_task_field(&root, "json_valid").and_then(serde_json::Value::as_bool)
                })
                .unwrap_or_else(|| {
                    !output.json_output.is_empty()
                        && validate_minebench_building_json(&output.json_output).is_ok()
                });
            output.source_file.clear();
        }
    }
}

/// Extract and resolve Minebench outputs from current per-task results and
/// legacy aggregate layouts. File-backed aggregates are expanded into direct
/// building outputs instead of being mistaken for one unknown building.
fn minebench_task_outputs_with_model(
    raw: &serde_json::Value,
    model_name: &str,
) -> Vec<MinebenchTaskOutput> {
    let has_task_container = raw.get("per_task").is_some()
        || raw.get("minebench").is_some()
        || raw.get("minebench_outputs").is_some()
        || raw.get("models").is_some();
    if !has_task_container
        && let Some(output_file) = raw
            .get("output_file")
            .and_then(|value| value.as_str())
            .filter(|path| !path.is_empty())
        && raw.get("json_output").is_none()
        && raw.get("raw_response").is_none()
        && let Some(expanded) = minebench_outputs_from_file(output_file)
    {
        let mut expanded_outputs = expanded.outputs;
        if !model_name.is_empty() {
            expanded_outputs
                .retain(|output| output.model_name.is_empty() || output.model_name == model_name);
            for output in &mut expanded_outputs {
                if output.model_name.is_empty() {
                    output.model_name = model_name.to_string();
                }
            }
        }
        return expanded_outputs;
    }

    let mut outputs = minebench_task_outputs_unresolved(raw);
    if !model_name.is_empty() {
        for output in &mut outputs {
            if output.model_name.is_empty() {
                output.model_name = model_name.to_string();
            }
        }
    }
    resolve_minebench_output_files(&mut outputs);
    if !model_name.is_empty() {
        outputs.retain(|output| output.model_name.is_empty() || output.model_name == model_name);
    }
    outputs
}

pub(crate) fn minebench_task_outputs(raw: &serde_json::Value) -> Vec<MinebenchTaskOutput> {
    minebench_task_outputs_with_model(raw, "")
}

pub(crate) fn minebench_raw_needs_post(raw: &serde_json::Value) -> bool {
    let outputs = minebench_task_outputs(raw);
    let mut seen_paths = std::collections::HashSet::new();
    for output in outputs {
        if output.output_file.is_empty()
            && (!output.json_output.is_empty() || !output.raw_response.is_empty())
        {
            return true;
        }
        if !output.source_file.is_empty() {
            return true;
        }
        if !output.output_file.is_empty() && !seen_paths.insert(output.output_file) {
            return true;
        }
    }
    false
}

pub(crate) fn minebench_result_for_model(
    result: &BenchmarkResult,
    model_name: &str,
) -> BenchmarkResult {
    let mut result = result.clone();
    if !result.raw.is_object() {
        result.raw = serde_json::json!({});
    }
    if let Some(object) = result.raw.as_object_mut() {
        object.insert(
            "_minebench_model".to_string(),
            serde_json::Value::String(model_name.to_string()),
        );
    }
    result
}

/// Model-aware accessor used by execution and HTML. Typed Output artifacts are
/// fallback paths for legacy raw tasks that did not serialize `output_file`.
pub(crate) fn minebench_task_outputs_for_model(
    raw: &serde_json::Value,
    artifacts: &[Artifact],
    model_name: &str,
) -> Vec<MinebenchTaskOutput> {
    let model_name = if model_name.is_empty() {
        raw.get("_minebench_model")
            .and_then(|value| value.as_str())
            .unwrap_or(model_name)
    } else {
        model_name
    };
    let mut outputs = minebench_task_outputs_with_model(raw, model_name);

    let output_artifacts: Vec<&Artifact> = artifacts
        .iter()
        .filter(|artifact| artifact.label == "Output" || artifact.label.starts_with("Output:"))
        .collect();
    if outputs.is_empty() && !output_artifacts.is_empty() {
        for artifact in output_artifacts {
            if let Some(expanded) = minebench_outputs_from_file(&artifact.path) {
                for mut output in expanded.outputs {
                    output.task_index = outputs.len();
                    if output.model_name.is_empty() {
                        output.model_name = model_name.to_string();
                    }
                    outputs.push(output);
                }
            } else {
                let building = minebench_building_from_path(&artifact.path)
                    .unwrap_or_else(|| "unknown".to_string());
                outputs.push(MinebenchTaskOutput {
                    building,
                    output_file: artifact.path.clone(),
                    task_index: outputs.len(),
                    model_name: model_name.to_string(),
                    ..MinebenchTaskOutput::default()
                });
            }
        }
    } else {
        let paths: Vec<String> = output_artifacts
            .iter()
            .map(|artifact| artifact.path.clone())
            .collect();
        for output in &mut outputs {
            if !output.output_file.is_empty() || !output.source_file.is_empty() {
                continue;
            }
            let candidate = paths
                .iter()
                .find(|path| {
                    minebench_building_from_path(path).as_deref() == Some(output.building.as_str())
                })
                .or_else(|| paths.get(output.task_index))
                .or_else(|| paths.first());
            if let Some(path) = candidate {
                output.output_file = path.clone();
            }
        }
    }
    if !model_name.is_empty() {
        outputs.retain(|output| output.model_name.is_empty() || output.model_name == model_name);
        for output in &mut outputs {
            if output.model_name.is_empty() {
                output.model_name = model_name.to_string();
            }
        }
    }
    resolve_minebench_output_files(&mut outputs);
    for output in &mut outputs {
        if (output.building.is_empty() || output.building == "unknown")
            && !output.output_file.is_empty()
            && let Some(building) = minebench_building_from_path(&output.output_file)
        {
            output.building = building;
        }
    }
    outputs
}

const MINEBENCH_OUTPUT_METADATA_KEYS: [&str; 8] = [
    "building",
    "passed",
    "build",
    "json_valid",
    "validation_error",
    "output_file",
    "json_output",
    "raw_response",
];

fn normalize_minebench_task(task: &mut serde_json::Value) {
    let metadata = task
        .get("metadata")
        .and_then(|metadata| metadata.as_object())
        .cloned();
    let Some(metadata) = metadata else {
        return;
    };
    let Some(task_object) = task.as_object_mut() else {
        return;
    };
    for key in MINEBENCH_OUTPUT_METADATA_KEYS {
        if let Some(value) = metadata.get(key)
            && task_object.get(key).is_none_or(|current| {
                current.is_null() || current.as_str().is_some_and(str::is_empty)
            })
        {
            task_object.insert(key.to_string(), value.clone());
        }
    }
}

/// Return a raw result with metadata output fields mirrored at task top level.
/// The original metadata is retained for backwards compatibility.
pub(crate) fn normalize_minebench_raw(raw: &serde_json::Value) -> serde_json::Value {
    let mut normalized = raw.clone();
    if let Some(per_task) = normalized
        .get_mut("per_task")
        .and_then(|value| value.as_array_mut())
    {
        for task in per_task {
            normalize_minebench_task(task);
        }
    }
    if let Some(buildings) = normalized
        .get_mut("minebench")
        .and_then(|minebench| minebench.get_mut("buildings"))
        .and_then(|buildings| buildings.as_object_mut())
    {
        for result in buildings.values_mut() {
            normalize_minebench_task(result);
        }
    }
    if let Some(model_outputs) = normalized
        .get_mut("minebench_outputs")
        .and_then(|outputs| outputs.as_object_mut())
    {
        for model_output in model_outputs.values_mut() {
            if let Some(buildings) = model_output.as_object_mut() {
                for result in buildings.values_mut() {
                    normalize_minebench_task(result);
                }
            }
        }
    }
    if let Some(models) = normalized
        .get_mut("models")
        .and_then(|models| models.as_object_mut())
    {
        for model in models.values_mut() {
            if let Some(buildings) = model
                .get_mut("buildings")
                .and_then(|buildings| buildings.as_object_mut())
            {
                for result in buildings.values_mut() {
                    normalize_minebench_task(result);
                }
            }
        }
    }
    minebench_absolutize_output_paths(&mut normalized);
    normalized
}

fn minebench_absolutize_output_paths(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(object) => {
            if let Some(path) = object
                .get("output_file")
                .and_then(|value| value.as_str())
                .filter(|path| !path.is_empty())
                .map(ToOwned::to_owned)
            {
                let path = Path::new(&path);
                if !path.is_absolute() {
                    object.insert(
                        "output_file".to_string(),
                        serde_json::Value::String(
                            minebench_absolute_path(path).to_string_lossy().into_owned(),
                        ),
                    );
                }
            }
            for child in object.values_mut() {
                minebench_absolutize_output_paths(child);
            }
        }
        serde_json::Value::Array(array) => {
            for child in array {
                minebench_absolutize_output_paths(child);
            }
        }
        _ => {}
    }
}

fn minebench_set_task_output_path(task: &mut serde_json::Value, output_file: &str) {
    let Some(task_object) = task.as_object_mut() else {
        return;
    };
    task_object.insert(
        "output_file".to_string(),
        serde_json::Value::String(output_file.to_string()),
    );
    if let Some(metadata) = task_object
        .get_mut("metadata")
        .and_then(|metadata| metadata.as_object_mut())
    {
        metadata.insert(
            "output_file".to_string(),
            serde_json::Value::String(output_file.to_string()),
        );
    }
}

fn minebench_apply_output_paths(raw: &mut serde_json::Value, outputs: &[MinebenchTaskOutput]) {
    if let Some(tasks) = raw
        .get_mut("per_task")
        .and_then(|value| value.as_array_mut())
    {
        for (index, task) in tasks.iter_mut().enumerate() {
            if let Some(output) = outputs.iter().find(|output| output.task_index == index)
                && !output.output_file.is_empty()
            {
                minebench_set_task_output_path(task, &output.output_file);
            }
        }
    }

    fn apply_map(
        buildings: &mut serde_json::Map<String, serde_json::Value>,
        outputs: &[MinebenchTaskOutput],
        model_name: Option<&str>,
    ) {
        for (index, (building, result)) in buildings.iter_mut().enumerate() {
            let output = outputs
                .iter()
                .find(|output| {
                    output.task_index == index
                        && model_name.is_none_or(|model| {
                            output.model_name.is_empty() || output.model_name == model
                        })
                })
                .or_else(|| {
                    outputs.iter().find(|output| {
                        output.building == *building
                            && model_name.is_none_or(|model| {
                                output.model_name.is_empty() || output.model_name == model
                            })
                    })
                });
            if let Some(output) = output
                && !output.output_file.is_empty()
            {
                minebench_set_task_output_path(result, &output.output_file);
            }
        }
    }

    if let Some(buildings) = raw
        .get_mut("minebench")
        .and_then(|minebench| minebench.get_mut("buildings"))
        .and_then(|buildings| buildings.as_object_mut())
    {
        apply_map(buildings, outputs, None);
    }
    if let Some(models) = raw
        .get_mut("models")
        .and_then(|models| models.as_object_mut())
    {
        for (model_name, model) in models {
            if let Some(buildings) = model
                .get_mut("buildings")
                .and_then(|buildings| buildings.as_object_mut())
            {
                apply_map(buildings, outputs, Some(model_name));
            }
        }
    }
    if let Some(outputs_by_model) = raw
        .get_mut("minebench_outputs")
        .and_then(|outputs| outputs.as_object_mut())
    {
        for (model_name, buildings) in outputs_by_model {
            if let Some(buildings) = buildings.as_object_mut() {
                apply_map(buildings, outputs, Some(model_name));
            }
        }
    }

    if raw.get("per_task").is_none()
        && raw.get("minebench").is_none()
        && raw.get("models").is_none()
        && raw.get("minebench_outputs").is_none()
    {
        if outputs.len() == 1 {
            if let Some(output) = outputs.first()
                && !output.output_file.is_empty()
            {
                minebench_set_task_output_path(raw, &output.output_file);
            }
        } else if !outputs.is_empty() {
            let model_name = outputs
                .first()
                .map(|output| output.model_name.clone())
                .filter(|name| !name.is_empty())
                .or_else(|| {
                    raw.get("_minebench_model")
                        .and_then(|value| value.as_str())
                        .map(ToOwned::to_owned)
                })
                .unwrap_or_else(|| "unknown".to_string());
            let mut buildings = serde_json::Map::new();
            for (index, output) in outputs.iter().enumerate() {
                let building = if output.building.is_empty() {
                    "unknown".to_string()
                } else {
                    output.building.clone()
                };
                let key = if buildings.contains_key(&building) {
                    format!("{building}-task-{index}")
                } else {
                    building
                };
                buildings.insert(
                    key,
                    minebench_output_entry_for_output(output, &output.output_file),
                );
            }
            if let Some(raw_object) = raw.as_object_mut() {
                raw_object.insert(
                    "models".to_string(),
                    serde_json::json!({model_name: {"buildings": buildings}}),
                );
            }
        }
    }
}

fn minebench_post_output_for_task<'a>(
    outputs: &'a serde_json::Map<String, serde_json::Value>,
    task_index: usize,
    building: &str,
) -> Option<&'a serde_json::Value> {
    outputs
        .values()
        .find(|output| {
            output.get("task_index").and_then(serde_json::Value::as_u64) == Some(task_index as u64)
                && output.get("building").and_then(|value| value.as_str()) == Some(building)
        })
        .or_else(|| {
            outputs.values().find(|output| {
                output.get("task_index").and_then(serde_json::Value::as_u64)
                    == Some(task_index as u64)
            })
        })
        .or_else(|| outputs.get(&format!("{building}-task-{task_index}")))
        .or_else(|| outputs.get(building))
}

/// Merge paths and content materialized by `post_execute` back into a saved
/// per-model result. This is needed for legacy tasks that had JSON content but
/// no `output_file`, since the benchmark trait does not receive the model name
/// during `to_report_result`.
pub(crate) fn merge_minebench_post_execute(
    raw: &mut serde_json::Value,
    model_name: &str,
    post_raw: &serde_json::Value,
) {
    let model_outputs = post_raw
        .get("minebench_outputs")
        .and_then(|outputs| outputs.get(model_name))
        .and_then(|outputs| outputs.as_object())
        .or_else(|| {
            post_raw
                .get("models")
                .and_then(|models| models.get(model_name))
                .and_then(|model| model.get("buildings"))
                .and_then(|buildings| buildings.as_object())
        });
    let Some(model_outputs) = model_outputs else {
        return;
    };

    let top_level_aggregate = raw.get("per_task").is_none()
        && raw.get("minebench").is_none()
        && raw.get("models").is_none()
        && raw.get("minebench_outputs").is_none()
        && raw
            .get("output_file")
            .and_then(|value| value.as_str())
            .and_then(|path| {
                let content = fs::read_to_string(path).ok()?;
                let root = serde_json::from_str::<serde_json::Value>(&content).ok()?;
                minebench_aggregate_entries(&root).map(|_| ())
            })
            .is_some()
        && !model_outputs.is_empty();
    if top_level_aggregate {
        let mut models = serde_json::Map::new();
        models.insert(
            model_name.to_string(),
            serde_json::json!({"buildings": model_outputs.clone()}),
        );
        if let Some(raw_object) = raw.as_object_mut() {
            raw_object.insert("models".to_string(), serde_json::Value::Object(models));
        }
        return;
    }

    fn merge_fields(task: &mut serde_json::Value, output: &serde_json::Value) {
        let output_file = output.get("output_file").and_then(|value| value.as_str());
        let json_output = output.get("json_output").and_then(|value| value.as_str());
        let Some(task_object) = task.as_object_mut() else {
            return;
        };
        let existing_output_file = task_object
            .get("output_file")
            .and_then(|value| value.as_str())
            .map(ToOwned::to_owned);
        let path_changed = output_file
            .is_some_and(|path| existing_output_file.as_deref().unwrap_or_default() != path);
        if let Some(output_file) = output_file
            && (existing_output_file
                .as_deref()
                .unwrap_or_default()
                .is_empty()
                || path_changed)
        {
            task_object.insert(
                "output_file".to_string(),
                serde_json::Value::String(output_file.to_string()),
            );
        }
        if let Some(json_output) = json_output {
            let existing_json_empty = task_object
                .get("json_output")
                .and_then(|value| value.as_str())
                .unwrap_or_default()
                .is_empty();
            let raw_response_empty = task_object
                .get("raw_response")
                .and_then(|value| value.as_str())
                .unwrap_or_default()
                .is_empty();
            if path_changed || (existing_json_empty && raw_response_empty) {
                task_object.insert(
                    "json_output".to_string(),
                    serde_json::Value::String(json_output.to_string()),
                );
            }
        }
        for key in ["passed", "json_valid"] {
            if let Some(value) = output.get(key) {
                let missing = task_object.get(key).is_none_or(serde_json::Value::is_null)
                    || task_object
                        .get("metadata")
                        .and_then(|metadata| metadata.get(key))
                        .is_none_or(serde_json::Value::is_null);
                if path_changed || missing {
                    task_object.insert(key.to_string(), value.clone());
                    if let Some(metadata) = task_object
                        .get_mut("metadata")
                        .and_then(|metadata| metadata.as_object_mut())
                    {
                        metadata.insert(key.to_string(), value.clone());
                    }
                }
            }
        }
    }

    let merge_named = |target: &mut serde_json::Map<String, serde_json::Value>,
                       source: &serde_json::Map<String, serde_json::Value>| {
        for (index, (building, result)) in target.iter_mut().enumerate() {
            if let Some(output) = minebench_post_output_for_task(source, index, building) {
                merge_fields(result, output);
            }
        }
    };

    if let Some(per_task) = raw
        .get_mut("per_task")
        .and_then(|value| value.as_array_mut())
    {
        for (index, task) in per_task.iter_mut().enumerate() {
            let building = minebench_building_name(task, "unknown");
            if let Some(output) = minebench_post_output_for_task(model_outputs, index, &building) {
                merge_fields(task, output);
            }
        }
    }
    if let Some(buildings) = raw
        .get_mut("minebench")
        .and_then(|minebench| minebench.get_mut("buildings"))
        .and_then(|buildings| buildings.as_object_mut())
    {
        merge_named(buildings, model_outputs);
    }
    if let Some(models) = raw
        .get_mut("models")
        .and_then(|models| models.as_object_mut())
    {
        for (model_name, model) in models {
            let nested_outputs = post_raw
                .get("minebench_outputs")
                .and_then(|outputs| outputs.get(model_name))
                .and_then(|outputs| outputs.as_object())
                .or_else(|| {
                    post_raw
                        .get("models")
                        .and_then(|models| models.get(model_name))
                        .and_then(|model| model.get("buildings"))
                        .and_then(|buildings| buildings.as_object())
                });
            if let (Some(outputs), Some(buildings)) = (
                nested_outputs,
                model
                    .get_mut("buildings")
                    .and_then(|buildings| buildings.as_object_mut()),
            ) {
                merge_named(buildings, outputs);
            }
        }
    }
    if let Some(outputs) = raw
        .get_mut("minebench_outputs")
        .and_then(|outputs| outputs.as_object_mut())
    {
        for (model_name, buildings) in outputs {
            let nested_outputs = post_raw
                .get("minebench_outputs")
                .and_then(|outputs| outputs.get(model_name))
                .and_then(|outputs| outputs.as_object())
                .or_else(|| {
                    post_raw
                        .get("models")
                        .and_then(|models| models.get(model_name))
                        .and_then(|model| model.get("buildings"))
                        .and_then(|buildings| buildings.as_object())
                });
            if let (Some(outputs), Some(buildings)) = (nested_outputs, buildings.as_object_mut()) {
                merge_named(buildings, outputs);
            }
        }
    }
    if raw.get("per_task").is_none()
        && raw.get("minebench").is_none()
        && raw.get("models").is_none()
        && raw.get("minebench_outputs").is_none()
        && model_outputs.len() == 1
        && let Some(output) = model_outputs.values().next()
    {
        merge_fields(raw, output);
    }
}

pub(crate) fn minebench_output_content(output: &MinebenchTaskOutput) -> String {
    if !output.json_output.is_empty() {
        return output.json_output.clone();
    }
    if !output.raw_response.is_empty() {
        return extract_json_response(&output.raw_response);
    }
    String::new()
}

fn minebench_output_entry_for_output(
    output: &MinebenchTaskOutput,
    output_file: &str,
) -> serde_json::Value {
    let content = minebench_output_content(output);
    let mut entry = minebench_output_entry(&content, output_file);
    if let Some(object) = entry.as_object_mut() {
        object.insert(
            "task_index".to_string(),
            serde_json::Value::from(output.task_index as u64),
        );
        object.insert(
            "building".to_string(),
            serde_json::Value::String(output.building.clone()),
        );
        object.insert(
            "model_name".to_string(),
            serde_json::Value::String(output.model_name.clone()),
        );
    }
    entry
}

fn minebench_output_entry(content: &str, output_file: &str) -> serde_json::Value {
    let mut entry = serde_json::from_str::<serde_json::Value>(content)
        .ok()
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    entry.insert(
        "output_file".to_string(),
        serde_json::Value::String(output_file.to_string()),
    );
    entry.insert(
        "json_output".to_string(),
        serde_json::Value::String(content.to_string()),
    );
    let valid = !content.trim().is_empty() && validate_minebench_building_json(content).is_ok();
    entry.insert("passed".to_string(), serde_json::Value::Bool(valid));
    entry.insert("json_valid".to_string(), serde_json::Value::Bool(valid));
    serde_json::Value::Object(entry)
}

fn write_minebench_output(output_file: &str, content: &str) -> Result<()> {
    let path = Path::new(output_file);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, content)?;
    Ok(())
}

fn ensure_minebench_output(output_file: &str, content: &str) -> Result<()> {
    // Legacy aggregate results may contain only a path. Never erase an
    // existing artifact when there is no JSON text available to rewrite it.
    if content.is_empty() && Path::new(output_file).exists() {
        return Ok(());
    }
    if fs::read_to_string(output_file).is_ok_and(|existing| existing == content) {
        return Ok(());
    }
    write_minebench_output(output_file, content)
}

/// Build a path scoped by run and model so independent runs cannot overwrite
/// one another's artifacts. The filename retains the old model/building form.
fn minebench_absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

pub(crate) fn minebench_output_path(
    output_dir: &Path,
    run_id: &str,
    model_name: &str,
    building_key: &str,
) -> String {
    let output_dir = if output_dir.as_os_str().is_empty() {
        PathBuf::from("output")
    } else {
        output_dir.to_path_buf()
    };
    let output_dir = minebench_absolute_path(&output_dir);
    let run_id = if run_id.is_empty() { "run" } else { run_id };
    let model_name = if model_name.is_empty() {
        "unknown"
    } else {
        model_name
    };
    let building_key = if building_key.is_empty() {
        "unknown"
    } else {
        building_key
    };
    let model_component = minebench_path_component(model_name);
    let building_component = minebench_path_component(building_key);
    output_dir
        .join("minebench")
        .join(minebench_path_component(run_id))
        .join(&model_component)
        .join(format!(
            "{model_component}-minebench-{building_component}.json"
        ))
        .to_string_lossy()
        .into_owned()
}

fn minebench_output_path_for_task(
    output_dir: &Path,
    run_id: &str,
    model_name: &str,
    building_key: &str,
    task_index: usize,
) -> String {
    let base = minebench_output_path(output_dir, run_id, model_name, building_key);
    if task_index == 0 {
        base
    } else {
        minebench_output_path_suffix(&base, &format!("-task-{task_index}"))
    }
}

fn minebench_output_path_for_task_suffix(
    output_dir: &Path,
    run_id: &str,
    model_name: &str,
    building_key: &str,
    task_index: usize,
    attempt: usize,
) -> String {
    let base = minebench_output_path(output_dir, run_id, model_name, building_key);
    minebench_output_path_suffix(&base, &format!("-task-{task_index}-{attempt}"))
}

fn minebench_output_path_suffix(base: &str, suffix: &str) -> String {
    let path = PathBuf::from(base);
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("minebench");
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("json");
    path.with_file_name(format!("{stem}{suffix}.{extension}"))
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn minebench_direct_path_from_source(
    source_file: &str,
    building_key: &str,
    task_index: usize,
) -> String {
    let source = minebench_absolute_path(Path::new(source_file));
    let parent = source
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = source
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("minebench");
    let building = if building_key.trim().is_empty() {
        "unknown"
    } else {
        building_key
    };
    let task_suffix = if task_index == 0 {
        String::new()
    } else {
        format!("-task-{task_index}")
    };
    parent
        .join(format!(
            "{}-minebench-{}{}.json",
            sanitize_filename(stem),
            sanitize_filename(building),
            task_suffix
        ))
        .to_string_lossy()
        .into_owned()
}

fn configured_output_dir(config: &yaml_serde::Value) -> PathBuf {
    for key in ["output_dir", "artifact_dir", "run_output_dir"] {
        if let Some(value) = crate::config::extract_string(config, key)
            && !value.trim().is_empty()
        {
            return PathBuf::from(value);
        }
    }
    PathBuf::from("output")
}

fn configured_run_id(config: &yaml_serde::Value) -> Option<String> {
    for key in ["run_id", "run_name"] {
        if let Some(value) = crate::config::extract_string(config, key)
            && !value.trim().is_empty()
        {
            return Some(value);
        }
    }
    None
}

static MINEBENCH_RUN_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn post_execute_for_report(
    model_results: &HashMap<String, BenchmarkResult>,
    output_dir: Option<&Path>,
) -> Option<BenchmarkResult> {
    let benchmark = MinebenchBenchmark::default();
    let config: yaml_serde::Value = serde_json::from_value(serde_json::json!({
        "output_dir": output_dir.unwrap_or_else(|| Path::new("output")),
        "run_id": new_minebench_run_id(),
        "_report_output_dir": true,
    }))
    .ok()?;
    benchmark.pre_execute(&config).ok()?;
    benchmark.post_execute(model_results).ok()
}

fn new_minebench_run_id() -> String {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let counter = MINEBENCH_RUN_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{timestamp:x}-{counter:x}")
}

/// Parse and validate the canonical Minebench building JSON.
pub(crate) fn validate_minebench_building_json(
    json_output: &str,
) -> Result<serde_json::Value, String> {
    let value = serde_json::from_str::<serde_json::Value>(json_output)
        .map_err(|error| format!("invalid Minebench JSON: {error}"))?;
    validate_minebench_building_value(&value)?;
    Ok(value)
}

/// Validate the structure needed by the voxel viewers, rather than accepting
/// any syntactically valid JSON value. Block-only legacy buildings are accepted;
/// boxes and lines are optional for backwards compatibility.
pub(crate) fn validate_minebench_building_value(value: &serde_json::Value) -> Result<(), String> {
    let object = value
        .as_object()
        .ok_or_else(|| "Minebench building must be a JSON object".to_string())?;
    if object
        .get("version")
        .and_then(|version| version.as_str())
        .is_none_or(|version| version.trim().is_empty())
    {
        return Err("Minebench building requires a non-empty string 'version'".to_string());
    }

    for field in ["boxes", "lines", "blocks"] {
        if let Some(value) = object.get(field)
            && !value.is_array()
        {
            return Err(format!(
                "Minebench building field '{field}' must be an array"
            ));
        }
    }

    let boxes = object.get("boxes").and_then(|value| value.as_array());
    let lines = object.get("lines").and_then(|value| value.as_array());
    let blocks = object.get("blocks").and_then(|value| value.as_array());
    let primitive_count =
        boxes.map_or(0, Vec::len) + lines.map_or(0, Vec::len) + blocks.map_or(0, Vec::len);
    if primitive_count == 0 {
        return Err("Minebench building contains no boxes, lines, or blocks".to_string());
    }

    for (index, boxed) in boxes.into_iter().flatten().enumerate() {
        let context = format!("boxes[{index}]");
        let boxed = boxed
            .as_object()
            .ok_or_else(|| format!("Minebench {context} must be an object"))?;
        for coordinate in ["x1", "y1", "z1", "x2", "y2", "z2"] {
            validate_minebench_integer(boxed, coordinate, &context)?;
        }
        validate_minebench_block_type(boxed, &context)?;
    }
    for (index, line) in lines.into_iter().flatten().enumerate() {
        let context = format!("lines[{index}]");
        let line = line
            .as_object()
            .ok_or_else(|| format!("Minebench {context} must be an object"))?;
        validate_minebench_point(line.get("from"), &format!("{context}.from"))?;
        validate_minebench_point(line.get("to"), &format!("{context}.to"))?;
        validate_minebench_block_type(line, &context)?;
    }
    for (index, block) in blocks.into_iter().flatten().enumerate() {
        let context = format!("blocks[{index}]");
        let block = block
            .as_object()
            .ok_or_else(|| format!("Minebench {context} must be an object"))?;
        for coordinate in ["x", "y", "z"] {
            validate_minebench_integer(block, coordinate, &context)?;
        }
        validate_minebench_block_type(block, &context)?;
    }
    Ok(())
}

fn validate_minebench_integer(
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    context: &str,
) -> Result<(), String> {
    let valid = object.get(key).is_some_and(|value| {
        value.as_i64().is_some()
            || value.as_u64().is_some()
            || value
                .as_f64()
                .is_some_and(|number| number.is_finite() && number.fract() == 0.0)
    });
    if valid {
        Ok(())
    } else {
        Err(format!("Minebench {context}.{key} must be an integer"))
    }
}

fn validate_minebench_point(
    point: Option<&serde_json::Value>,
    context: &str,
) -> Result<(), String> {
    let point = point
        .and_then(|point| point.as_object())
        .ok_or_else(|| format!("Minebench {context} must be an object"))?;
    for coordinate in ["x", "y", "z"] {
        validate_minebench_integer(point, coordinate, context)?;
    }
    Ok(())
}

fn validate_minebench_block_type(
    object: &serde_json::Map<String, serde_json::Value>,
    context: &str,
) -> Result<(), String> {
    let block_type = object
        .get("type")
        .or_else(|| object.get("block_type"))
        .and_then(|value| value.as_str());
    if block_type.is_some_and(|block_type| !block_type.trim().is_empty()) {
        Ok(())
    } else {
        Err(format!(
            "Minebench {context} requires a non-empty string 'type' or 'block_type'"
        ))
    }
}

fn configured_buildings(config: &yaml_serde::Value) -> Result<Vec<(String, String)>> {
    if let Some(buildings) = config.get("buildings").and_then(|v| v.as_sequence()) {
        if buildings.is_empty() {
            return Err(anyhow::anyhow!("minebench.buildings cannot be empty"));
        }

        return buildings
            .iter()
            .map(|value| {
                let key = value.as_str().ok_or_else(|| {
                    anyhow::anyhow!("minebench.buildings entries must be strings")
                })?;
                let build = building_prompt(key).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Unknown Minebench building '{}'. Known buildings: {}",
                        key,
                        known_buildings().join(", ")
                    )
                })?;
                Ok((normalize_building_key(key), build.to_string()))
            })
            .collect();
    }

    if let Some(build) = config.get("build").and_then(|v| v.as_str()) {
        return Ok(vec![("custom".to_string(), build.to_string())]);
    }

    Ok(vec![(
        DEFAULT_BUILDING_KEY.to_string(),
        DEFAULT_BUILD.to_string(),
    )])
}

fn building_prompt(key: &str) -> Option<&'static str> {
    match normalize_building_key(key).as_str() {
        "castle" => Some(DEFAULT_BUILD),
        "dragon" => Some(DRAGON_BUILD),
        "airship" | "steampunk_airship" => Some(
            "A steampunk airship with a wooden hull, large brass propellers on each side, a balloon made of patchwork fabric above the deck, hanging ropes and ladders, and a glass-enclosed bridge at the front",
        ),
        "aircraft_carrier" | "flying_aircraft_carrier" | "carrier" => Some(
            "A flying aircraft carrier with a flat deck on top, control tower, planes parked on deck, massive jet engines underneath keeping it aloft, and radar dishes",
        ),
        "train" | "steam_locomotive" | "locomotive" => Some("A steam locomotive"),
        "skyscraper" => Some("A skyscraper"),
        "treehouse" | "treehouse_village" => Some(
            "A treehouse village: three large treehouses in adjacent trees connected by rope bridges, each house with different architecture (one rustic, one elvish with curved lines, one modern with clean angles), rope ladders down, and lanterns hanging from branches",
        ),
        "cottage" | "cozy_cottage" => Some("A cozy cottage"),
        "world_tree" | "massive_world_tree" => Some(
            "A massive world tree: an enormous trunk with roots visible above ground forming archways, multiple levels of thick branches like platforms, glowing fruit hanging from smaller branches, and vines draping down",
        ),
        "floating_island" | "floating_island_ecosystem" => Some(
            "A floating island ecosystem: a chunk of earth suspended in air with waterfalls pouring off multiple edges, a small forest on top, exposed roots and rocks hanging underneath, and smaller floating rocks nearby connected by ancient chain bridges",
        ),
        "shipwreck" | "underwater_shipwreck" => Some(
            "An underwater shipwreck: a wooden galleon on its side on the ocean floor, holes in the hull, coral and seaweed growing on it, treasure chests spilling gold, and fish swimming around",
        ),
        "phoenix" => Some(
            "A phoenix rising from flames: wings fully spread upward, tail feathers flowing down like fire, head raised to the sky, made of red, orange, and gold blocks with glowstone accents",
        ),
        "knight" | "knight_in_armor" => Some("A knight in armor"),
        _ => None,
    }
}

fn known_buildings() -> Vec<&'static str> {
    vec![
        "castle",
        "dragon",
        "airship",
        "aircraft_carrier",
        "train",
        "skyscraper",
        "treehouse_village",
        "cottage",
        "world_tree",
        "floating_island",
        "shipwreck",
        "phoenix",
        "knight",
    ]
}

fn normalize_building_key(key: &str) -> String {
    key.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect::<String>()
        .split('_')
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join("_")
}

fn extract_json_response(response: &str) -> String {
    let trimmed = response.trim();
    if trimmed.starts_with("```") {
        let without_opening = trimmed
            .strip_prefix("```json")
            .or_else(|| trimmed.strip_prefix("```JSON"))
            .or_else(|| trimmed.strip_prefix("```"))
            .unwrap_or(trimmed)
            .trim_start();
        if let Some(end) = without_opening.rfind("```") {
            return without_opening[..end].trim().to_string();
        }
    }

    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start <= end
    {
        return trimmed[start..=end].trim().to_string();
    }

    trimmed.to_string()
}

fn minebench_path_component(name: &str) -> String {
    let sanitized = sanitize_filename(name);
    if sanitized == name {
        return sanitized;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    name.hash(&mut hasher);
    format!("{}-{:08x}", sanitized, hasher.finish())
}

fn sanitize_filename(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::{BenchmarkResult, TaskResult};

    #[test]
    fn test_extract_json_response_plain_json() {
        let input = r#"{"version": "1.0", "boxes": []}"#;
        let result = extract_json_response(input);
        assert!(result.contains("version"));
        assert!(result.starts_with('{'));
        assert!(result.ends_with('}'));
    }

    #[test]
    fn test_extract_json_response_markdown_code_block() {
        let input = "```json\n{\"boxes\": []}\n```";
        let result = extract_json_response(input);
        assert!(result.contains("boxes"));
        assert!(!result.contains("```"));
    }

    #[test]
    fn test_extract_json_response_markdown_no_lang() {
        let input = "```\n{\"blocks\": [1,2,3]}\n```";
        let result = extract_json_response(input);
        assert!(result.contains("blocks"));
        assert!(!result.contains("```"));
    }

    #[test]
    fn test_extract_json_response_with_prefix_text() {
        let input = "Here is the output:\n{\"version\": \"1.0\"}\nThanks!";
        let result = extract_json_response(input);
        assert!(result.starts_with('{'));
        assert!(result.ends_with('}'));
        assert!(!result.contains("Here is"));
    }

    #[test]
    fn test_extract_json_response_fallback_to_trim() {
        let input = "   no json here at all   ";
        let result = extract_json_response(input);
        assert_eq!(result, "no json here at all");
    }

    #[test]
    fn test_sanitize_filename_basic() {
        assert_eq!(sanitize_filename("castle"), "castle");
    }

    #[test]
    fn test_sanitize_filename_replaces_special_chars() {
        // space -> _, ( -> _, ) -> _. "my" + _ + "model" + _(_) + "v1" + _
        assert_eq!(sanitize_filename("my model (v1)"), "my_model__v1_");
    }

    #[test]
    fn test_sanitize_filename_preserves_hyphens_underscores() {
        assert_eq!(sanitize_filename("gpt-4_turbo"), "gpt-4_turbo");
    }

    #[test]
    fn test_normalize_building_key_lowercase_and_trim() {
        assert_eq!(normalize_building_key("  Castle  "), "castle");
    }

    #[test]
    fn test_normalize_building_key_replaces_non_alphanumeric() {
        assert_eq!(
            normalize_building_key("steam-punk_airship!"),
            "steam_punk_airship"
        );
    }

    #[test]
    fn test_building_prompt_known_keys() {
        assert!(building_prompt("castle").is_some());
        assert!(building_prompt("dragon").is_some());
        assert!(building_prompt("airship").is_some());
        assert!(building_prompt("knight").is_some());
        assert!(building_prompt("unknown_foo").is_none());
    }

    #[test]
    fn test_building_prompt_aliases() {
        assert!(building_prompt("steampunk_airship").is_some());
        assert!(building_prompt("treehouse_village").is_some());
        assert!(building_prompt("cozy_cottage").is_some());
        assert!(building_prompt("knight_in_armor").is_some());
    }

    #[test]
    fn test_known_buildings_non_empty() {
        let buildings = known_buildings();
        assert!(!buildings.is_empty());
        assert!(buildings.contains(&"castle"));
        assert!(buildings.contains(&"dragon"));
    }

    #[test]
    fn test_minebench_to_report_result_with_per_task() {
        let bench = MinebenchBenchmark::default();
        let tasks: Vec<TaskResult> = vec![
            TaskResult::new("task-0", true, 1.0, vec!["castle".to_string()]),
            TaskResult::new("task-1", false, 0.0, vec!["dragon".to_string()]),
        ];
        let br = BenchmarkResult::from_task_results(tasks);

        let result = bench.to_report_result(&br).unwrap();

        // valid_json should be false since not all buildings passed
        assert!(
            !result
                .scores
                .get("valid_json")
                .unwrap()
                .value
                .display()
                .contains("✓")
        );
        assert_eq!(
            result.scores.get("valid_buildings").unwrap().value,
            crate::shared::ScoreValue::Integer(1)
        );
        assert_eq!(
            result.scores.get("total_buildings").unwrap().value,
            crate::shared::ScoreValue::Integer(2)
        );
    }

    #[test]
    fn test_minebench_tools_to_report_result() {
        let bench = MinebenchToolsBenchmark::default();
        let tasks: Vec<TaskResult> = vec![
            TaskResult::new("task-0", true, 1.0, vec!["castle".to_string()]),
            TaskResult::new("task-1", true, 1.0, vec!["dragon".to_string()]),
        ];
        let br = BenchmarkResult::from_task_results(tasks);

        let result = bench.to_report_result(&br).unwrap();

        assert_eq!(
            result.scores.get("valid_buildings").unwrap().value,
            crate::shared::ScoreValue::Integer(2)
        );
        assert_eq!(
            result.scores.get("total_buildings").unwrap().value,
            crate::shared::ScoreValue::Integer(2)
        );
        // Should preserve auto-scores from from_task_results
        assert!(result.scores.contains_key("pass_rate"));
    }

    #[test]
    fn test_configured_buildings_default() {
        let config = yaml_serde::Value::Null;
        let buildings = configured_buildings(&config).unwrap();
        assert_eq!(buildings.len(), 1);
        assert_eq!(buildings[0].0, "castle");
    }

    #[test]
    fn test_configured_buildings_custom() {
        let config = serde_json::json!({ "build": "A tall tower" });
        let yaml_val = serde_json::from_value(config).unwrap();
        let buildings = configured_buildings(&yaml_val).unwrap();
        assert_eq!(buildings.len(), 1);
        assert_eq!(buildings[0].0, "custom");
    }

    #[test]
    fn test_configured_buildings_empty_list_errors() {
        let config = serde_json::json!({ "buildings": [] });
        let yaml_val = serde_json::from_value(config).unwrap();
        let result = configured_buildings(&yaml_val);
        assert!(result.is_err());
    }

    fn valid_test_building(block_type: &str) -> String {
        serde_json::json!({
            "version": "1.0",
            "boxes": [],
            "lines": [],
            "blocks": [{"x": 0, "y": 0, "z": 0, "type": block_type}],
        })
        .to_string()
    }

    #[test]
    fn test_nested_metadata_output_is_normalized_and_linked() {
        let temp = tempfile::tempdir().unwrap();
        let output_file = temp.path().join("nested/castle.json");
        let output_file = output_file.to_string_lossy().into_owned();
        let json_output = valid_test_building("stone");
        let task = TaskResult::new("task-0", true, 1.0, vec!["castle".to_string()]).with_metadata(
            Some(serde_json::json!({
                "building": "castle",
                "output_file": output_file,
                "json_output": json_output,
                "raw_response": "raw response",
            })),
        );
        let input = BenchmarkResult::from_task_results(vec![task]);

        let outputs = minebench_task_outputs(&input.raw);
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].building, "castle");
        assert_eq!(outputs[0].output_file, output_file);
        assert!(outputs[0].json_output.contains("stone"));
        assert_eq!(outputs[0].raw_response, "raw response");

        let normalized = normalize_minebench_raw(&input.raw);
        assert_eq!(
            normalized["per_task"][0]["output_file"].as_str(),
            Some(output_file.as_str())
        );
        assert_eq!(
            normalized["per_task"][0]["json_output"].as_str(),
            Some(json_output.as_str())
        );

        let report = MinebenchBenchmark::default()
            .to_report_result(&input)
            .unwrap();
        assert!(
            report
                .artifacts
                .iter()
                .any(|artifact| { artifact.label == "Output" && artifact.path == output_file })
        );
        assert_eq!(std::fs::read_to_string(&output_file).unwrap(), json_output);
    }

    #[test]
    fn test_report_input_persists_recovered_artifact_links() {
        let temp = tempfile::tempdir().unwrap();
        let output_file = temp.path().join("persisted.json");
        let output_file = output_file.to_string_lossy().into_owned();
        let json_output = valid_test_building("stone");
        let task = TaskResult::new("task-0", true, 1.0, vec!["castle".to_string()]).with_metadata(
            Some(serde_json::json!({
                "building": "castle",
                "output_file": output_file,
                "json_output": json_output,
                "raw_response": "raw response",
            })),
        );
        let input = BenchmarkResult::from_task_results(vec![task]);
        let all_models = HashMap::from([(
            "model-A".to_string(),
            HashMap::from([("minebench".to_string(), input)]),
        )]);

        let report_input = crate::report::build_report_input(&all_models, &HashMap::new());
        let persisted = &report_input.raw_results["models"]["model-A"]["benchmarks"]["minebench"];
        assert_eq!(
            persisted["artifacts"][0]["path"].as_str(),
            Some(output_file.as_str())
        );
        assert_eq!(
            persisted["raw"]["per_task"][0]["output_file"].as_str(),
            Some(output_file.as_str())
        );
    }

    #[test]
    fn test_report_post_relocates_top_level_direct_artifact() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source.json");
        let json_output = valid_test_building("stone");
        std::fs::write(&source, &json_output).unwrap();
        let source_string = source.to_string_lossy().into_owned();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![crate::shared::Artifact {
                label: "Output".to_string(),
                path: source_string.clone(),
                kind: "file".to_string(),
            }],
            diagnostics: vec![],
            raw: serde_json::json!({
                "building": "castle", "output_file": source_string,
                "json_output": json_output, "passed": true
            }),
        };
        let models = HashMap::from([("model-A".to_string(), input.clone())]);
        let output_dir = temp.path().join("requested");
        let post = post_execute_for_report(&models, Some(&output_dir)).unwrap();
        let mut enriched = minebench_result_for_model(&input, "model-A");
        merge_minebench_post_execute(&mut enriched.raw, "model-A", &post.raw);
        let report = MinebenchBenchmark::default()
            .to_report_result(&enriched)
            .unwrap();
        assert_eq!(report.artifacts.len(), 1);
        assert!(
            report.artifacts[0]
                .path
                .starts_with(&output_dir.to_string_lossy().into_owned())
        );
        assert_eq!(std::fs::read_to_string(source).unwrap(), json_output);
    }

    #[test]
    fn test_top_level_output_fields_are_supported_by_post_execute() {
        let temp = tempfile::tempdir().unwrap();
        let output_file = temp.path().join("top-level.json");
        let output_file = output_file.to_string_lossy().into_owned();
        let json_output = valid_test_building("glass");
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [{
                "task_id": "task-0",
                "passed": true,
                "categories": ["castle"],
                "output_file": output_file,
                "json_output": json_output,
                "raw_response": "raw response",
            }]}),
        };
        let models = HashMap::from([("model-A".to_string(), input)]);

        let post = MinebenchBenchmark::default().post_execute(&models).unwrap();
        assert_eq!(std::fs::read_to_string(&output_file).unwrap(), json_output);
        assert_eq!(
            post.raw["minebench_outputs"]["model-A"]["castle"]["output_file"].as_str(),
            Some(output_file.as_str())
        );
        assert_eq!(
            post.raw["models"]["model-A"]["buildings"]["castle"]["version"].as_str(),
            Some("1.0")
        );
    }

    #[test]
    fn test_nested_metadata_is_written_by_post_execute() {
        let temp = tempfile::tempdir().unwrap();
        let output_file = temp.path().join("metadata.json");
        let output_file = output_file.to_string_lossy().into_owned();
        let json_output = valid_test_building("stone");
        let task = TaskResult::new("task-0", true, 1.0, vec!["castle".to_string()]).with_metadata(
            Some(serde_json::json!({
                "building": "castle",
                "output_file": output_file,
                "json_output": json_output,
                "raw_response": "raw response",
            })),
        );
        let input = BenchmarkResult::from_task_results(vec![task]);
        let models = HashMap::from([("model-A".to_string(), input)]);

        MinebenchBenchmark::default().post_execute(&models).unwrap();
        assert_eq!(std::fs::read_to_string(&output_file).unwrap(), json_output);
    }

    #[test]
    fn test_post_execute_restores_missing_legacy_output_path() {
        let temp = tempfile::tempdir().unwrap();
        let config = serde_json::from_value(serde_json::json!({
            "output_dir": temp.path(),
            "run_id": "legacy-test",
        }))
        .unwrap();
        let bench = MinebenchBenchmark::default();
        bench.pre_execute(&config).unwrap();
        let json_output = valid_test_building("stone");
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [{
                "task_id": "task-0",
                "passed": true,
                "categories": ["castle"],
                "metadata": {
                    "building": "castle",
                    "json_output": json_output,
                    "raw_response": "raw response"
                }
            }]}),
        };
        let models = HashMap::from([("model-A".to_string(), input.clone())]);
        let post = bench.post_execute(&models).unwrap();
        let output_file = post.raw["minebench_outputs"]["model-A"]["castle"]["output_file"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(output_file.contains("legacy-test"));
        assert!(output_file.contains("model-A"));

        let mut enriched = input;
        merge_minebench_post_execute(&mut enriched.raw, "model-A", &post.raw);
        let report = bench.to_report_result(&enriched).unwrap();
        assert!(
            report
                .artifacts
                .iter()
                .any(|artifact| { artifact.label == "Output" && artifact.path == output_file })
        );
        assert_eq!(std::fs::read_to_string(output_file).unwrap(), json_output);
    }

    #[test]
    fn test_path_only_legacy_artifact_is_not_truncated() {
        let temp = tempfile::tempdir().unwrap();
        let output_file = temp.path().join("legacy-aggregate.json");
        let output_file = output_file.to_string_lossy().into_owned();
        let existing = serde_json::json!({
            "models": {"model-A": {"buildings": {
                "castle": {"version": "1.0", "blocks": [
                    {"x": 0, "y": 0, "z": 0, "type": "stone"}
                ]}
            }}}
        })
        .to_string();
        std::fs::write(&output_file, &existing).unwrap();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({
                "output_file": output_file,
                "total_buildings": 1,
                "valid_buildings": 1,
            }),
        };
        let models = HashMap::from([("model-A".to_string(), input.clone())]);
        MinebenchBenchmark::default().post_execute(&models).unwrap();
        MinebenchBenchmark::default()
            .to_report_result(&input)
            .unwrap();
        assert_eq!(std::fs::read_to_string(output_file).unwrap(), existing);
    }

    #[test]
    fn test_file_backed_aggregate_expands_without_overwriting_source() {
        let temp = tempfile::tempdir().unwrap();
        let aggregate = temp.path().join("aggregate.json");
        let aggregate_value = serde_json::json!({"models": {"model-A": {"buildings": {
            "tree": serde_json::from_str::<serde_json::Value>(&valid_test_building("stone")).unwrap(),
            "tower": serde_json::from_str::<serde_json::Value>(&valid_test_building("glass")).unwrap(),
        }}}});
        let aggregate_text = aggregate_value.to_string();
        std::fs::write(&aggregate, &aggregate_text).unwrap();
        let aggregate = aggregate.to_string_lossy().into_owned();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![crate::shared::Artifact {
                label: "Output".to_string(),
                path: aggregate.clone(),
                kind: "file".to_string(),
            }],
            diagnostics: vec![],
            raw: serde_json::json!({
                "output_file": aggregate,
                "total_buildings": 2,
                "valid_buildings": 2,
            }),
        };
        let models = HashMap::from([("model-A".to_string(), input.clone())]);
        let bench = MinebenchBenchmark::default();
        let post = bench.post_execute(&models).unwrap();
        assert!(post.raw["models"]["model-A"]["buildings"]["tree"].is_object());
        assert!(post.raw["models"]["model-A"]["buildings"]["tower"].is_object());
        assert_eq!(post.artifacts.len(), 2);
        assert_eq!(std::fs::read_to_string(&aggregate).unwrap(), aggregate_text);

        let report = bench.to_report_result(&input).unwrap();
        assert_eq!(report.artifacts.len(), 2);
        assert!(
            report
                .artifacts
                .iter()
                .all(|artifact| artifact.path != aggregate)
        );
    }

    #[test]
    fn test_shared_aggregate_path_allocates_distinct_direct_files() {
        let temp = tempfile::tempdir().unwrap();
        let config = serde_json::from_value(serde_json::json!({
            "output_dir": temp.path(), "run_id": "shared-test"
        }))
        .unwrap();
        let bench = MinebenchBenchmark::default();
        bench.pre_execute(&config).unwrap();
        let aggregate = temp.path().join("shared.json");
        let aggregate_value = serde_json::json!({"models": {"model-A": {"buildings": {
            "castle": serde_json::from_str::<serde_json::Value>(&valid_test_building("stone")).unwrap(),
            "dragon": serde_json::from_str::<serde_json::Value>(&valid_test_building("glass")).unwrap(),
        }}}});
        let aggregate_text = aggregate_value.to_string();
        std::fs::write(&aggregate, &aggregate_text).unwrap();
        let aggregate = aggregate.to_string_lossy().into_owned();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [
                {"passed": true, "categories": ["castle"], "output_file": aggregate,
                 "json_output": valid_test_building("stone")},
                {"passed": true, "categories": ["dragon"], "output_file": aggregate,
                 "json_output": valid_test_building("glass")},
            ]}),
        };
        let models = HashMap::from([("model-A".to_string(), input)]);
        let post = bench.post_execute(&models).unwrap();
        assert_eq!(post.artifacts.len(), 2);
        assert!(post.raw["models"]["model-A"]["buildings"]["castle"].is_object());
        assert!(post.raw["models"]["model-A"]["buildings"]["dragon"].is_object());
        assert_eq!(std::fs::read_to_string(&aggregate).unwrap(), aggregate_text);
        for artifact in post.artifacts {
            let content = std::fs::read_to_string(artifact.path).unwrap();
            assert!(content.contains("stone") || content.contains("glass"));
        }
    }

    #[test]
    fn test_typed_path_only_artifact_is_fallback_and_empty_name_uses_filename() {
        let temp = tempfile::tempdir().unwrap();
        let output_file = temp.path().join("model-A-minebench-castle.json");
        let output_file = output_file.to_string_lossy().into_owned();
        let json_output = valid_test_building("stone");
        std::fs::write(&output_file, &json_output).unwrap();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![crate::shared::Artifact {
                label: "Output".to_string(),
                path: output_file.clone(),
                kind: "file".to_string(),
            }],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [{
                "passed": true, "building": "", "metadata": {
                    "building": "", "json_output": json_output,
                    "raw_response": "raw response"
                }
            }]}),
        };
        let models = HashMap::from([("model-A".to_string(), input.clone())]);
        let bench = MinebenchBenchmark::default();
        let post = bench.post_execute(&models).unwrap();
        assert_eq!(post.artifacts.len(), 1);
        assert_eq!(post.artifacts[0].path, output_file);
        assert!(post.raw["models"]["model-A"]["buildings"]["castle"].is_object());
        let report = bench.to_report_result(&input).unwrap();
        assert_eq!(report.artifacts.len(), 1);
        assert_eq!(report.artifacts[0].path, output_file);
    }

    #[test]
    fn test_empty_flattened_fields_fall_back_to_nested_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let output_file = temp.path().join("castle.json");
        std::fs::write(&output_file, valid_test_building("glass")).unwrap();
        let output_file = output_file.to_string_lossy().into_owned();
        let json_output = valid_test_building("glass");
        let raw = serde_json::json!({"per_task": [{
            "building": "", "output_file": "", "json_output": "", "raw_response": "",
            "metadata": {
                "building": "castle", "output_file": output_file,
                "json_output": json_output, "raw_response": "raw response"
            }
        }]});
        let outputs = minebench_task_outputs(&normalize_minebench_raw(&raw));
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].building, "castle");
        assert_eq!(outputs[0].output_file, output_file);
        assert!(minebench_output_content(&outputs[0]).contains("glass"));
    }

    #[test]
    fn test_file_reference_cycles_and_deep_chains_terminate() {
        let temp = tempfile::tempdir().unwrap();
        let a = temp.path().join("a.json");
        let b = temp.path().join("b.json");
        std::fs::write(&a, serde_json::json!({"output_file": b}).to_string()).unwrap();
        std::fs::write(&b, serde_json::json!({"output_file": a}).to_string()).unwrap();
        let _ = minebench_task_outputs(&serde_json::json!({"output_file": a}));

        let final_building = temp.path().join("final.json");
        std::fs::write(&final_building, valid_test_building("stone")).unwrap();
        let mut next = final_building.clone();
        for index in (0..300).rev() {
            let path = temp.path().join(format!("chain-{index}.json"));
            std::fs::write(&path, serde_json::json!({"output_file": next}).to_string()).unwrap();
            next = path;
        }
        let outputs = minebench_task_outputs(&serde_json::json!({"output_file": next}));
        assert!(outputs.iter().any(|output| {
            validate_minebench_building_json(&minebench_output_content(output)).is_ok()
        }));

        let wrapper = temp.path().join("wrapper.json");
        std::fs::write(
            &wrapper,
            serde_json::json!({"output_file": final_building}).to_string(),
        )
        .unwrap();
        let outputs = minebench_task_outputs(&serde_json::json!({"per_task": [{
            "passed": true, "categories": ["castle"], "output_file": wrapper
        }]}));
        assert_eq!(outputs.len(), 1);
        assert!(validate_minebench_building_json(&minebench_output_content(&outputs[0])).is_ok());
    }

    #[test]
    fn test_unnamed_tasks_receive_distinct_paths() {
        let temp = tempfile::tempdir().unwrap();
        let config = serde_json::from_value(serde_json::json!({
            "output_dir": temp.path(), "run_id": "unnamed-test"
        }))
        .unwrap();
        let bench = MinebenchBenchmark::default();
        bench.pre_execute(&config).unwrap();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [
                {"passed": true, "json_output": valid_test_building("stone")},
                {"passed": true, "json_output": valid_test_building("glass")},
            ]}),
        };
        let models = HashMap::from([("model-A".to_string(), input.clone())]);
        let post = bench.post_execute(&models).unwrap();
        assert_eq!(post.artifacts.len(), 2);
        let mut enriched = input;
        merge_minebench_post_execute(&mut enriched.raw, "model-A", &post.raw);
        let first = enriched.raw["per_task"][0]["output_file"].as_str().unwrap();
        let second = enriched.raw["per_task"][1]["output_file"].as_str().unwrap();
        assert_ne!(first, second);
        let report = bench.to_report_result(&enriched).unwrap();
        assert_eq!(report.artifacts.len(), 2);
    }

    #[test]
    fn test_shared_inline_aggregate_is_filtered_per_model() {
        let raw = serde_json::json!({"models": {
            "model-A": {"buildings": {
                "a-one": serde_json::from_str::<serde_json::Value>(&valid_test_building("stone")).unwrap(),
                "a-two": serde_json::from_str::<serde_json::Value>(&valid_test_building("glass")).unwrap()
            }},
            "model-B": {"buildings": {
                "b-one": serde_json::from_str::<serde_json::Value>(&valid_test_building("stone")).unwrap(),
                "b-two": serde_json::from_str::<serde_json::Value>(&valid_test_building("glass")).unwrap()
            }}
        }});
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: raw.clone(),
        };
        let model_a = minebench_result_for_model(&input, "model-A");
        let model_b = minebench_result_for_model(&input, "model-B");
        let outputs_a = minebench_task_outputs_for_model(&model_a.raw, &model_a.artifacts, "");
        let outputs_b = minebench_task_outputs_for_model(&model_b.raw, &model_b.artifacts, "");
        assert_eq!(outputs_a.len(), 2);
        assert_eq!(outputs_b.len(), 2);
        assert!(
            outputs_a
                .iter()
                .all(|output| output.model_name == "model-A")
        );
        assert!(
            outputs_b
                .iter()
                .all(|output| output.model_name == "model-B")
        );
        assert!(
            outputs_a
                .iter()
                .all(|output| !minebench_output_content(output).is_empty())
        );
    }

    #[test]
    fn test_shared_file_aggregate_selects_requested_model_before_resolution() {
        let temp = tempfile::tempdir().unwrap();
        let aggregate = temp.path().join("shared.json");
        let stone: serde_json::Value = serde_json::from_str(&valid_test_building("stone")).unwrap();
        let glass: serde_json::Value = serde_json::from_str(&valid_test_building("glass")).unwrap();
        std::fs::write(
            &aggregate,
            serde_json::json!({"models": {
                "model-A": {"buildings": {"castle": stone}},
                "model-B": {"buildings": {"castle": glass}}
            }})
            .to_string(),
        )
        .unwrap();
        let aggregate = aggregate.to_string_lossy().into_owned();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [{
                "passed": true, "categories": ["castle"], "output_file": aggregate
            }]}),
        };
        let outputs_a = minebench_task_outputs_for_model(
            &minebench_result_for_model(&input, "model-A").raw,
            &[],
            "model-A",
        );
        let outputs_b = minebench_task_outputs_for_model(
            &minebench_result_for_model(&input, "model-B").raw,
            &[],
            "model-B",
        );
        assert_eq!(outputs_a.len(), 1);
        assert_eq!(outputs_b.len(), 1);
        assert!(minebench_output_content(&outputs_a[0]).contains("stone"));
        assert!(minebench_output_content(&outputs_b[0]).contains("glass"));

        let artifact = crate::shared::Artifact {
            label: "Output".to_string(),
            path: aggregate,
            kind: "file".to_string(),
        };
        let fallback_b = minebench_task_outputs_for_model(
            &serde_json::json!({}),
            std::slice::from_ref(&artifact),
            "model-B",
        );
        assert_eq!(fallback_b.len(), 1);
        assert_eq!(fallback_b[0].model_name, "model-B");
        assert!(minebench_output_content(&fallback_b[0]).contains("glass"));
    }

    #[test]
    fn test_shared_nested_aggregate_paths_are_model_scoped() {
        let temp = tempfile::tempdir().unwrap();
        let aggregate = temp.path().join("shared.json");
        let stone: serde_json::Value = serde_json::from_str(&valid_test_building("stone")).unwrap();
        let glass: serde_json::Value = serde_json::from_str(&valid_test_building("glass")).unwrap();
        std::fs::write(
            &aggregate,
            serde_json::json!({"models": {
                "model-A": {"buildings": {"castle": stone}},
                "model-B": {"buildings": {"castle": glass}}
            }})
            .to_string(),
        )
        .unwrap();
        let aggregate = aggregate.to_string_lossy().into_owned();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"models": {
                "model-A": {"buildings": {"castle": {"output_file": aggregate}}},
                "model-B": {"buildings": {"castle": {"output_file": aggregate}}}
            }}),
        };
        let models = HashMap::from([
            ("model-A".to_string(), input.clone()),
            ("model-B".to_string(), input.clone()),
        ]);
        let output_dir = temp.path().join("requested");
        let post = post_execute_for_report(&models, Some(&output_dir)).unwrap();
        let bench = MinebenchBenchmark::default();
        let mut paths = Vec::new();
        for model_name in ["model-A", "model-B"] {
            let mut enriched = minebench_result_for_model(&input, model_name);
            merge_minebench_post_execute(&mut enriched.raw, model_name, &post.raw);
            let report = bench.to_report_result(&enriched).unwrap();
            assert_eq!(report.artifacts.len(), 1);
            let path = report.artifacts[0].path.clone();
            assert!(path.starts_with(&output_dir.to_string_lossy().into_owned()));
            paths.push(path);
        }
        assert_ne!(paths[0], paths[1]);
        assert!(
            std::fs::read_to_string(&paths[0])
                .unwrap()
                .contains("stone")
        );
        assert!(
            std::fs::read_to_string(&paths[1])
                .unwrap()
                .contains("glass")
        );
    }

    #[test]
    fn test_unscoped_and_duplicate_array_aggregate_selection() {
        let temp = tempfile::tempdir().unwrap();
        let stone: serde_json::Value = serde_json::from_str(&valid_test_building("stone")).unwrap();
        let map = temp.path().join("map.json");
        std::fs::write(
            &map,
            serde_json::json!({"buildings": {"castle": stone}}).to_string(),
        )
        .unwrap();
        let inputs = minebench_task_outputs_for_model(
            &serde_json::json!({"per_task": [{
                "passed": true, "categories": ["castle"], "output_file": map
            }]}),
            &[],
            "model-B",
        );
        assert_eq!(inputs.len(), 1);
        assert!(minebench_output_content(&inputs[0]).contains("stone"));

        let array = temp.path().join("array.json");
        std::fs::write(
            &array,
            serde_json::json!([
                {"name": "castle", "version": "1.0", "boxes": [], "lines": [],
                 "blocks": [{"x": 0, "y": 0, "z": 0, "type": "stone"}]},
                {"name": "castle", "version": "1.0", "boxes": [], "lines": [],
                 "blocks": [{"x": 0, "y": 0, "z": 0, "type": "glass"}]}
            ])
            .to_string(),
        )
        .unwrap();
        let outputs = minebench_task_outputs(&serde_json::json!({"per_task": [
            {"passed": true, "categories": ["castle"], "output_file": array},
            {"passed": true, "categories": ["castle"], "output_file": array}
        ]}));
        assert_eq!(outputs.len(), 2);
        assert!(minebench_output_content(&outputs[0]).contains("stone"));
        assert!(minebench_output_content(&outputs[1]).contains("glass"));
    }

    #[test]
    fn test_missing_model_aggregate_entry_does_not_use_whole_file() {
        let temp = tempfile::tempdir().unwrap();
        let aggregate = temp.path().join("aggregate.json");
        let building: serde_json::Value =
            serde_json::from_str(&valid_test_building("stone")).unwrap();
        std::fs::write(
            &aggregate,
            serde_json::json!({"models": {"model-A": {"buildings": {"castle": building}}}})
                .to_string(),
        )
        .unwrap();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [{
                "passed": true, "categories": ["castle"],
                "output_file": aggregate,
            }]}),
        };
        let outputs = minebench_task_outputs_for_model(
            &minebench_result_for_model(&input, "model-B").raw,
            &[],
            "model-B",
        );
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0].missing);
        assert!(minebench_output_content(&outputs[0]).is_empty());

        let models = HashMap::from([("model-B".to_string(), input.clone())]);
        let post = post_execute_for_report(&models, Some(temp.path())).unwrap();
        let mut enriched = minebench_result_for_model(&input, "model-B");
        merge_minebench_post_execute(&mut enriched.raw, "model-B", &post.raw);
        let report = MinebenchBenchmark::default()
            .to_report_result(&enriched)
            .unwrap();
        assert_eq!(report.raw["per_task"][0]["passed"], false);
        assert_eq!(
            report.scores["valid_buildings"].value,
            crate::shared::ScoreValue::Integer(0)
        );
        assert_eq!(
            report.scores["valid_json"].value,
            crate::shared::ScoreValue::Bool(false)
        );
    }

    #[test]
    fn test_custom_building_keys_do_not_collide_and_source_is_preserved() {
        let temp = tempfile::tempdir().unwrap();
        let shared = temp.path().join("shared.json");
        std::fs::write(&shared, valid_test_building("iron_block")).unwrap();
        let original = std::fs::read_to_string(&shared).unwrap();
        let shared = shared.to_string_lossy().into_owned();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [
                {"passed": true, "categories": ["castle-task-1"], "output_file": shared,
                 "json_output": valid_test_building("glass")},
                {"passed": true, "categories": ["castle"], "output_file": shared,
                 "json_output": valid_test_building("stone")},
            ]}),
        };
        let config = serde_json::from_value(serde_json::json!({
            "output_dir": temp.path().join("out"), "run_id": "collision-test"
        }))
        .unwrap();
        let bench = MinebenchBenchmark::default();
        bench.pre_execute(&config).unwrap();
        let models = HashMap::from([("model-A".to_string(), input.clone())]);
        let post = bench.post_execute(&models).unwrap();
        let mut enriched = input;
        merge_minebench_post_execute(&mut enriched.raw, "model-A", &post.raw);
        assert!(
            enriched.raw["per_task"][0]["json_output"]
                .as_str()
                .unwrap()
                .contains("glass")
        );
        assert!(
            enriched.raw["per_task"][1]["json_output"]
                .as_str()
                .unwrap()
                .contains("stone")
        );
        assert_eq!(std::fs::read_to_string(&shared).unwrap(), original);
        let report = bench.to_report_result(&enriched).unwrap();
        assert_eq!(report.artifacts.len(), 2);
        let contents: Vec<String> = report
            .artifacts
            .iter()
            .map(|artifact| std::fs::read_to_string(&artifact.path).unwrap())
            .collect();
        assert!(contents.iter().any(|content| content.contains("glass")));
        assert!(contents.iter().any(|content| content.contains("stone")));
    }

    #[test]
    fn test_direct_shared_paths_are_unique_during_report_conversion() {
        let temp = tempfile::tempdir().unwrap();
        let shared = temp.path().join("shared.json");
        std::fs::write(&shared, valid_test_building("stone")).unwrap();
        let shared = shared.to_string_lossy().into_owned();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [
                {"passed": true, "categories": ["castle"], "output_file": shared,
                 "json_output": valid_test_building("stone")},
                {"passed": true, "categories": ["dragon"], "output_file": shared,
                 "json_output": valid_test_building("glass")},
            ]}),
        };
        let report = MinebenchBenchmark::default()
            .to_report_result(&input)
            .unwrap();
        assert_eq!(report.artifacts.len(), 2);
        assert_ne!(report.artifacts[0].path, report.artifacts[1].path);
        assert_ne!(
            report.raw["per_task"][0]["output_file"],
            report.raw["per_task"][1]["output_file"]
        );
        let contents: Vec<String> = report
            .artifacts
            .iter()
            .map(|artifact| std::fs::read_to_string(&artifact.path).unwrap())
            .collect();
        assert!(contents.iter().any(|content| content.contains("stone")));
        assert!(contents.iter().any(|content| content.contains("glass")));
    }

    #[test]
    fn test_per_task_aggregate_preserves_direct_building_json() {
        let temp = tempfile::tempdir().unwrap();
        let aggregate = temp.path().join("aggregate.json");
        let building: serde_json::Value =
            serde_json::from_str(&valid_test_building("stone")).unwrap();
        std::fs::write(
            &aggregate,
            serde_json::json!({"models": {"model-A": {"buildings": {"castle": building}}}})
                .to_string(),
        )
        .unwrap();
        let input = BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: serde_json::json!({"per_task": [{
                "passed": true, "categories": ["castle"],
                "output_file": aggregate,
            }]}),
        };
        let report = MinebenchBenchmark::default()
            .to_report_result(&input)
            .unwrap();
        assert_eq!(report.artifacts.len(), 1);
        assert_eq!(
            report.scores["valid_buildings"].value,
            crate::shared::ScoreValue::Integer(1)
        );
    }

    #[test]
    fn test_building_validation_rejects_empty_and_malformed_json() {
        assert!(validate_minebench_building_json(&valid_test_building("stone")).is_ok());
        for invalid in [
            "null",
            "[]",
            "{}",
            r#"{"version":"1.0","boxes":[],"lines":[],"blocks":[]}"#,
            r#"{"version":"1.0","blocks":[{"x":0,"y":0,"z":0}]}"#,
            r#"{"version":"1.0","blocks":"not-an-array"}"#,
        ] {
            assert!(
                validate_minebench_building_json(invalid).is_err(),
                "expected invalid building JSON: {invalid}"
            );
        }
    }

    #[test]
    fn test_output_paths_are_run_and_model_scoped() {
        let first = minebench_output_path(Path::new("output"), "run-a", "Model A", "castle");
        let second = minebench_output_path(Path::new("output"), "run-b", "Model A", "castle");
        let other_model = minebench_output_path(Path::new("output"), "run-a", "Model B", "castle");
        assert_ne!(first, second);
        assert_ne!(first, other_model);
        assert!(first.contains("run-a"));
        assert!(first.contains("Model_A"));
        let task_zero =
            minebench_output_path_for_task(Path::new("output"), "run-a", "Model A", "castle", 0);
        let task_one =
            minebench_output_path_for_task(Path::new("output"), "run-a", "Model A", "castle", 1);
        assert_ne!(task_zero, task_one);
        let hyphenated_model =
            minebench_output_path(Path::new("output"), "run-a", "Model-A", "castle");
        assert_ne!(first, hyphenated_model);
    }
}
