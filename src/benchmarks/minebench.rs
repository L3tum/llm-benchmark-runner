use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::shared::{Artifact, BenchmarkCategory, BenchmarkResult, Score, ScoreUnit, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::Mutex;

pub struct MinebenchBenchmark {
    state: Mutex<MinebenchState>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct MinebenchState {
    buildings: Vec<(String, String)>, // (key, build description)
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
}

impl Default for MinebenchBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(MinebenchState {
                buildings: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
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
    fn name(&self) -> &str {
        "minebench"
    }

    fn display_name(&self) -> &'static str {
        "Minebench"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Creative
    }

    fn supports_task_resume(&self) -> bool {
        true
    }

    fn load_completed_ids(&self, ids: &std::collections::HashSet<String>) -> usize {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let matched = ids.iter().filter(|id| {
            id.strip_prefix("task-")
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n < state.buildings.len())
        }).count();
        state.completed_ids = ids.clone();
        matched
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let buildings = configured_buildings(config)?;
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.buildings = buildings;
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
        let (idx, building_key, build) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if state.current_idx >= state.buildings.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{}", idx)) {
                    state.current_idx += 1;
                    continue;
                }
                let (building_key, build) = state.buildings[idx].clone();
                state.current_idx += 1;
                break (idx, building_key, build);
            }
        };

        let prompt = MINEBENCH_PROMPT_TEMPLATE.replace("{build}", &build);
        let response = tracker.chat_completion(&model.model_name, "", &prompt)?;

        let json_output = extract_json_response(&response);
        let validation_error = match serde_json::from_str::<serde_json::Value>(&json_output) {
            Ok(_) => None,
            Err(err) => Some(err.to_string()),
        };
        let json_valid = validation_error.is_none();

        let output_file = format!(
            "output/{}-minebench-{}.json",
            sanitize_filename(&model.display_name),
            sanitize_filename(&building_key)
        );

        Ok(Some(
            TaskResult::new(
                format!("task-{}", idx),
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
        let raw = &b.raw;

        // Custom buildings tracking (still from raw)
        let (total_buildings, valid_buildings, output_files) = {
            if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
                let total = per_task.len() as i64;
                let valid = per_task
                    .iter()
                    .filter(|t| t.get("passed").and_then(|v| v.as_bool()).unwrap_or(false))
                    .count() as i64;
                let files: Vec<String> = per_task
                    .iter()
                    .filter_map(|t| {
                        t.get("output_file")
                            .and_then(|v| v.as_str())
                            .map(String::from)
                    })
                    .collect();
                (total, valid, files)
            } else {
                (
                    raw.get("total_buildings")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(1),
                    raw.get("valid_buildings")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0),
                    vec![],
                )
            }
        };

        let json_valid = total_buildings == valid_buildings;

        // Standard scores from typed b.scores (accuracy, tokens, tool calls)
        let mut scores =
            crate::shared::to_report_scores_from_result(b, "pass_rate", "accuracy", false);

        // Add custom Minebench scores on top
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

        let artifacts: Vec<Artifact> = output_files
            .into_iter()
            .filter(|f| !f.is_empty())
            .map(|path| Artifact {
                label: "Output".to_string(),
                path,
                kind: "file".to_string(),
            })
            .collect();

        Ok(BenchmarkResult {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts,
            diagnostics: vec![],
            raw: raw.clone(),
        })
    }

    fn post_execute(
        &self,
        model_results: &HashMap<String, BenchmarkResult>,
    ) -> Result<BenchmarkResult> {
        fs::create_dir_all("output")?;
        let mut outputs = serde_json::Map::new();

        for (model_name, b) in model_results {
            let raw = &b.raw;
            // Try the new per_task format first
            if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
                let mut model_outputs = serde_json::Map::new();
                for task in per_task {
                    let building_key = task
                        .get("categories")
                        .and_then(|v| v.as_array())
                        .and_then(|arr| arr.first())
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown")
                        .to_string();
                    let output_file = task
                        .get("output_file")
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| {
                            format!(
                                "output/{}-minebench-{}.json",
                                sanitize_filename(model_name),
                                sanitize_filename(&building_key)
                            )
                        });
                    let json_output = task
                        .get("json_output")
                        .and_then(|v| v.as_str())
                        .or_else(|| task.get("raw_response").and_then(|v| v.as_str()))
                        .unwrap_or("");

                    if let Some(parent) = Path::new(&output_file).parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&output_file, json_output)?;
                    model_outputs.insert(
                        building_key.clone(),
                        serde_json::json!({ "output_file": output_file }),
                    );
                }
                outputs.insert(model_name.clone(), serde_json::Value::Object(model_outputs));
            } else if let Some(minebench) = raw.get("minebench") {
                // Backward-compatible path for old format
                let mut model_outputs = serde_json::Map::new();
                if let Some(buildings) = minebench.get("buildings").and_then(|v| v.as_object()) {
                    for (building_key, result) in buildings {
                        let output_file = result
                            .get("output_file")
                            .and_then(|v| v.as_str())
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| {
                                format!(
                                    "output/{}-minebench-{}.json",
                                    sanitize_filename(model_name),
                                    sanitize_filename(building_key)
                                )
                            });
                        let json_output = result
                            .get("json_output")
                            .and_then(|v| v.as_str())
                            .or_else(|| result.get("raw_response").and_then(|v| v.as_str()))
                            .unwrap_or("");

                        if let Some(parent) = Path::new(&output_file).parent() {
                            fs::create_dir_all(parent)?;
                        }
                        fs::write(&output_file, json_output)?;
                        model_outputs.insert(
                            building_key.clone(),
                            serde_json::json!({ "output_file": output_file }),
                        );
                    }
                }
                outputs.insert(model_name.clone(), serde_json::Value::Object(model_outputs));
            }
        }

        let raw_json = serde_json::json!({ "minebench_outputs": outputs });
        Ok(BenchmarkResult {
            scores: BTreeMap::new(),
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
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
            state: Mutex::new(MinebenchState {
                buildings: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
            }),
        }
    }
}

impl Benchmark for MinebenchToolsBenchmark {
    fn name(&self) -> &str {
        "minebench_tools"
    }

    fn display_name(&self) -> &'static str {
        "Minebench (Tools)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Creative
    }

    fn supports_task_resume(&self) -> bool {
        true
    }

    fn load_completed_ids(&self, ids: &std::collections::HashSet<String>) -> usize {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let matched = ids.iter().filter(|id| {
            id.strip_prefix("task-")
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n < state.buildings.len())
        }).count();
        state.completed_ids = ids.clone();
        matched
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let buildings = configured_buildings(config)?;
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.buildings = buildings;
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
        let (idx, building_key, build) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if state.current_idx >= state.buildings.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{}", idx)) {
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
            "Build the following: {}\n\nUse the add_box, add_line, and add_block tools to construct this building. Call each tool for every element you want to add. Be detailed and thorough.",
            build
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
                format!("task-{}", idx),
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
                    .filter(|t| t.get("passed").and_then(|v| v.as_bool()).unwrap_or(false))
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
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let tc_total = raw
            .get("tool_calls_total")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);

        Ok(BenchmarkResult {
            scores,
            breakdowns: BTreeMap::new(),
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![crate::reports::model::Diagnostic {
                level: "info".to_string(),
                message: format!(
                    "Minebench (Tools): {} valid out of {}, tool calls: {} valid/{} total",
                    valid, total, tc_valid, tc_total
                ),
            }],
            raw: raw.clone(),
        })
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
}
