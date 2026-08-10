//! MazeEval Benchmark
//!
//! Maze navigation benchmark for spatial reasoning.
//! Generates mazes algorithmically (DFS recursive backtracking) and presents
//! them as text grids. The LLM uses a move(direction) tool to navigate.

use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use rand::prelude::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

/// Difficulty levels that scale maze size.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
enum MazeDifficulty {
    Easy,   // 5x5, 7x7
    Medium, // 9x9, 11x11
    Hard,   // 13x13, 15x15
}

impl MazeDifficulty {
    fn label(&self) -> &'static str {
        match self {
            MazeDifficulty::Easy => "easy",
            MazeDifficulty::Medium => "medium",
            MazeDifficulty::Hard => "hard",
        }
    }

    fn sizes(&self) -> &[(usize, usize)] {
        match self {
            MazeDifficulty::Easy => &[(5, 5), (7, 7)],
            MazeDifficulty::Medium => &[(9, 9), (11, 11)],
            MazeDifficulty::Hard => &[(13, 13), (15, 15)],
        }
    }
}

#[derive(Clone)]
struct MazeInstance {
    pub id: u32,
    pub maze: Vec<Vec<char>>,
    pub start: (usize, usize),
    pub goal: (usize, usize),
    pub optimal_path_len: usize,
    pub size: (usize, usize),
    pub difficulty: MazeDifficulty,
}

struct MazeState {
    instances: Vec<MazeInstance>,
    current_idx: usize,
    seed: u64,
    max_moves: usize,
}

pub struct MazeEvalBenchmark {
    state: Mutex<MazeState>,
}

impl Default for MazeEvalBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(MazeState {
                instances: Vec::new(),
                current_idx: 0,
                seed: 42,
                max_moves: 100,
            }),
        }
    }
}

/// Maze generation result: (grid, start_pos, goal_pos).
type MazeGenResult = (Vec<Vec<char>>, (usize, usize), (usize, usize));

/// Generate a maze using DFS recursive backtracking.
fn generate_maze(rows: usize, cols: usize, rng: &mut StdRng) -> MazeGenResult {
    // Ensure dimensions are odd
    let rows = if rows.is_multiple_of(2) {
        rows + 1
    } else {
        rows
    };
    let cols = if cols.is_multiple_of(2) {
        cols + 1
    } else {
        cols
    };

    // Initialize maze with all walls
    let mut maze = vec![vec!['#'; cols]; rows];

    // DFS recursive backtracking (iterative with explicit stack)
    let start = (1, 1);
    maze[start.0][start.1] = ' ';

    let mut stack = vec![start];
    while let Some((r, c)) = stack.pop() {
        // Get unvisited neighbors (cells that are 2 away)
        let mut neighbors = vec![
            (r.saturating_sub(2), c),
            (r + 2, c),
            (r, c.saturating_sub(2)),
            (r, c + 2),
        ];
        neighbors.shuffle(rng);

        for (nr, nc) in neighbors {
            if nr > 0 && nr < rows - 1 && nc > 0 && nc < cols - 1 && maze[nr][nc] == '#' {
                // Carve passage
                maze[(r + nr) / 2][(c + nc) / 2] = ' ';
                maze[nr][nc] = ' ';
                stack.push((nr, nc));
            }
        }
    }

    // Set start and goal — goal is a random path cell far from start
    let goal = {
        let start_r = start.0 as isize;
        let start_c = start.1 as isize;
        let min_dist = rows / 2;
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        for (r, row) in maze.iter().enumerate().take(rows - 1).skip(1) {
            for (c, cell) in row.iter().enumerate().take(cols - 1).skip(1) {
                if *cell == ' '
                    && (r as isize - start_r).abs() + (c as isize - start_c).abs()
                        >= min_dist as isize
                {
                    candidates.push((r, c));
                }
            }
        }
        candidates.shuffle(rng);
        if candidates.is_empty() {
            // Fallback: just use the opposite corner
            (rows - 2, cols - 2)
        } else {
            candidates[0]
        }
    };
    maze[start.0][start.1] = 'S';
    maze[goal.0][goal.1] = 'G';

    (maze, start, goal)
}

/// BFS to find optimal path length.
fn bfs_optimal_path(maze: &[Vec<char>], start: (usize, usize), goal: (usize, usize)) -> usize {
    let rows = maze.len();
    let cols = maze[0].len();

    let mut visited = vec![vec![false; cols]; rows];
    let mut queue: VecDeque<((usize, usize), usize)> = VecDeque::new();
    queue.push_back((start, 0));
    visited[start.0][start.1] = true;

    while let Some(((r, c), dist)) = queue.pop_front() {
        if (r, c) == goal {
            return dist;
        }
        for (dr, dc) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr >= 0 && nr < rows as isize && nc >= 0 && nc < cols as isize {
                let nr = nr as usize;
                let nc = nc as usize;
                if !visited[nr][nc] && maze[nr][nc] != '#' {
                    visited[nr][nc] = true;
                    queue.push_back(((nr, nc), dist + 1));
                }
            }
        }
    }
    usize::MAX // unreachable
}

/// Render maze with player position.
fn render_maze(maze: &[Vec<char>], player_pos: (usize, usize)) -> String {
    let mut lines = Vec::new();
    for (r, row) in maze.iter().enumerate() {
        let mut line = String::new();
        for (c, &cell) in row.iter().enumerate() {
            if (r, c) == player_pos {
                line.push('P');
            } else {
                line.push(cell);
            }
        }
        lines.push(line);
    }
    lines.join("\n")
}

/// Process a move command. Returns (new_position, moved, hit_wall, at_goal).
/// For unknown directions, returns (pos, false, true, false) — treated as a wall hit
/// so the model gets feedback that the move was invalid.
fn process_move(
    maze: &[Vec<char>],
    pos: (usize, usize),
    direction: &str,
) -> ((usize, usize), bool, bool, bool) {
    let (dr, dc) = match direction {
        "north" => (-1isize, 0),
        "south" => (1, 0),
        "east" => (0, 1),
        "west" => (0, -1),
        _ => return (pos, false, true, false), // unknown direction = wall hit (provides feedback)
    };

    let rows = maze.len();
    let cols = maze[0].len();

    let nr = pos.0 as isize + dr;
    let nc = pos.1 as isize + dc;

    if nr < 0 || nr >= rows as isize || nc < 0 || nc >= cols as isize {
        return (pos, false, true, false); // out of bounds = wall
    }

    let nr = nr as usize;
    let nc = nc as usize;

    if maze[nr][nc] == '#' {
        return (pos, false, true, false); // wall
    }

    let at_goal = maze[nr][nc] == 'G';
    ((nr, nc), true, false, at_goal)
}

impl Benchmark for MazeEvalBenchmark {
    fn name(&self) -> &str {
        "maze_eval"
    }

    fn display_name(&self) -> &'static str {
        "MazeEval"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::Reasoning
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let num_samples: Option<usize> = config
            .get("num_samples")
            .and_then(|v| v.as_f64())
            .map(|v| v as usize);
        let seed = config
            .get("seed")
            .and_then(|v| v.as_f64())
            .map(|v| v as u64)
            .unwrap_or(42);
        let max_moves = config
            .get("max_moves")
            .and_then(|v| v.as_f64())
            .map(|v| v as usize)
            .unwrap_or(100);
        let difficulties_filter = config
            .get("difficulties")
            .and_then(|v| v.as_str())
            .map(|s| {
                s.split(',')
                    .map(|d| d.trim().to_lowercase())
                    .collect::<Vec<_>>()
            });
        let repeats_per_size = config
            .get("repeats_per_size")
            .and_then(|v| v.as_f64())
            .map(|v| v as usize)
            .unwrap_or(5);

        let all_difficulties = vec![
            MazeDifficulty::Easy,
            MazeDifficulty::Medium,
            MazeDifficulty::Hard,
        ];
        let difficulties: Vec<MazeDifficulty> = match difficulties_filter {
            Some(ref filter) => all_difficulties
                .into_iter()
                .filter(|d| filter.contains(&d.label().to_string()))
                .collect(),
            None => all_difficulties,
        };

        let mut rng = StdRng::seed_from_u64(seed);
        let mut instances = Vec::new();
        let mut instance_id = 0u32;

        for diff in &difficulties {
            for &(rows, cols) in diff.sizes() {
                for _repeat in 0..repeats_per_size {
                    let (maze, start, goal) = generate_maze(rows, cols, &mut rng);
                    let optimal = bfs_optimal_path(&maze, start, goal);
                    if optimal == usize::MAX {
                        // Skip unsolvable mazes (shouldn't happen with DFS backtracking)
                        continue;
                    }
                    instances.push(MazeInstance {
                        id: instance_id,
                        maze,
                        start,
                        goal,
                        optimal_path_len: optimal,
                        size: (rows, cols),
                        difficulty: *diff,
                    });
                    instance_id += 1;
                }
            }
        }

        // Shuffle
        instances.shuffle(&mut rng);

        // Limit samples
        if let Some(n) = num_samples
            && n < instances.len()
        {
            instances.truncate(n);
        }

        println!(
            "MazeEval: {} mazes generated (seed={})",
            instances.len(),
            seed
        );

        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.instances = instances;
        state.current_idx = 0;
        state.seed = seed;
        state.max_moves = max_moves;
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (instance, idx, max_moves) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if state.current_idx >= state.instances.len() {
                return Ok(None);
            }
            let idx = state.current_idx;
            let instance = state.instances[idx].clone();
            state.current_idx += 1;
            (instance, idx, state.max_moves)
        };

        let difficulty = instance.difficulty.label();

        // Clear history from previous maze evaluation
        tracker.clear_history();

        // Define tools
        let tools: Vec<serde_json::Value> = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "move",
                "description": "Move one step in the specified direction (north, south, east, west).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "direction": {
                            "type": "string",
                            "enum": ["north", "south", "east", "west"]
                        }
                    },
                    "required": ["direction"]
                }
            }
        })];

        let system = "You are navigating a maze. The maze is shown as a grid where:\n  '#' = wall, ' ' = path, 'S' = start, 'G' = goal, 'P' = your position.\nUse the move tool to navigate from S to G. You cannot move through walls.";

        let maze_view = render_maze(&instance.maze, instance.start);
        let prompt = format!(
            "Navigate from S to G in this maze:\n\n{}\n\nYour position: ({}, {})\nGoal position: ({}, {})\n\nUse the move tool to navigate. Move one step at a time.",
            maze_view, instance.start.0, instance.start.1, instance.goal.0, instance.goal.1
        );

        let mut pos = instance.start;
        let mut steps = 0;
        let mut wall_hits = 0;
        let mut reached_goal = false;
        let mut prompt_text = prompt.clone();

        for _move in 0..max_moves {
            let (_text, tool_calls) = tracker.chat_completion_with_tools(
                &model.model_name,
                system,
                &prompt_text,
                tools.clone(),
                None,
                true,
            )?;

            tracker.record_tool_calls(&tool_calls, &tools);

            if tool_calls.is_empty() {
                break;
            }

            for tc in &tool_calls {
                if tc.name == "move"
                    && let Some(direction) = tc.arguments.get("direction").and_then(|v| v.as_str())
                {
                    let (new_pos, moved, hit_wall, at_goal) =
                        process_move(&instance.maze, pos, direction);
                    pos = new_pos;
                    steps += 1;
                    if hit_wall {
                        wall_hits += 1;
                    }
                    if at_goal {
                        reached_goal = true;
                        let result = serde_json::json!({
                            "moved": true,
                            "position": {"row": pos.0, "col": pos.1},
                            "at_goal": true,
                            "step": steps
                        });
                        tracker.append_tool_result(&tc.id, &result.to_string());
                        break;
                    }

                    let maze_view = render_maze(&instance.maze, pos);
                    let result = serde_json::json!({
                        "moved": moved,
                        "position": {"row": pos.0, "col": pos.1},
                        "at_goal": false,
                        "step": steps,
                        "maze_view": maze_view
                    });
                    tracker.append_tool_result(&tc.id, &result.to_string());

                    prompt_text = format!(
                        "You are at position ({}, {}). Navigate to the goal at ({}, {}).\n\nCurrent maze view:\n{}\n\nStep: {}",
                        pos.0, pos.1, instance.goal.0, instance.goal.1, maze_view, steps
                    );
                }
            }

            if reached_goal {
                break;
            }
        }

        // Calculate efficiency ratio
        let efficiency = if instance.optimal_path_len > 0 {
            instance.optimal_path_len as f64 / steps.max(1) as f64
        } else {
            0.0
        };

        let is_correct = reached_goal;

        Ok(Some(
            TaskResult::new(
                format!("task-{}", idx),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![difficulty.to_string()],
            )
            .with_metadata(Some(serde_json::json!({
                "maze_id": instance.id,
                "difficulty": difficulty,
                "maze_size": format!("{}x{}", instance.size.0, instance.size.1),
                "reached_goal": is_correct,
                "steps": steps,
                "wall_hits": wall_hits,
                "optimal_path_len": instance.optimal_path_len,
                "efficiency": (efficiency * 100.0).round() / 100.0,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        let raw = &b.raw;
        use crate::shared::{BreakdownTable, Score, ScoreUnit};

        // Build difficulty breakdown
        let mut diff_rows = BTreeMap::new();
        let mut total_steps = 0i64;
        let mut total_wall_hits = 0i64;
        let mut total_efficiency = 0.0;
        let mut total_count = 0i64;

        if let Some(per_task) = raw.get("per_task").and_then(|v| v.as_array()) {
            let mut diff_map: BTreeMap<String, (i64, i64)> = BTreeMap::new();
            for task in per_task {
                if let Some(cats) = task.get("categories").and_then(|v| v.as_array()) {
                    for cat in cats {
                        if let Some(diff_name) = cat.as_str() {
                            let entry = diff_map.entry(diff_name.to_string()).or_insert((0, 0));
                            entry.1 += 1;
                            if task
                                .get("passed")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false)
                            {
                                entry.0 += 1;
                            }
                        }
                    }
                }
                // Aggregate metrics from metadata
                if let Some(meta) = task.get("metadata").and_then(|v| v.as_object()) {
                    total_steps += meta.get("steps").and_then(|v| v.as_i64()).unwrap_or(0);
                    total_wall_hits += meta.get("wall_hits").and_then(|v| v.as_i64()).unwrap_or(0);
                    total_efficiency += meta
                        .get("efficiency")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    total_count += 1;
                }
            }
            for (diff, (corr, total)) in diff_map {
                let acc = if total > 0 {
                    corr as f64 / total as f64
                } else {
                    0.0
                };
                let mut row_scores = BTreeMap::new();
                row_scores.insert(
                    "success_rate".to_string(),
                    Score::float(acc * 100.0, ScoreUnit::Percent),
                );
                row_scores.insert(
                    "successes".to_string(),
                    Score::integer(corr, ScoreUnit::Count),
                );
                row_scores.insert(
                    "attempts".to_string(),
                    Score::integer(total, ScoreUnit::Count),
                );
                diff_rows.insert(diff, row_scores);
            }
        }

        let mut scores = b.scores.clone();
        // Add average metrics
        if total_count > 0 {
            scores.insert(
                "avg_steps".to_string(),
                Score::float(
                    (total_steps as f64 / total_count as f64).round() / 10.0 * 10.0,
                    ScoreUnit::None,
                )
                .higher_is_better(false),
            );
            scores.insert(
                "avg_wall_hits".to_string(),
                Score::float(
                    (total_wall_hits as f64 / total_count as f64).round() / 10.0 * 10.0,
                    ScoreUnit::None,
                )
                .higher_is_better(false),
            );
            scores.insert(
                "avg_efficiency".to_string(),
                Score::float(
                    (total_efficiency / total_count as f64 * 100.0).round() / 100.0 * 100.0,
                    ScoreUnit::Percent,
                )
                .higher_is_better(true),
            );
        }

        let mut breakdowns = BTreeMap::new();
        if !diff_rows.is_empty() {
            breakdowns.insert(
                "difficulty".to_string(),
                BreakdownTable {
                    title: "Success Rate by Difficulty".to_string(),
                    rows: diff_rows,
                },
            );
        }

        Ok(BenchmarkResult {
            scores,
            breakdowns,
            error_classification: BTreeMap::new(),
            artifacts: vec![],
            diagnostics: vec![],
            raw: raw.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_maze_basic() {
        let mut rng = StdRng::seed_from_u64(42);
        let (maze, start, goal) = generate_maze(5, 5, &mut rng);
        assert_eq!(maze.len(), 5);
        assert_eq!(maze[0].len(), 5);
        assert_eq!(start, (1, 1));
        // Goal is now randomized — just verify it's valid
        assert!(goal.0 > 0 && goal.0 < maze.len() - 1);
        assert!(goal.1 > 0 && goal.1 < maze[0].len() - 1);
        assert_eq!(maze[start.0][start.1], 'S');
        assert_eq!(maze[goal.0][goal.1], 'G');
    }

    #[test]
    fn generate_maze_odd_dimensions() {
        let mut rng = StdRng::seed_from_u64(42);
        let (maze, _, _) = generate_maze(6, 6, &mut rng);
        // Should be padded to odd dimensions
        assert_eq!(maze.len(), 7);
        assert_eq!(maze[0].len(), 7);
    }

    #[test]
    fn bfs_optimal_path_finds_path() {
        let mut rng = StdRng::seed_from_u64(42);
        let (maze, start, goal) = generate_maze(5, 5, &mut rng);
        let path_len = bfs_optimal_path(&maze, start, goal);
        assert!(path_len < usize::MAX, "Maze should be solvable");
        assert!(path_len > 0, "Path should be non-zero length");
    }

    #[test]
    fn render_maze_shows_player() {
        let maze = vec![
            vec!['#', '#', '#', '#', '#'],
            vec!['#', 'S', ' ', ' ', '#'],
            vec!['#', '#', '#', ' ', '#'],
            vec!['#', ' ', ' ', 'G', '#'],
            vec!['#', '#', '#', '#', '#'],
        ];
        let rendered = render_maze(&maze, (1, 1));
        assert!(rendered.contains("P"));
    }

    #[test]
    fn process_move_valid_move() {
        let maze = vec![
            vec!['#', '#', '#'],
            vec!['#', ' ', ' '],
            vec!['#', ' ', '#'],
        ];
        let (new_pos, moved, hit_wall, _at_goal) = process_move(&maze, (1, 1), "east");
        assert!(moved);
        assert!(!hit_wall);
        assert_eq!(new_pos, (1, 2));
    }

    #[test]
    fn process_move_wall_collision() {
        let maze = vec![
            vec!['#', '#', '#'],
            vec!['#', ' ', '#'],
            vec!['#', ' ', '#'],
        ];
        let (new_pos, moved, hit_wall, _at_goal) = process_move(&maze, (1, 1), "east");
        assert!(!moved);
        assert!(hit_wall);
        assert_eq!(new_pos, (1, 1)); // stays in place
    }

    #[test]
    fn process_move_goal_detection() {
        let maze = vec![
            vec!['#', '#', '#'],
            vec!['#', ' ', 'G'],
            vec!['#', '#', '#'],
        ];
        let (new_pos, moved, hit_wall, at_goal) = process_move(&maze, (1, 1), "east");
        assert!(moved);
        assert!(!hit_wall);
        assert!(at_goal);
        assert_eq!(new_pos, (1, 2));
    }

    #[test]
    fn maze_generation_reproducible() {
        let mut rng1 = StdRng::seed_from_u64(123);
        let (maze1, _, _) = generate_maze(7, 7, &mut rng1);

        let mut rng2 = StdRng::seed_from_u64(123);
        let (maze2, _, _) = generate_maze(7, 7, &mut rng2);

        assert_eq!(maze1, maze2, "Same seed should produce same maze");
    }

    #[test]
    fn difficulty_sizes() {
        assert_eq!(MazeDifficulty::Easy.sizes(), &[(5, 5), (7, 7)]);
        assert_eq!(MazeDifficulty::Medium.sizes(), &[(9, 9), (11, 11)]);
        assert_eq!(MazeDifficulty::Hard.sizes(), &[(13, 13), (15, 15)]);
    }

    #[test]
    fn process_move_unknown_direction() {
        let maze = vec![
            vec!['#', '#', '#'],
            vec!['#', ' ', ' '],
            vec!['#', ' ', '#'],
        ];
        let (new_pos, moved, hit_wall, _at_goal) = process_move(&maze, (1, 1), "up");
        // Unknown direction should stay in place, report as wall hit (provides feedback)
        assert!(!moved);
        assert!(hit_wall);
        assert_eq!(new_pos, (1, 1)); // stays in place
    }
}
