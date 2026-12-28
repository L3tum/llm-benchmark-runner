//! LLM SQL Benchmark — AdventureWorks Edition
//!
//! Evaluates LLM SQL generation capabilities against the AdventureWorks dataset.
//! Downloads CSV tables at runtime from the official nlothian benchmark repo,
//! imports them into a temporary SQLite database via rusqlite, and runs
//! multi-turn tool-calling: LLM writes SQL -> we execute it -> validate results.
//! No external CLI dependencies (rusqlite bundles SQLite).

use crate::benchmarks::Benchmark;
use crate::config::Model;
use crate::download::download_with_retry_bytes;
use crate::shared::{BenchmarkCategory, BenchmarkResult, TaskResult};
use crate::token_tracker::TokenTracker;
use anyhow::Result;
use csv::ReaderBuilder;
use rand::prelude::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rusqlite::{Connection, params};
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum SqlDifficulty {
    Trivial,
    Easy,
    Medium,
    Hard,
}

impl SqlDifficulty {
    fn label(&self) -> &'static str {
        match self {
            SqlDifficulty::Trivial => "trivial",
            SqlDifficulty::Easy => "easy",
            SqlDifficulty::Medium => "medium",
            SqlDifficulty::Hard => "hard",
        }
    }
}

impl std::fmt::Display for SqlDifficulty {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.label())
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SqlQuestion {
    pub id: u32,
    pub question: String,
    pub difficulty: SqlDifficulty,
    pub expected_columns: Vec<String>,
    pub expected_row_count: Option<usize>,
    pub expected_first_row: Option<serde_json::Value>,
}

struct SqlState {
    questions: Vec<SqlQuestion>,
    current_idx: usize,
    completed_ids: std::collections::HashSet<String>,
    db_path: Option<PathBuf>,
}

pub struct SqlBenchmark {
    state: Mutex<SqlState>,
}

impl Default for SqlBenchmark {
    fn default() -> Self {
        Self {
            state: Mutex::new(SqlState {
                questions: Vec::new(),
                current_idx: 0,
                completed_ids: std::collections::HashSet::new(),
                db_path: None,
            }),
        }
    }
}

impl Drop for SqlBenchmark {
    fn drop(&mut self) {
        if let Ok(state) = self.state.lock()
            && let Some(ref path) = state.db_path
        {
            let _ = std::fs::remove_file(path);
        }
    }
}

// ─── CSV / Data Loading ─────────────────────────────────────────────────────

/// GitHub raw URLs for AdventureWorks CSV tables from the nlothian benchmark.
const CSV_BASE: &str = "https://raw.githubusercontent.com/nlothian/llm-sql-benchmark/main/packages/data-adventureworks/assets/tables";

const TABLE_CSV_FILES: &[(&str, &str)] = &[
    ("Customer", "Customer.csv"),
    ("Date", "Date.csv"),
    ("Product", "Product.csv"),
    ("Reseller", "Reseller.csv"),
    ("Sales", "Sales.csv"),
    ("Sales_Order", "Sales_Order.csv"),
    ("Sales_Territory", "Sales_Territory.csv"),
];

/// Download a CSV file from GitHub and import it into the SQLite connection.
fn download_and_import_csv(
    conn: &mut Connection,
    table_name: &str,
    csv_filename: &str,
) -> Result<()> {
    let url = format!("{}/{}", CSV_BASE, csv_filename);
    let user_agent = "llm-benchmark-runner/0.1";

    println!("  Downloading {} ({}) ...", table_name, csv_filename);
    let bytes = download_with_retry_bytes(&url, 3, 120, user_agent)?;
    import_csv(conn, table_name, &bytes)?;
    Ok(())
}

/// Parse CSV bytes and INSERT rows into the given table (all TEXT columns).
fn import_csv(conn: &mut Connection, table_name: &str, csv_bytes: &[u8]) -> Result<()> {
    let mut reader = ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(Cursor::new(csv_bytes));

    let headers = reader
        .headers()
        .map_err(|e| anyhow::anyhow!("Failed to read CSV headers for {}: {}", table_name, e))?
        .clone();

    let num_cols = headers.len();
    let col_names_quoted: Vec<String> = headers
        .iter()
        .map(|h| format!("\"{}\"", h.replace('"', "\"\"")))
        .collect();

    // Create table with all TEXT columns
    let create_sql = format!(
        "CREATE TABLE IF NOT EXISTS {} ({})",
        table_name,
        col_names_quoted.join(", ")
    );
    conn.execute_batch(&create_sql)
        .map_err(|e| anyhow::anyhow!("Failed to create table {}: {}", table_name, e))?;

    let mut row_count = 0;
    let tx = conn
        .transaction()
        .map_err(|e| anyhow::anyhow!("Failed to begin transaction: {}", e))?;

    let insert_sql = format!(
        "INSERT INTO {} VALUES ({})",
        table_name,
        (0..num_cols)
            .map(|_| "?".to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
    let mut stmt = tx
        .prepare(&insert_sql)
        .map_err(|e| anyhow::anyhow!("Failed to prepare statement for {}: {}", table_name, e))?;

    for result in reader.records() {
        let record = result.map_err(|e| {
            anyhow::anyhow!(
                "Failed to read CSV row {} for {}: {}",
                row_count,
                table_name,
                e
            )
        })?;

        stmt.execute(rusqlite::params_from_iter(record.iter()))
            .map_err(|e| {
                anyhow::anyhow!(
                    "Failed to insert row {} into {}: {}",
                    row_count,
                    table_name,
                    e
                )
            })?;
        row_count += 1;
    }

    drop(stmt);
    tx.commit()
        .map_err(|e| anyhow::anyhow!("Failed to commit transaction for {}: {}", table_name, e))?;

    println!("    Imported {} rows into {}", row_count, table_name);
    Ok(())
}

// ─── Questions ────────────────────────────────────────────────────────────────

const QUESTIONS_URL: &str = "https://raw.githubusercontent.com/nlothian/llm-sql-benchmark/main/packages/data-adventureworks/questions.json";

/// Remote format from the nlothian repo — we map it to our SqlQuestion struct.
#[derive(Debug, serde::Deserialize)]
struct RemoteQuestions {
    #[serde(rename = "questions")]
    raw_questions: Vec<RemoteSqlQuestion>,
}

#[derive(Debug, serde::Deserialize)]
struct RemoteSqlQuestion {
    id: u32,
    question: String,
    difficulty: String,
    #[serde(rename = "row_count")]
    row_count: Option<usize>,
    columns: Vec<String>,
    #[serde(rename = "first_row")]
    first_row: Option<serde_json::Value>,
}

/// Download questions.json from the nlothian repo and parse into SqlQuestion list.
fn load_questions() -> Result<Vec<SqlQuestion>> {
    let bytes = download_with_retry_bytes(QUESTIONS_URL, 3, 120, "llm-benchmark-runner")?;
    load_questions_from_bytes(&bytes)
}

/// Parse AdventureWorks questions.json bytes into an SqlQuestion list.
/// Pure (no I/O) — exercised against the vendored fixture in tests.
fn load_questions_from_bytes(bytes: &[u8]) -> Result<Vec<SqlQuestion>> {
    let remote: RemoteQuestions = serde_json::from_slice(bytes)
        .map_err(|e| anyhow::anyhow!("Failed to parse AdventureWorks questions.json: {}", e))?;

    let mut questions = Vec::new();
    for q in remote.raw_questions {
        let difficulty = match q.difficulty.as_str() {
            "trivial" => SqlDifficulty::Trivial,
            "easy" => SqlDifficulty::Easy,
            "medium" => SqlDifficulty::Medium,
            "hard" => SqlDifficulty::Hard,
            other => anyhow::bail!("Unknown difficulty '{}' in question {}", other, q.id),
        };

        // Map first_row from numeric IDs to proper values
        // The remote format uses raw numbers (e.g., MonthKey as 201707) which we keep as-is
        let mapped_first_row = q.first_row.as_ref().map(|val| {
            // Convert any integer values that look like they should be strings to strings
            // so our validate_result() string comparison works for things like "Fiscal Year"
            match val {
                serde_json::Value::Object(obj) => {
                    let mut mapped = serde_json::Map::new();
                    for (k, v) in obj {
                        // Keep numeric columns as numbers for numeric comparison
                        mapped.insert(k.clone(), v.clone());
                    }
                    serde_json::Value::Object(mapped)
                }
                other => other.clone(),
            }
        });

        questions.push(SqlQuestion {
            id: q.id,
            question: q.question,
            difficulty,
            expected_columns: q.columns,
            expected_row_count: q.row_count,
            expected_first_row: mapped_first_row,
        });
    }

    Ok(questions)
}

/// Execute a SQL query using rusqlite and return results as structured data.
#[derive(serde::Serialize)]
struct SqlExecResult {
    columns: Vec<String>,
    rows: Vec<Vec<String>>,
    error: Option<String>,
}

fn execute_sql(db_path: &PathBuf, sql: &str) -> SqlExecResult {
    let conn = match Connection::open(db_path) {
        Ok(c) => c,
        Err(e) => {
            return SqlExecResult {
                columns: Vec::new(),
                rows: Vec::new(),
                error: Some(format!("Failed to open database: {}", e)),
            };
        }
    };

    // Strip trailing semicolon for rusqlite
    let trimmed = sql.trim().trim_end_matches(';');

    let mut stmt = match conn.prepare(trimmed) {
        Ok(s) => s,
        Err(e) => {
            return SqlExecResult {
                columns: Vec::new(),
                rows: Vec::new(),
                error: Some(format!("SQL Error: {}", e)),
            };
        }
    };

    let columns: Vec<String> = stmt
        .column_names()
        .into_iter()
        .map(|s| s.to_string())
        .collect();

    let mut rows = Vec::new();
    let mut row_iter = match stmt.query(params![]) {
        Ok(iter) => iter,
        Err(e) => {
            return SqlExecResult {
                columns,
                rows,
                error: Some(format!("SQL Error: {}", e)),
            };
        }
    };

    while let Some(row) = row_iter.next().ok().flatten() {
        let mut row_values = Vec::new();
        for (i, _col_name) in columns.iter().enumerate() {
            let val = row.get_ref(i).ok();
            match val {
                Some(rusqlite::types::ValueRef::Null) => row_values.push("NULL".to_string()),
                Some(rusqlite::types::ValueRef::Integer(v)) => row_values.push(v.to_string()),
                Some(rusqlite::types::ValueRef::Real(v)) => {
                    let formatted = if v.fract() == 0.0 {
                        format!("{:.1}", v)
                    } else {
                        format!("{}", v)
                    };
                    row_values.push(formatted);
                }
                Some(rusqlite::types::ValueRef::Text(v)) => {
                    row_values.push(String::from_utf8_lossy(v).to_string());
                }
                Some(rusqlite::types::ValueRef::Blob(v)) => {
                    row_values.push(format!("[BLOB {} bytes]", v.len()));
                }
                None => row_values.push("NULL".to_string()),
            }
        }
        rows.push(row_values);
    }

    SqlExecResult {
        columns,
        rows,
        error: None,
    }
}

/// Validate SQL execution results against expected values.
fn validate_result(result: &SqlExecResult, question: &SqlQuestion) -> bool {
    if result.error.is_some() {
        return false;
    }

    let actual_cols: Vec<String> = result.columns.iter().map(|c| c.to_lowercase()).collect();
    let expected_cols: Vec<String> = question
        .expected_columns
        .iter()
        .map(|c| c.to_lowercase())
        .collect();

    if actual_cols != expected_cols {
        return false;
    }

    if let Some(expected_count) = question.expected_row_count
        && result.rows.len() != expected_count
    {
        return false;
    }

    if let Some(ref expected_row) = question.expected_first_row {
        if result.rows.is_empty() {
            return false;
        }

        match expected_row {
            serde_json::Value::Array(expected_vals) => {
                for (i, expected_val) in expected_vals.iter().enumerate() {
                    if i >= result.rows[0].len() {
                        return false;
                    }
                    let expected_str = expected_val.as_str().unwrap_or("");
                    let actual = &result.rows[0][i];
                    if let (Ok(expected_f), Ok(actual_f)) =
                        (expected_str.parse::<f64>(), actual.parse::<f64>())
                    {
                        if (expected_f - actual_f).abs() > 0.01 {
                            return false;
                        }
                    } else if actual.to_lowercase() != expected_str.to_lowercase() {
                        return false;
                    }
                }
            }
            serde_json::Value::Object(expected_obj) => {
                for (col_name, expected_val) in expected_obj {
                    let col_lower = col_name.to_lowercase();
                    let col_idx = actual_cols.iter().position(|c| c == &col_lower);
                    if let Some(idx) = col_idx {
                        if idx >= result.rows[0].len() {
                            return false;
                        }
                        let actual = &result.rows[0][idx];
                        // Try numeric comparison first
                        if let Some(expected_f) = expected_val.as_f64()
                            && let Ok(actual_f) = actual.parse::<f64>()
                        {
                            if (expected_f - actual_f).abs() <= 0.01 {
                                continue;
                            } else {
                                return false;
                            }
                        }
                        // Fall back to string comparison
                        let expected_str = expected_val.as_str().unwrap_or("");
                        if actual.to_lowercase() != expected_str.to_lowercase() {
                            return false;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    true
}

impl Benchmark for SqlBenchmark {
    fn name(&self) -> &str {
        "sql_benchmark"
    }

    fn display_name(&self) -> &'static str {
        "LLM SQL Benchmark (AdventureWorks)"
    }

    fn category(&self) -> BenchmarkCategory {
        BenchmarkCategory::ToolUse
    }

    fn supports_task_resume(&self) -> bool {
        true
    }

    fn load_completed_ids(&self, ids: &std::collections::HashSet<String>) -> usize {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let matched = ids.iter().filter(|id| {
            id.strip_prefix("task-")
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| n < state.questions.len())
        }).count();
        state.completed_ids = ids.clone();
        matched
    }

    fn pre_execute(&self, config: &yaml_serde::Value) -> Result<()> {
        let num_samples: Option<usize> = config
            .get("num_samples")
            .and_then(|v| v.as_f64())
            .map(|v| v as usize);
        let difficulty_filter = config
            .get("difficulty")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string());
        let seed = config
            .get("seed")
            .and_then(|v| v.as_f64())
            .map(|v| v as u64)
            .unwrap_or(42);

        // Create temp database file
        let db_path =
            std::env::temp_dir().join(format!("sql_benchmark_aw_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);

        // Setup database — download CSVs and import them
        let mut conn = Connection::open(&db_path)
            .map_err(|e| anyhow::anyhow!("Failed to create SQLite database: {}", e))?;

        // Download and import all 7 CSV tables
        for (table_name, csv_file) in TABLE_CSV_FILES {
            download_and_import_csv(&mut conn, table_name, csv_file)?;
        }
        drop(conn);

        // Load and filter questions
        let all_questions = load_questions()?;
        let mut questions: Vec<SqlQuestion> = all_questions;

        // Shuffle for reproducibility
        let mut rng = StdRng::seed_from_u64(seed);
        questions.shuffle(&mut rng);

        if let Some(ref diff) = difficulty_filter {
            let lower = diff.to_lowercase();
            questions.retain(|q| q.difficulty.label() == lower);
        }
        if let Some(n) = num_samples
            && n < questions.len()
        {
            questions.truncate(n);
        }

        println!(
            "SQL Benchmark: {} AdventureWorks questions (rusqlite, seed={})",
            questions.len(),
            seed
        );

        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.questions = questions;
        state.current_idx = 0;
        state.completed_ids.clear();
        state.db_path = Some(db_path);
        Ok(())
    }

    fn execute_one(
        &self,
        model: &Model,
        _config: &yaml_serde::Value,
        tracker: &mut TokenTracker,
    ) -> Result<Option<TaskResult>> {
        let (question, idx, db_path) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let path = state.db_path.clone().ok_or_else(|| {
                anyhow::anyhow!("SQL database not initialized, call pre_execute first")
            })?;
            loop {
                if state.current_idx >= state.questions.len() {
                    return Ok(None);
                }
                let idx = state.current_idx;
                if state.completed_ids.contains(&format!("task-{}", idx)) {
                    state.current_idx += 1;
                    continue;
                }
                let q = state.questions[idx].clone();
                state.current_idx += 1;
                break (q, idx, path);
            }
        };

        let difficulty = question.difficulty.label();

        // Clear history from previous SQL question
        tracker.clear_history();

        let tools: Vec<serde_json::Value> = vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "run_sql_query",
                    "description": "Execute a SQL query against the AdventureWorks database and return results.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sql": { "type": "string", "description": "The SQL query to execute. Column names with spaces must be quoted with double quotes." }
                        },
                        "required": ["sql"]
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "results_ok",
                    "description": "Signal that you are satisfied with the current results and want to submit them.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": []
                    }
                }
            }),
        ];

        let system = r#"You are an SQL expert. You have access to an AdventureWorks database with these tables:

**Customer** — Direct sales customers
  Columns: CustomerKey (INTEGER), Customer (TEXT), City (TEXT), State-Province (TEXT), Country-Region (TEXT), Phone (TEXT)

**Date** — Date dimension table
  Columns: DateKey (INTEGER), Date (TEXT), Day (INTEGER), Month (TEXT), MonthKey (INTEGER), Year (INTEGER), MonthNumberOfYear (INTEGER), DayNumberOfWeek (INTEGER), DayNumberOfYear (INTEGER), EnglishDayName (TEXT), FiscalMonth (INTEGER), FiscalQuarter (TEXT), FiscalYear (TEXT), FiscalYearNumber (INTEGER)

**Product** — Product catalog
  Columns: ProductKey (INTEGER), Product (TEXT), Category (TEXT), Subcategory (TEXT), Color (TEXT), ListPrice (REAL), StandardCost (REAL)

**Reseller** — Reseller channel partners
  Columns: ResellerKey (INTEGER), Reseller (TEXT), Business Type (TEXT), City (TEXT), State-Province (TEXT), Country-Region (TEXT), Phone (TEXT)

**Sales** — Fact table of sales transactions
  Columns: SalesOrderLineKey (INTEGER), DateKey (INTEGER), CustomerKey (INTEGER), ProductKey (INTEGER), ResellerKey (INTEGER), SalesTerritoryKey (INTEGER), OrderQuantity (INTEGER), SalesAmount (REAL), TotalProductCost (REAL), UnitPrice (REAL), DiscountPercentage (REAL)

**Sales_Order** — Sales order header info
  Columns: SalesOrderLineKey (INTEGER), SalesOrderNumber (TEXT), Sales Order (TEXT), OrderDateKey (INTEGER), Channel (TEXT)

**Sales_Territory** — Geographic territory information
  Columns: SalesTerritoryKey (INTEGER), Region (TEXT), Country (TEXT), Group (TEXT)

Write SQL queries to answer questions. Use run_sql_query(sql) to execute queries and results_ok() when satisfied.
Note: Column names with spaces (like "Sales Amount", "Business Type", "Fiscal Year") must be quoted with double quotes in SQL.
"#;

        let prompt = format!("Question: {}", question.question);

        let max_turns = 10;
        let mut last_result: Option<SqlExecResult> = None;
        let mut submitted = false;
        let mut success = false;

        for _turn in 0..max_turns {
            let user_msg = match &last_result {
                Some(r) if !submitted => {
                    let mut msg = prompt.clone();
                    msg.push_str("\n\nLast query result:\n");
                    if let Some(ref err) = r.error {
                        msg.push_str(&format!(
                            "ERROR: {}\n\nWrite a corrected SQL query using run_sql_query(sql).",
                            err
                        ));
                    } else {
                        msg.push_str(&format!(
                            "Columns: {:?}\nRows (showing up to 10):\n",
                            r.columns
                        ));
                        for (i, row) in r.rows.iter().enumerate().take(10) {
                            msg.push_str(&format!("  {}: {:?}\n", i + 1, row));
                        }
                        if r.rows.len() > 10 {
                            msg.push_str(&format!("  ... and {} more rows\n", r.rows.len() - 10));
                        }
                        msg.push_str(
                            "\nIf satisfied, call results_ok(). Otherwise, write another query.",
                        );
                    }
                    msg
                }
                _ => prompt.clone(),
            };

            let (_text, tool_calls) = tracker.chat_completion_with_tools(
                &model.model_name,
                system,
                &user_msg,
                tools.clone(),
                None,
                true,
            )?;

            tracker.record_tool_calls(&tool_calls, &tools);

            if tool_calls.is_empty() {
                break;
            }

            for tc in &tool_calls {
                if tc.name == "results_ok" {
                    submitted = true;
                    if let Some(ref r) = last_result {
                        success = validate_result(r, &question);
                    }
                    break;
                } else if tc.name == "run_sql_query"
                    && let Some(sql) = tc.arguments.get("sql").and_then(|v| v.as_str())
                {
                    let result = execute_sql(&db_path, sql);
                    tracker.append_tool_result(
                        &tc.id,
                        &serde_json::to_string(&result).unwrap_or_default(),
                    );
                    last_result = Some(result);
                }
            }

            if submitted {
                break;
            }
        }

        let is_correct = success;

        Ok(Some(
            TaskResult::new(
                format!("task-{}", idx),
                is_correct,
                if is_correct { 1.0 } else { 0.0 },
                vec![difficulty.to_string()],
            )
            .with_metadata(Some(serde_json::json!({
                "question": question.question,
                "difficulty": difficulty,
                "correct": is_correct,
            }))),
        ))
    }

    fn to_report_result(&self, b: &BenchmarkResult) -> Result<BenchmarkResult> {
        crate::shared::build_accuracy_report(
            b,
            "SQL Benchmark",
            "accuracy",
            Some(("By Difficulty", "Accuracy by Difficulty")),
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Vendored fixture provenance: fetched once from QUESTIONS_URL
    // (nlothian/llm-sql-benchmark, data-adventureworks/questions.json) —
    // re-vendor (and update this digest) if the upstream file changes.
    const VENDOR_FIXTURE_SHA256: &str =
        "056cd6aeff5d87997e768ab32e0b13d0702fef4d27baf51824a2d9f155a0dae3";

    fn fixture_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/questions.json")
    }

    #[test]
    fn load_questions_fixture_matches_schema() {
        let bytes = std::fs::read(fixture_path())
            .expect("read vendored tests/fixtures/questions.json");
        let questions = load_questions_from_bytes(&bytes)
            .expect("vendored fixture should parse with the production loader");
        assert!(!questions.is_empty(), "fixture should contain questions");
        for q in &questions {
            assert!(!q.question.is_empty(), "question {} has empty text", q.id);
            assert!(
                !q.expected_columns.is_empty(),
                "question {} has no expected columns",
                q.id
            );
            if let Some(ref row) = q.expected_first_row {
                assert!(
                    row.is_array() || row.is_object(),
                    "question {} first_row must be an array or object",
                    q.id
                );
            }
        }
        let ids: std::collections::HashSet<u32> = questions.iter().map(|q| q.id).collect();
        assert_eq!(ids.len(), questions.len(), "question ids must be unique");
        let has_trivial = questions
            .iter()
            .any(|q| q.difficulty == SqlDifficulty::Trivial);
        let has_easy = questions
            .iter()
            .any(|q| q.difficulty == SqlDifficulty::Easy);
        let has_medium = questions
            .iter()
            .any(|q| q.difficulty == SqlDifficulty::Medium);
        let has_hard = questions
            .iter()
            .any(|q| q.difficulty == SqlDifficulty::Hard);
        assert!(has_trivial, "fixture should have trivial questions");
        assert!(has_easy, "fixture should have easy questions");
        assert!(has_medium, "fixture should have medium questions");
        assert!(has_hard, "fixture should have hard questions");
    }

    #[ignore = "requires network access to raw.githubusercontent.com"]
    #[test]
    fn test_questions_live_download_matches_vendored_fixture() {
        let fixture = std::fs::read(fixture_path())
            .expect("read vendored tests/fixtures/questions.json");
        let bytes = download_with_retry_bytes(
            QUESTIONS_URL,
            2,
            120,
            "llm-benchmark-runner (fixture-regression-test)",
        )
        .expect("live questions.json download should succeed");
        assert_eq!(
            crate::download::sha256_hex(&bytes),
            VENDOR_FIXTURE_SHA256,
            "upstream questions.json changed — re-vendor tests/fixtures/questions.json"
        );
        assert_eq!(
            bytes, fixture,
            "live download must match the vendored fixture byte-for-byte"
        );
    }

    #[test]
    fn validate_result_matches() {
        let question = SqlQuestion {
            id: 1,
            question: "test".to_string(),
            difficulty: SqlDifficulty::Trivial,
            expected_columns: vec!["count".to_string()],
            expected_row_count: Some(1),
            expected_first_row: None,
        };
        let result = SqlExecResult {
            columns: vec!["count".to_string()],
            rows: vec![vec!["25".to_string()]],
            error: None,
        };
        assert!(validate_result(&result, &question));
    }

    #[test]
    fn validate_result_wrong_columns() {
        let question = SqlQuestion {
            id: 1,
            question: "test".to_string(),
            difficulty: SqlDifficulty::Trivial,
            expected_columns: vec!["count".to_string()],
            expected_row_count: Some(1),
            expected_first_row: None,
        };
        let result = SqlExecResult {
            columns: vec!["wrong_col".to_string()],
            rows: vec![vec!["25".to_string()]],
            error: None,
        };
        assert!(!validate_result(&result, &question));
    }

    #[test]
    fn validate_result_wrong_row_count() {
        let question = SqlQuestion {
            id: 1,
            question: "test".to_string(),
            difficulty: SqlDifficulty::Trivial,
            expected_columns: vec!["count".to_string()],
            expected_row_count: Some(1),
            expected_first_row: None,
        };
        let result = SqlExecResult {
            columns: vec!["count".to_string()],
            rows: vec![vec!["1".to_string()], vec!["2".to_string()]],
            error: None,
        };
        assert!(!validate_result(&result, &question));
    }

    #[test]
    fn validate_result_with_first_row_string_array() {
        let question = SqlQuestion {
            id: 1,
            question: "test".to_string(),
            difficulty: SqlDifficulty::Trivial,
            expected_columns: vec!["customer_name".to_string()],
            expected_row_count: None,
            expected_first_row: Some(serde_json::json!(["Alice Johnson"])),
        };
        let result = SqlExecResult {
            columns: vec!["customer_name".to_string()],
            rows: vec![vec!["Alice Johnson".to_string()]],
            error: None,
        };
        assert!(validate_result(&result, &question));
    }

    #[test]
    fn validate_result_with_first_row_object() {
        let question = SqlQuestion {
            id: 1,
            question: "test".to_string(),
            difficulty: SqlDifficulty::Easy,
            expected_columns: vec!["category".to_string(), "count".to_string()],
            expected_row_count: None,
            expected_first_row: Some(serde_json::json!({"Category": "Accessories", "count": 3})),
        };
        let result = SqlExecResult {
            columns: vec!["Category".to_string(), "count".to_string()],
            rows: vec![vec!["Accessories".to_string(), "3".to_string()]],
            error: None,
        };
        assert!(validate_result(&result, &question));
    }

    #[test]
    fn validate_result_with_numeric_tolerance() {
        let question = SqlQuestion {
            id: 1,
            question: "test".to_string(),
            difficulty: SqlDifficulty::Easy,
            expected_columns: vec!["avg_sale".to_string()],
            expected_row_count: None,
            expected_first_row: Some(serde_json::json!({"avg_sale": 123.45})),
        };
        // 123.456 is within ±0.01 of 123.45
        let result = SqlExecResult {
            columns: vec!["avg_sale".to_string()],
            rows: vec![vec!["123.456".to_string()]],
            error: None,
        };
        assert!(validate_result(&result, &question));
    }

    #[test]
    fn validate_result_error_returns_false() {
        let question = SqlQuestion {
            id: 1,
            question: "test".to_string(),
            difficulty: SqlDifficulty::Trivial,
            expected_columns: vec!["count".to_string()],
            expected_row_count: Some(1),
            expected_first_row: None,
        };
        let result = SqlExecResult {
            columns: vec!["count".to_string()],
            rows: vec![],
            error: Some("table not found".to_string()),
        };
        assert!(!validate_result(&result, &question));
    }

    #[test]
    fn difficulty_label() {
        assert_eq!(SqlDifficulty::Trivial.label(), "trivial");
        assert_eq!(SqlDifficulty::Easy.label(), "easy");
        assert_eq!(SqlDifficulty::Medium.label(), "medium");
        assert_eq!(SqlDifficulty::Hard.label(), "hard");
    }

    #[test]
    fn execute_sql_basic_query() {
        let db_path =
            std::env::temp_dir().join(format!("test_sql_execute_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE test (id INTEGER, name TEXT, val REAL);
             INSERT INTO test VALUES (1, 'Alice', 10.5);
             INSERT INTO test VALUES (2, 'Bob', 20.25);",
        )
        .unwrap();
        drop(conn);

        let result = execute_sql(&db_path, "SELECT id, name, val FROM test ORDER BY id");
        let _ = std::fs::remove_file(&db_path);

        assert!(result.error.is_none());
        assert_eq!(result.columns, vec!["id", "name", "val"]);
        assert_eq!(result.rows.len(), 2);
        assert_eq!(result.rows[0], vec!["1", "Alice", "10.5"]);
        assert_eq!(result.rows[1], vec!["2", "Bob", "20.25"]);
    }

    #[test]
    fn execute_sql_aggregation() {
        let db_path = std::env::temp_dir().join(format!("test_sql_agg_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE test (id INTEGER, val REAL);
             INSERT INTO test VALUES (1, 10.0);
             INSERT INTO test VALUES (2, 20.0);
             INSERT INTO test VALUES (3, 30.0);",
        )
        .unwrap();
        drop(conn);

        let result = execute_sql(
            &db_path,
            "SELECT COUNT(*) as cnt, AVG(val) as avg_val FROM test",
        );
        let _ = std::fs::remove_file(&db_path);

        assert!(result.error.is_none());
        assert_eq!(result.columns, vec!["cnt", "avg_val"]);
        assert_eq!(result.rows.len(), 1);
        assert_eq!(result.rows[0][0], "3");
    }

    #[test]
    fn execute_sql_null_handling() {
        let db_path = std::env::temp_dir().join(format!("test_sql_null_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE test (id INTEGER, name TEXT);
             INSERT INTO test VALUES (1, 'Alice');
             INSERT INTO test VALUES (2, NULL);",
        )
        .unwrap();
        drop(conn);

        let result = execute_sql(&db_path, "SELECT id, name FROM test ORDER BY id");
        let _ = std::fs::remove_file(&db_path);

        assert!(result.error.is_none());
        assert_eq!(result.rows[0], vec!["1", "Alice"]);
        assert_eq!(result.rows[1], vec!["2", "NULL"]);
    }

    #[test]
    fn execute_sql_error_handling() {
        let db_path = std::env::temp_dir().join(format!("test_sql_err_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch("CREATE TABLE test (id INTEGER);")
            .unwrap();
        drop(conn);

        let result = execute_sql(&db_path, "SELECT nonexistent FROM test");
        let _ = std::fs::remove_file(&db_path);

        assert!(result.error.is_some());
    }

    #[test]
    fn import_csv_creates_table_and_rows() {
        let db_path =
            std::env::temp_dir().join(format!("test_csv_import_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);
        let mut conn = Connection::open(&db_path).unwrap();

        let csv_data = br#"Name,Age,City
Alice,30,NYC
Bob,25,LA
Charlie,35,Chicago
"#;

        import_csv(&mut conn, "people", csv_data).unwrap();

        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM people", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 3);

        let name: String = conn
            .query_row("SELECT Name FROM people WHERE Age = '25'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(name, "Bob");

        drop(conn);
        let _ = std::fs::remove_file(&db_path);
    }

    #[test]
    fn import_csv_handles_quoted_columns() {
        let db_path =
            std::env::temp_dir().join(format!("test_csv_quote_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);
        let mut conn = Connection::open(&db_path).unwrap();

        let csv_data = br#""Fiscal Year","Sales Amount",Category
FY2018,1000.50,Bikes
FY2019,2000.75,Accessories
"#;

        import_csv(&mut conn, "sales_data", csv_data).unwrap();

        let fy: String = conn
            .query_row(
                "SELECT \"Fiscal Year\" FROM \"sales_data\" WHERE \"Sales Amount\" = '2000.75'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(fy, "FY2019");

        drop(conn);
        let _ = std::fs::remove_file(&db_path);
    }

    #[test]
    fn import_csv_handles_commas_in_fields() {
        let db_path =
            std::env::temp_dir().join(format!("test_csv_commas_{}.db", std::process::id()));
        let _ = std::fs::remove_file(&db_path);
        let mut conn = Connection::open(&db_path).unwrap();

        let csv_data = br#"Product,Category,Details
"Mountain-200 Black, 38",Bikes,"Frame, Wheels, Handlebars"
Mouse,Electronics,"USB, Wireless"
"#;

        import_csv(&mut conn, "products", csv_data).unwrap();

        let product: String = conn
            .query_row(
                "SELECT Product FROM products WHERE Category = 'Bikes'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(product, "Mountain-200 Black, 38");

        drop(conn);
        let _ = std::fs::remove_file(&db_path);
    }
}
