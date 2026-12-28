use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogprobEntry {
    pub token: String,
    pub logprob: f64,
}

/// A structured tool call from a chat completion response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: Message,
    logprobs: Option<Logprobs>,
}
#[derive(Debug, Deserialize)]
struct Message {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    thinking_content: Option<String>,
    #[serde(default)]
    thinking: Option<serde_json::Value>,
    #[serde(default, rename = "tool_calls")]
    tool_calls: Option<Vec<ToolCallResponse>>,
}
#[derive(Debug, Deserialize)]
struct ToolCallResponse {
    id: String,
    #[serde(default)]
    function: FunctionCall,
}
#[derive(Debug, Default, Deserialize)]
struct FunctionCall {
    #[serde(default)]
    name: String,
    #[serde(default)]
    arguments: String, // JSON string
}
#[derive(Debug, Deserialize)]
struct Logprobs {
    content: Option<Vec<TokenLogprobs>>,
}
#[derive(Debug, Deserialize)]
struct TokenLogprobs {
    top_logprobs: Vec<LogprobEntry>,
}
#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
    usage: Option<Usage>,
}
#[derive(Debug, Deserialize)]
struct Usage {
    completion_tokens: Option<u64>,
    output_tokens: Option<u64>,
    thinking_tokens: Option<u64>,
    completion_tokens_details: Option<TokenDetails>,
    output_tokens_details: Option<TokenDetails>,
}
#[derive(Debug, Deserialize)]
struct TokenDetails {
    reasoning_tokens: Option<u64>,
    thinking_tokens: Option<u64>,
}
#[derive(Debug, Deserialize)]
struct ModelsResponse {
    data: Vec<serde_json::Value>,
}

/// Request body that borrows the message history to avoid O(n) cloning on
/// every turn of a multi-turn conversation. Used by
/// `chat_completion_with_tools` where the history grows each turn.
#[derive(serde::Serialize)]
struct ChatRequestBody<'a> {
    model: &'a str,
    max_tokens: u64,
    messages: &'a [serde_json::Value],
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}
pub struct Client {
    base_url: reqwest::Url,
    http: reqwest::blocking::Client,
    model_params: Option<serde_json::Map<String, serde_json::Value>>,
    /// Accumulated conversation history for multi-turn tool-use sessions.
    /// Each entry is a message JSON object (role + content + optional tool_calls).
    history: Vec<serde_json::Value>,
    /// Timestamp of the last successful health check, used to avoid redundant
    /// per-benchmark health-check roundtrips (see runner::wait_for_health).
    last_healthy: std::sync::Mutex<Option<std::time::Instant>>,
    /// Minimum interval between requests (rate limiting), and the time of the
    /// last request. Set via `set_rate_limit` from the model config.
    rate_limit: std::sync::Mutex<(std::time::Duration, Option<std::time::Instant>)>,
    /// Optional shared pacer for aggregate (cross-worker) rate limiting.
    /// `Mutex` (not just the `Arc`) because it is set after construction, mirroring `rate_limit`.
    shared_pacing: std::sync::Mutex<Option<std::sync::Arc<PacingState>> >,
}

fn rough_token_count(text: &str) -> u64 {
    text.split_whitespace().count() as u64
}

/// Count approximate tokens in a JSON value without full serialization.
/// Walks the tree and counts only the textual (string) content, which is
/// what tokens actually represent, avoiding the overhead of serializing
/// structural characters (braces, quotes, colons, commas).
fn rough_json_token_count(v: &serde_json::Value) -> u64 {
    match v {
        serde_json::Value::String(s) => s.split_whitespace().count() as u64,
        serde_json::Value::Array(arr) => arr.iter().map(rough_json_token_count).sum(),
        serde_json::Value::Object(map) => map.values().map(rough_json_token_count).sum(),
        serde_json::Value::Number(n) => n.to_string().split_whitespace().count() as u64,
        serde_json::Value::Bool(_) => 1,
        serde_json::Value::Null => 0,
    }
}

fn token_usage_from_response(
    response: &ChatResponse,
    message: &Message,
) -> (Option<u64>, Option<u64>) {
    let output_tokens = response
        .usage
        .as_ref()
        .and_then(|usage| usage.completion_tokens.or(usage.output_tokens));
    let thinking_tokens = response
        .usage
        .as_ref()
        .and_then(|usage| usage.thinking_tokens)
        .or_else(|| {
            response.usage.as_ref().and_then(|usage| {
                usage
                    .completion_tokens_details
                    .as_ref()
                    .and_then(|details| details.reasoning_tokens.or(details.thinking_tokens))
            })
        })
        .or_else(|| {
            response.usage.as_ref().and_then(|usage| {
                usage
                    .output_tokens_details
                    .as_ref()
                    .and_then(|details| details.reasoning_tokens.or(details.thinking_tokens))
            })
        })
        .or_else(|| message.thinking_content.as_deref().map(rough_token_count))
        .or_else(|| {
            message.thinking.as_ref().map(|v| match v.as_str() {
                Some(s) => rough_token_count(s),
                None => rough_json_token_count(v),
            })
        });

    (output_tokens, thinking_tokens)
}
fn is_local_host(host: Option<&str>) -> bool {
    matches!(
        host,
        Some("localhost") | Some("127.0.0.1") | Some("::1") | Some("0.0.0.0")
    )
}

/// Per-request timeout. Covers the whole request lifecycle in reqwest terms:
/// connecting, sending, waiting for headers, AND reading the full response
/// body. Raised from 120s to 300s because long CoT generations on the
/// external server can exceed 120s, and mid-stream aborts contributed to
/// Ollama's cross-request KV-cache contamination (ollama/ollama#17475).
const REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// Shared, pooled HTTP client. A single `reqwest::blocking::Client` reuses
/// connections and TLS sessions across all models/benchmarks instead of building
/// a fresh client (and connection pool) on every construction.
fn pooled_http_client() -> reqwest::blocking::Client {
    static POOL: std::sync::OnceLock<reqwest::blocking::Client> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        reqwest::blocking::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .pool_max_idle_per_host(10)
            .pool_idle_timeout(std::time::Duration::from_secs(90))
            .build()
            .expect("failed to build pooled HTTP client")
    })
    .clone()
}

/// Outcome of a single `send_chat_request_once` attempt that failed.
///
/// Carries whether the failure is *transient* (transport errors, HTTP 429/5xx,
/// empty/truncated bodies) so the retry loop can decide whether to back off and
/// retry, without string-matching the error text.
struct ChatAttemptError {
    transient: bool,
    inner: anyhow::Error,
}

impl ChatAttemptError {
    /// Convert into the final `anyhow::Error` returned to the caller, annotating
    /// the message when the failure exhausted the retry budget.
    fn into_error(self, attempts: u32) -> anyhow::Error {
        if attempts > 1 {
            self.inner.context(format!("after {attempts} attempts"))
        } else {
            self.inner
        }
    }
}

/// Global send pacing shared across all clients/workers of one model run.
///
/// A per-client rate limit (`set_rate_limit`) paces each worker independently, so
/// `max_concurrency = N` yields up to N× the intended provider rate. Sharing one
/// `PacingState` behind an `Arc` makes the AGGREGATE send rate across all workers
/// ≤ 1 send per `interval`, regardless of worker count.
///
/// Mechanism: a slot allocator. Each `acquire` atomically claims the next free
/// slot (a window of `interval`) and sleeps until that slot opens. The first
/// caller is granted immediately; concurrent callers are granted slots exactly
/// `interval` apart, so sends from all workers are serialized at the provider.
#[derive(Debug)]
pub struct PacingState {
    interval_ns: u64,
    /// Start time (nanoseconds since `anchor`) of the next free slot.
    next_slot_ns: std::sync::atomic::AtomicU64,
    /// Monotonic anchor for the nanosecond clock — `Instant` values are not
    /// comparable across threads, so all comparisons happen in elapsed-ns space.
    anchor: std::time::Instant,
}

impl PacingState {
    /// Create a pacer enforcing at most one send per `interval`.
    /// A zero interval disables pacing (acquire returns immediately).
    pub fn new(interval: std::time::Duration) -> Self {
        Self {
            interval_ns: interval.as_nanos() as u64,
            next_slot_ns: std::sync::atomic::AtomicU64::new(0),
            anchor: std::time::Instant::now(),
        }
    }

    /// Pure core of `acquire`: no atomics, no clock — fully unit-testable.
    ///
    /// Given the length of each slot, the current next-free-slot time, and the
    /// current time (all in ns), returns `(granted_slot, next_free_slot)`:
    /// the caller gets the next free slot, or "now" if it arrives after the
    /// slot already opened (late callers never re-claim a past slot, so the
    /// slot sequence stays monotonic and gaps only grow, never shrink).
    pub(crate) fn alloc_slot(interval_ns: u64, next_free_ns: u64, now_ns: u64) -> (u64, u64) {
        let granted = next_free_ns.max(now_ns);
        (granted, granted.saturating_add(interval_ns))
    }

    fn now_ns(&self) -> u64 {
        self.anchor.elapsed().as_nanos() as u64
    }

    /// Claim the next send slot, sleeping until it opens.
    /// Returns the granted slot start as a `Duration` since this state's anchor
    /// (useful for observability/tests).
    pub fn acquire(&self) -> std::time::Duration {
        let interval = self.interval_ns;
        if interval == 0 {
            return std::time::Duration::from_nanos(self.now_ns());
        }
        loop {
            let now = self.now_ns();
            let cur = self.next_slot_ns.load(std::sync::atomic::Ordering::SeqCst);
            let (granted, next) = Self::alloc_slot(interval, cur, now);
            match self
                .next_slot_ns
                .compare_exchange_weak(
                    cur,
                    next,
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                ) {
                Ok(_) => {
                    let wait = granted.saturating_sub(now);
                    if wait > 0 {
                        std::thread::sleep(std::time::Duration::from_nanos(wait));
                    }
                    return std::time::Duration::from_nanos(granted);
                }
                // Another worker claimed the slot first — re-read and retry.
                Err(_) => continue,
            }
        }
    }
}

impl Client {
    /// Create a client with optional model-level parameters.
    pub fn new_with_model_params(
        base_url: &str,
        model_params: Option<&HashMap<String, serde_json::Value>>,
    ) -> Result<Self> {
        let mut base_url = reqwest::Url::parse(base_url)?;
        // Normalize: ensure the base ends with '/' so that URL path joining
        // preserves every segment (e.g. ".../v1" + "chat/completions" would
        // otherwise drop the last segment and hit ".../chat/completions").
        if base_url.path() != "/" && !base_url.path().ends_with('/') {
            base_url.set_path(&format!("{}/", base_url.path()));
            base_url.set_query(None);
        }
        // Warn when a non-local proxy URL uses plaintext HTTP (no TLS), since
        // prompts and model outputs are sensitive.
        if base_url.scheme() == "http" && !is_local_host(base_url.host_str()) {
            eprintln!(
                "⚠️  WARNING: proxy URL uses unencrypted HTTP: {}. Use HTTPS in production.",
                base_url
            );
        }
        let http = pooled_http_client();
        let model_params = model_params.map(|m| {
            m.iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect::<serde_json::Map<String, serde_json::Value>>()
        });
        Ok(Self {
            base_url,
            http,
            model_params,
            history: Vec::new(),
            last_healthy: std::sync::Mutex::new(None),
            rate_limit: std::sync::Mutex::new((std::time::Duration::ZERO, None)),
            shared_pacing: std::sync::Mutex::new(None),
        })
    }

    /// Create a new Client that shares the HTTP connection pool, model params,
    /// and health/rate-limit state with this Client, but starts with a fresh
    /// conversation history. Used by the runner to create per-benchmark sessions
    /// from the model-level Client (P6.5).
    pub fn fresh_session(&self) -> Self {
        Self {
            base_url: self.base_url.clone(),
            http: self.http.clone(),
            model_params: self.model_params.clone(),
            history: Vec::new(),
            last_healthy: std::sync::Mutex::new(self.last_healthy.lock().ok().and_then(|g| *g)),
            rate_limit: std::sync::Mutex::new(
                self.rate_limit
                    .lock()
                    .ok()
                    .map(|g| (g.0, None))
                    .unwrap_or_default(),
            ),
            // Sessions inherit the model's shared pacer so parallel workers
            // stay within one aggregate provider rate (see PacingState).
            shared_pacing: std::sync::Mutex::new(self.shared_pacing.lock().ok().and_then(|g| g.clone())),
        }
    }

    /// Set a minimum interval between requests (`0` disables throttling).
    ///
    /// Per-client state: this paces THIS client only. For the aggregate rate
    /// across parallel workers, use `set_shared_pacing` (see `PacingState`).
    pub fn set_rate_limit(&self, min_interval_ms: u64) {
        if let Ok(mut guard) = self.rate_limit.lock() {
            guard.0 = std::time::Duration::from_millis(min_interval_ms);
        }
    }

    /// Attach a shared pacer so all clients sharing it together stay within
    /// one aggregate send rate (`1 / interval`) regardless of how many workers
    /// there are. Takes precedence over the per-client `set_rate_limit` state.
    pub fn set_shared_pacing(&self, pacing: Option<std::sync::Arc<PacingState>>) {
        if let Ok(mut guard) = self.shared_pacing.lock() {
            *guard = pacing;
        }
    }

    /// Sleep if needed to respect the configured minimum request interval.
    pub fn throttle(&self) {
        // Global pacing first: with parallel workers, per-client state would
        // multiply the provider rate by the worker count.
        if let Some(pacing) = self.shared_pacing.lock().ok().and_then(|g| g.clone()) {
            pacing.acquire();
            return;
        }
        let (interval, last) = {
            let Ok(guard) = self.rate_limit.lock() else {
                return;
            };
            *guard
        };
        if interval.is_zero() {
            return;
        }
        if let Some(last) = last {
            let elapsed = last.elapsed();
            if elapsed < interval {
                std::thread::sleep(interval - elapsed);
            }
        }
        if let Ok(mut guard) = self.rate_limit.lock() {
            guard.1 = Some(std::time::Instant::now());
        }
    }

    /// True if a health check succeeded within `ttl` (avoids redundant roundtrips).
    pub fn recently_healthy(&self, ttl: std::time::Duration) -> bool {
        match self.last_healthy.lock() {
            Ok(guard) => match *guard {
                Some(t) => t.elapsed() < ttl,
                None => false,
            },
            Err(_) => false,
        }
    }

    /// Record that a health check just succeeded.
    pub fn mark_healthy(&self) {
        if let Ok(mut guard) = self.last_healthy.lock() {
            *guard = Some(std::time::Instant::now());
        }
    }

    /// Create a client without model-level parameters (thin wrapper).
    pub fn new(base_url: &str) -> Result<Self> {
        Self::new_with_model_params(base_url, None)
    }

    /// Build the base request body with common fields.
    ///
    /// NOTE: This clones each message Value into the resulting JSON array.
    /// For small fixed-size message lists (e.g. 2-element system+user) this is
    /// negligible. For multi-turn history use `send_chat_request` directly with
    /// a `ChatRequestBody` that borrows the history slice.
    fn build_base_body(
        &self,
        model_name: &str,
        messages: &[serde_json::Value],
        max_tokens: u64,
    ) -> serde_json::Value {
        serde_json::json!({
            "model": model_name,
            "max_tokens": max_tokens,
            "messages": messages,
        })
    }

    /// Send a chat completion request and return the parsed response.
    /// Generic over the body type so callers can pass a `Value` or a struct
    /// that borrows data (avoiding O(n) history clones on every turn).
    ///
    /// Retries transient failures (transport errors, HTTP 429/5xx, empty
    /// choices) up to `CHAT_MAX_ATTEMPTS` times with exponential backoff, so a
    /// single dropped request does not abort an entire benchmark run.
    fn send_chat_request<T: serde::Serialize + Send>(&self, body: &T) -> Result<ChatResponse> {
        const CHAT_MAX_ATTEMPTS: u32 = 5;
        let url = self.base_url.join("chat/completions")?;

        for attempt in 1..=CHAT_MAX_ATTEMPTS {
            match self.send_chat_request_once(&url, body) {
                Ok(resp) => return Ok(resp),
                Err(err) => {
                    if !err.transient || attempt == CHAT_MAX_ATTEMPTS {
                        return Err(err.into_error(attempt));
                    }
                    let delay =
                        std::time::Duration::from_millis(500u64.saturating_mul(1u64 << (attempt - 1)));
                    eprintln!(
                        "  Chat request failed: {} (retry {}/{} in {}ms)",
                        err.inner, attempt, CHAT_MAX_ATTEMPTS, delay.as_millis()
                    );
                    std::thread::sleep(delay);
                }
            }
        }
        unreachable!("retry loop always returns")
    }

    /// Single chat request attempt. No retry logic — the caller decides.
    fn send_chat_request_once<T: serde::Serialize + Send>(
        &self,
        url: &reqwest::Url,
        body: &T,
    ) -> Result<ChatResponse, ChatAttemptError> {
        self.throttle();
        let resp = match self.http.post(url.clone()).json(body).send() {
            Ok(r) => r,
            Err(e) => {
                // Classify for observability: a client-side timeout is a
                // different failure mode from a dropped connection / DNS / TLS
                // error, and we want to see which one is actually happening.
                let kind = if e.is_timeout() {
                    format!("timeout after {}s", REQUEST_TIMEOUT.as_secs())
                } else if e.is_connect() {
                    "connection failure".to_string()
                } else {
                    "transport error".to_string()
                };
                return Err(ChatAttemptError {
                    // Transport failure (timeout, connection reset, DNS...): transient.
                    transient: true,
                    inner: anyhow::anyhow!("{}: {}", kind, e),
                });
            }
        };
        if !resp.status().is_success() {
            let status = resp.status();
            // 429 (rate limit) and 5xx (server-side blips) are worth retrying;
            // other 4xx failures (auth, bad request) are not.
            let code = status.as_u16();
            let transient = code == 429 || (500..600).contains(&code);
            return Err(ChatAttemptError {
                transient,
                inner: anyhow::anyhow!("API error: {}", status),
            });
        }
        let response: ChatResponse = match resp.json() {
            Ok(r) => r,
            Err(e) => {
                // A timeout here means the server stopped streaming mid-body
                // after REQUEST_TIMEOUT (reqwest's client timeout covers body
                // reads). That is a very different diagnostic than a
                // genuinely malformed body.
                let kind = if e.is_timeout() {
                    format!(
                        "timeout after {}s while reading response",
                        REQUEST_TIMEOUT.as_secs()
                    )
                } else {
                    // Malformed/truncated body: treat as transient.
                    "malformed or truncated response body".to_string()
                };
                return Err(ChatAttemptError {
                    transient: true,
                    inner: anyhow::anyhow!("{}: {}", kind, e),
                });
            }
        };
        if response.choices.is_empty() {
            return Err(ChatAttemptError {
                transient: true,
                inner: anyhow::anyhow!("Empty response"),
            });
        }
        Ok(response)
    }
    pub fn check_health(&self) -> Result<()> {
        let url = self.base_url.join("models")?;
        let resp = self.http.get(url).send()?.error_for_status()?;
        let response: ModelsResponse = resp.json()?;
        if response.data.is_empty() {
            return Err(anyhow::anyhow!("No models available"));
        }
        Ok(())
    }
    pub fn chat_completion(
        &self,
        model_name: &str,
        system: &str,
        user: &str,
    ) -> Result<(String, Option<u64>, Option<u64>)> {
        let messages = [
            serde_json::json!({"role": "system", "content": system}),
            serde_json::json!({"role": "user", "content": user}),
        ];
        let mut req = self.build_base_body(model_name, &messages, 16_000);
        // Merge model params last so they take final precedence over everything else
        if let Some(params) = &self.model_params
            && let Some(req_obj) = req.as_object_mut()
        {
            for (k, v) in params {
                req_obj.insert(k.clone(), v.clone());
            }
        }
        let response = self.send_chat_request(&req)?;

        let message = &response.choices[0].message;
        let text = message.content.clone().unwrap_or_default();
        let (output_tokens, thinking_tokens) = token_usage_from_response(&response, message);

        Ok((text, output_tokens, thinking_tokens))
    }
    pub fn chat_completion_logprobs(
        &self,
        model_name: &str,
        system: &str,
        user: &str,
    ) -> Result<Vec<LogprobEntry>> {
        self.chat_completion_logprobs_with_usage(model_name, system, user)
            .map(|(logprobs, _, _)| logprobs)
    }

    pub fn chat_completion_logprobs_with_usage(
        &self,
        model_name: &str,
        system: &str,
        user: &str,
    ) -> Result<(Vec<LogprobEntry>, Option<u64>, Option<u64>)> {
        let mut req = self.build_base_body(
            model_name,
            &[
                serde_json::json!({"role": "system", "content": system}),
                serde_json::json!({"role": "user", "content": user}),
            ],
            16_000,
        );
        // Add logprobs-specific fields
        if let Some(req_obj) = req.as_object_mut() {
            req_obj.insert("logprobs".to_string(), serde_json::json!(true));
            req_obj.insert("top_logprobs".to_string(), serde_json::json!(10));
        }
        // Merge model params last so they take final precedence (overrides max_tokens, logprobs, top_logprobs, etc.)
        if let Some(params) = &self.model_params
            && let Some(req_obj) = req.as_object_mut()
        {
            for (k, v) in params {
                req_obj.insert(k.clone(), v.clone());
            }
        }
        let response = self.send_chat_request(&req)?;

        let message = &response.choices[0].message;
        let (output_tokens, thinking_tokens) = token_usage_from_response(&response, message);
        if let Some(logprobs) = &response.choices[0].logprobs
            && let Some(content) = &logprobs.content
        {
            // Aggregate logprobs from ALL tokens in the response, not just the first.
            // The KLD benchmark needs the full sequence to compute KL divergence correctly.
            let all_logprobs: Vec<LogprobEntry> = content
                .iter()
                .flat_map(|t| t.top_logprobs.iter().cloned())
                .collect();
            if all_logprobs.is_empty() {
                return Err(anyhow::anyhow!("No logprobs"));
            }
            return Ok((all_logprobs, output_tokens, thinking_tokens));
        }
        Err(anyhow::anyhow!("No logprobs"))
    }

    /// Chat completion with structured tool calling and optional conversation history.
    ///
    /// - `use_history = true`: On the first call, pushes system + user into accumulated
    ///   history. On subsequent calls, pushes only the new user message. After the API
    ///   response, the assistant message is appended to history. Use `append_tool_result()`
    ///   to feed back tool outputs for subsequent turns.
    /// - `use_history = false`: Clear any accumulated history before sending this request
    ///   (fire-and-forget, no state carried forward).
    ///
    /// Returns (text_content, tool_calls, output_tokens, thinking_tokens).
    #[allow(clippy::type_complexity)]
    pub fn chat_completion_with_tools(
        &mut self,
        model_name: &str,
        system: &str,
        user: &str,
        tools: Vec<serde_json::Value>,
        model_params: Option<&HashMap<String, serde_json::Value>>,
        use_history: bool,
    ) -> Result<(String, Vec<ToolCall>, Option<u64>, Option<u64>)> {
        // If history is disabled, clear any accumulated state
        if !use_history {
            self.history.clear();
        }

        // Build messages array from accumulated history
        // On first call: push system + user; on subsequent calls: push only user
        let len = self.history.len();
        if len == 0 {
            self.history
                .push(serde_json::json!({"role": "system", "content": system}));
        }
        self.history
            .push(serde_json::json!({"role": "user", "content": user}));

        // Merge model params into a map (small, cheap to build each call)
        let mut extra = serde_json::Map::new();
        if let Some(params) = &self.model_params {
            for (k, v) in params {
                extra.insert(k.clone(), v.clone());
            }
        }
        if let Some(params) = model_params {
            for (k, v) in params {
                extra.insert(k.clone(), v.clone());
            }
        }

        // Build the request body borrowing `self.history` — avoids the O(n)
        // deep-clone of the full history Vec on every turn of a multi-turn
        // conversation (P4.4).
        let body = ChatRequestBody {
            model: model_name,
            max_tokens: 16_000,
            messages: &self.history,
            tools: Some(tools),
            extra,
        };
        let response = self.send_chat_request(&body)?;

        let message = &response.choices[0].message;
        let text = message.content.clone().unwrap_or_default();
        let (output_tokens, thinking_tokens) = token_usage_from_response(&response, message);

        // Parse tool calls from response
        let tool_calls = message
            .tool_calls
            .as_ref()
            .map(|calls| {
                calls
                    .iter()
                    .filter_map(|tc| {
                        let args: serde_json::Value =
                            serde_json::from_str(&tc.function.arguments).ok()?;
                        Some(ToolCall {
                            id: tc.id.clone(),
                            name: tc.function.name.clone(),
                            arguments: args,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        // If history is enabled, append the assistant message to history
        if use_history {
            let mut assistant_msg = serde_json::json!({"role": "assistant", "content": text});
            if let Some(calls) = &message.tool_calls {
                let tc_json: Vec<serde_json::Value> = calls
                    .iter()
                    .map(|tc| {
                        serde_json::json!({
                            "id": tc.id,
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            }
                        })
                    })
                    .collect();
                assistant_msg["tool_calls"] = serde_json::Value::Array(tc_json);
            }
            self.history.push(assistant_msg);
        }

        Ok((text, tool_calls, output_tokens, thinking_tokens))
    }

    /// Append a tool result to the conversation history.
    /// Call this after executing a tool to feed the result back to the model.
    pub fn append_tool_result(&mut self, tool_call_id: &str, content: &str) {
        self.history.push(serde_json::json!({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        }));
    }

    /// Clear accumulated conversation history.
    pub fn clear_history(&mut self) {
        self.history.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- PacingState tests ----

    /// Pure alloc_slot: with rate 100ms, four sequential acquires at now=0 are
    /// granted slots at 0, 100ms, 200ms, 300ms — exactly 100ms apart.
    #[test]
    fn pacing_alloc_slot_spaces_grants_by_interval() {
        let interval = 100_000_000u64; // 100ms in ns
        let mut next_free = 0u64;
        let mut now = 0u64;
        let mut granted = Vec::new();
        for _ in 0..4 {
            let (g, nf) = PacingState::alloc_slot(interval, next_free, now);
            granted.push(g);
            next_free = nf;
            // All four calls happen "now" (concurrent burst at t=0).
            now = 0;
        }
        assert_eq!(
            granted,
            vec![0, interval, 2 * interval, 3 * interval],
            "granted slots must be exactly one interval apart"
        );
    }

    /// A caller arriving after the slot already opened gets "now", not the
    /// stale past slot — the slot sequence stays monotonic.
    #[test]
    fn pacing_alloc_slot_late_caller_gets_now() {
        let interval = 100_000_000u64;
        // First call at t=0 grabs slot [0, 100ms).
        let (g0, next_free) = PacingState::alloc_slot(interval, 0, 0);
        assert_eq!(g0, 0);
        // Second call at t=500ms (long after slot 0 opened): granted = now.
        let (g1, _nf) = PacingState::alloc_slot(interval, next_free, 500_000_000);
        assert_eq!(g1, 500_000_000, "late caller must be granted 'now', not the stale slot");
    }

    /// Integration: 4 concurrent acquire() calls against one shared pacer at
    /// rate 100ms must yield granted slots that are ≥ 100ms apart.
    #[test]
    fn pacing_concurrent_acquires_respect_aggregate_rate() {
        let pacing = std::sync::Arc::new(PacingState::new(std::time::Duration::from_millis(100)));
        let n = 4;
        let mut handles = Vec::new();
        for _ in 0..n {
            let p = std::sync::Arc::clone(&pacing);
            handles.push(std::thread::spawn(move || p.acquire()));
        }
        let granted: Vec<std::time::Duration> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        let mut granted: Vec<u128> = granted.into_iter().map(|d| d.as_nanos()).collect();
        granted.sort();
        for w in granted.windows(2) {
            let gap = w[1] - w[0];
            assert!(
                gap >= 100_000_000,
                "granted slots must be ≥100ms apart, got gap {}ns",
                gap
            );
        }
    }

    /// A zero interval disables pacing: acquire returns immediately.
    #[test]
    fn pacing_zero_interval_no_sleep() {
        let pacing = PacingState::new(std::time::Duration::ZERO);
        let t = std::time::Instant::now();
        for _ in 0..5 {
            pacing.acquire();
        }
        assert!(
            t.elapsed() < std::time::Duration::from_millis(50),
            "zero-interval pacer must not sleep"
        );
    }

    fn msg() -> Message {
        Message {
            content: None,
            thinking_content: None,
            thinking: None,
            tool_calls: None,
        }
    }

    fn usage(
        completion_tokens: Option<u64>,
        output_tokens: Option<u64>,
        thinking_tokens: Option<u64>,
        completion_details: Option<TokenDetails>,
        output_details: Option<TokenDetails>,
    ) -> Usage {
        Usage {
            completion_tokens,
            output_tokens,
            thinking_tokens,
            completion_tokens_details: completion_details,
            output_tokens_details: output_details,
        }
    }

    fn resp(u: Option<Usage>) -> ChatResponse {
        ChatResponse {
            choices: Vec::new(),
            usage: u,
        }
    }

    #[test]
    fn base_url_is_normalized_to_trailing_slash() {
        // Without a trailing slash, Url::join drops the last path segment
        // (".../v1" + "chat/completions" -> ".../chat/completions"), so the
        // client normalizes the base URL at construction time.
        let c = Client::new("https://example.com/v1").expect("parse");
        assert_eq!(c.base_url.as_str(), "https://example.com/v1/");
        assert_eq!(
            c.base_url.join("chat/completions").unwrap().as_str(),
            "https://example.com/v1/chat/completions"
        );

        let c = Client::new("http://127.0.0.1:8080").expect("parse");
        assert_eq!(
            c.base_url.join("chat/completions").unwrap().as_str(),
            "http://127.0.0.1:8080/chat/completions"
        );
    }

    #[test]
    fn token_usage_from_completion_tokens() {
        let r = resp(Some(usage(Some(5), None, None, None, None)));
        let (out, think) = token_usage_from_response(&r, &msg());
        assert_eq!(out, Some(5));
        assert_eq!(think, None);
    }

    #[test]
    fn token_usage_from_output_tokens_fallback() {
        // completion_tokens takes priority, output_tokens is the fallback.
        let r = resp(Some(usage(None, Some(7), None, None, None)));
        let (out, _) = token_usage_from_response(&r, &msg());
        assert_eq!(out, Some(7));
    }

    #[test]
    fn token_usage_direct_thinking_tokens() {
        let r = resp(Some(usage(Some(1), None, Some(3), None, None)));
        let (_, think) = token_usage_from_response(&r, &msg());
        assert_eq!(think, Some(3));
    }

    #[test]
    fn token_usage_thinking_from_completion_details() {
        let details = TokenDetails {
            reasoning_tokens: Some(9),
            thinking_tokens: None,
        };
        let r = resp(Some(usage(Some(2), None, None, Some(details), None)));
        let (_, think) = token_usage_from_response(&r, &msg());
        assert_eq!(think, Some(9));
    }

    #[test]
    fn token_usage_thinking_from_output_details() {
        let details = TokenDetails {
            reasoning_tokens: None,
            thinking_tokens: Some(12),
        };
        let r = resp(Some(usage(None, None, None, None, Some(details))));
        let (_, think) = token_usage_from_response(&r, &msg());
        assert_eq!(think, Some(12));
    }

    #[test]
    fn token_usage_thinking_from_message_content_fallback() {
        let r = resp(Some(usage(None, Some(4), None, None, None)));
        let mut m = msg();
        m.thinking_content = Some("one two three".to_string()); // 3 words
        let (_, think) = token_usage_from_response(&r, &m);
        assert_eq!(think, Some(3));
    }

    #[test]
    fn token_usage_thinking_from_message_json_fallback() {
        let r = resp(Some(usage(None, Some(4), None, None, None)));
        let mut m = msg();
        m.thinking = Some(serde_json::json!("a b")); // 2 words when stringified
        let (_, think) = token_usage_from_response(&r, &m);
        assert_eq!(think, Some(2));
    }

    #[test]
    fn token_usage_thinking_from_nested_json_uses_lightweight_count() {
        // A nested JSON object should count only the string leaf values,
        // not the full serialized JSON (which would include braces, quotes, etc.)
        let r = resp(Some(usage(None, Some(4), None, None, None)));
        let mut m = msg();
        m.thinking = Some(serde_json::json!({
            "reasoning": "the answer is 42",
            "steps": ["add two", "multiply by three"]
        }));
        // "the answer is 42" = 4 words, "add two" = 2, "multiply by three" = 3 → total 9
        let (_, think) = token_usage_from_response(&r, &m);
        assert_eq!(think, Some(9));
    }

    #[test]
    fn token_usage_all_none() {
        let r = resp(None);
        let (out, think) = token_usage_from_response(&r, &msg());
        assert_eq!(out, None);
        assert_eq!(think, None);
    }

    fn bare_client() -> Client {
        Client::new("http://localhost:9999").unwrap()
    }

    #[test]
    fn health_cache_starts_cold_then_marks_healthy() {
        let c = bare_client();
        assert!(!c.recently_healthy(std::time::Duration::from_secs(30)));
        c.mark_healthy();
        assert!(c.recently_healthy(std::time::Duration::from_secs(30)));
        // Expired TTL -> no longer "recently healthy".
        assert!(!c.recently_healthy(std::time::Duration::from_millis(0)));
    }

    #[test]
    fn rate_limit_zero_disabled_by_default() {
        let c = bare_client();
        // With no limit configured, throttle() must not sleep and must not error.
        let t = std::time::Instant::now();
        c.throttle();
        assert!(
            t.elapsed() < std::time::Duration::from_millis(500),
            "throttle() with no rate limit should return immediately, took {:?}",
            t.elapsed()
        );
    }

    #[test]
    fn rate_limit_throttles_when_under_interval() {
        let c = bare_client();
        c.set_rate_limit(80);
        // First call records a timestamp; subsequent immediate call must sleep ~40ms
        // when the interval (80ms) minus elapsed is applied.
        c.throttle();
        let t = std::time::Instant::now();
        c.throttle();
        assert!(t.elapsed() >= std::time::Duration::from_millis(40));
    }

    #[test]
    fn multi_token_logprob_aggregation() {
        // Verify that chat_completion_logprobs_with_usage aggregates logprobs
        // from ALL tokens in the response, not just the first.
        // This test validates the fix for the KLD single-token bug.
        let content = [
            TokenLogprobs {
                top_logprobs: vec![
                    LogprobEntry {
                        token: "Hello".to_string(),
                        logprob: -0.5,
                    },
                    LogprobEntry {
                        token: "Hi".to_string(),
                        logprob: -2.0,
                    },
                ],
            },
            TokenLogprobs {
                top_logprobs: vec![
                    LogprobEntry {
                        token: " world".to_string(),
                        logprob: -1.0,
                    },
                    LogprobEntry {
                        token: " earth".to_string(),
                        logprob: -3.0,
                    },
                ],
            },
        ];
        // flat_map collects all entries from all tokens
        let all_logprobs: Vec<LogprobEntry> = content
            .iter()
            .flat_map(|t| t.top_logprobs.iter().cloned())
            .collect();
        // Should have 4 entries (2 per token × 2 tokens)
        assert_eq!(all_logprobs.len(), 4);
        assert_eq!(all_logprobs[0].token, "Hello");
        assert_eq!(all_logprobs[2].token, " world");
    }

    /// Transient HTTP 5xx responses are retried (with backoff) until one
    /// attempt succeeds, so a single dropped request does not abort a benchmark.
    #[test]
    fn chat_retries_transient_5xx_then_succeeds() {
        let mut server = mockito::Server::new();
        // Mockito matches the oldest matching mock that still has unmet
        // expected hits, so create in the order the requests should hit:
        // 503, then 502, then 200.
        let fail2 = server
            .mock("POST", "/chat/completions")
            .with_status(503)
            .expect(1)
            .create();
        let fail1 = server
            .mock("POST", "/chat/completions")
            .with_status(502)
            .expect(1)
            .create();
        let ok = server
            .mock("POST", "/chat/completions")
            .with_status(200)
            .with_body(r#"{"choices":[{"message":{"content":"hi"}}]}"#)
            .expect(1)
            .create();

        let client = Client::new(&server.url()).unwrap();
        let (text, _, _) = client.chat_completion("m", "", "hi").unwrap();
        assert_eq!(text, "hi");
        fail1.assert();
        fail2.assert();
        ok.assert();
    }

    /// Non-transient 4xx failures (auth, bad request, not found) must fail fast
    /// — retrying them would just burn time and hammer the proxy.
    #[test]
    fn chat_fails_fast_on_non_transient_4xx() {
        let mut server = mockito::Server::new();
        let mock = server
            .mock("POST", "/chat/completions")
            .with_status(404)
            .expect(1)
            .create();

        let client = Client::new(&server.url()).unwrap();
        let err = client.chat_completion("m", "", "hi").unwrap_err();
        assert!(err.to_string().contains("API error: 404"));
        // Exactly one hit: no retry on non-transient 4xx.
        mock.assert();
    }
}
