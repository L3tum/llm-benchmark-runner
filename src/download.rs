use anyhow::Result;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Duration;

/// Shared, pooled HTTP client for download operations.
/// Reuses connections and TLS sessions across all downloads.
fn pooled_http_client() -> reqwest::blocking::Client {
    static POOL: OnceLock<reqwest::blocking::Client> = OnceLock::new();
    POOL.get_or_init(|| {
        // Follow redirects (HuggingFace `resolve/main` URLs 302 to their CDN),
        // but re-validate every hop: any redirect targeting a private/reserved
        // host is refused, preserving the original SSRF protection.
        let redirect_policy = reqwest::redirect::Policy::custom(
            |attempt: reqwest::redirect::Attempt| -> reqwest::redirect::Action {
                if attempt.previous().len() > 10 {
                    return attempt.error("Too many redirects (max 10)");
                }
                let target = attempt.url();
                if let Some(host) = target.host_str()
                    && !is_unsafe_host(host)
                {
                    return attempt.follow();
                }
                eprintln!("  Refusing redirect to unsafe target: {}", target);
                attempt.error("Redirect target failed SSRF validation")
            },
        );
        reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(120))
            .redirect(redirect_policy)
            .pool_max_idle_per_host(10)
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .expect("failed to build pooled HTTP client")
    })
    .clone()
}

/// Returns true when an IP is loopback, private (RFC1918), link-local,
/// unique-local (fc00::/7), unspecified, or an IPv4-mapped-IPv6 form
/// (`::ffff:a.b.c.d`) of any of those.
fn is_unsafe_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            v4.is_unspecified() || v4.is_loopback() || v4.is_private() || v4.is_link_local()
        }
        std::net::IpAddr::V6(v6) => {
            v6.is_unspecified()
                || v6.is_loopback()
                || v6.is_unicast_link_local()
                || v6.is_unique_local()
                // IPv4-mapped-IPv6 is judged as the mapped IPv4 address.
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| is_unsafe_ip(std::net::IpAddr::V4(v4)))
        }
    }
}

/// Returns true when a host is "localhost" or an unsafe IP literal.
/// Used both for initial URL validation and per-hop redirect validation.
/// (Resolved addresses are checked separately in `validate_url`.)
/// Note: `url` serializes IPv6 hosts with brackets ("[::1]"), so strip
/// them before parsing as an IP literal.
fn is_unsafe_host(host_str: &str) -> bool {
    if host_str.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let literal = host_str.trim_start_matches('[').trim_end_matches(']');
    matches!(literal.parse::<std::net::IpAddr>(), Ok(ip) if is_unsafe_ip(ip))
}

/// Resolve a host to socket addresses for SSRF validation. Production uses
/// the blocking system resolver; tests use a fake that never performs live
/// DNS (IP literals resolve to themselves, hostnames resolve to nothing),
/// and the resolution tests pass an explicit resolver instead.
#[cfg(not(test))]
fn resolve_host_for_validation(host: &str, port: u16) -> Result<Vec<std::net::SocketAddr>> {
    use std::net::ToSocketAddrs;
    (host, port)
        .to_socket_addrs()
        .map(|addrs| addrs.collect())
        .map_err(|e| anyhow::anyhow!("Failed to resolve URL host '{}': {}", host, e))
}

#[cfg(test)]
fn resolve_host_for_validation(host: &str, port: u16) -> Result<Vec<std::net::SocketAddr>> {
    // No live DNS in unit tests: literals resolve to themselves, hostnames to nothing.
    use std::net::{IpAddr, SocketAddr};
    let literal = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = literal.parse::<IpAddr>() {
        return Ok(vec![SocketAddr::new(ip, port)]);
    }
    Ok(Vec::new())
}

/// Validate a URL for SSRF safety.
/// - Scheme must be `https`
/// - Host must not be a private/reserved IP literal
/// - Host must not *resolve* to a private/reserved IP (any A/AAAA record)
/// - Must be a valid, parseable URL with a host component
fn validate_url(url: &str) -> Result<()> {
    validate_url_with_resolver(url, resolve_host_for_validation)
}

/// `validate_url` with an injectable resolver seam so unit tests can assert
/// resolution-based rejections without live DNS.
fn validate_url_with_resolver<R>(url: &str, resolve: R) -> Result<()>
where
    R: FnOnce(&str, u16) -> Result<Vec<std::net::SocketAddr>>,
{
    let parsed =
        reqwest::Url::parse(url).map_err(|e| anyhow::anyhow!("Invalid URL '{}': {}", url, e))?;

    // Only allow HTTPS
    if parsed.scheme() != "https" {
        return Err(anyhow::anyhow!(
            "URL scheme '{}' not allowed (only https:// permitted) for URL: {}",
            parsed.scheme(),
            url
        ));
    }

    // Validate the host is not a private/reserved address
    let host_str = parsed
        .host_str()
        .ok_or_else(|| anyhow::anyhow!("URL has no host component: {}", url))?;

    if is_unsafe_host(host_str) {
        return Err(anyhow::anyhow!(
            "URL host '{}' is a private/reserved address: {}",
            host_str,
            url
        ));
    }

    // Also reject hosts that resolve to a private/reserved address
    // (DNS rebinding, hostname spellings of 127.0.0.1, ...): ANY resolved
    // address in the unsafe range is refused.
    let port = parsed.port_or_known_default().unwrap_or(443);
    if let Some(unsafe_addr) =
        resolve(host_str, port)?.into_iter().find(|addr| is_unsafe_ip(addr.ip()))
    {
        return Err(anyhow::anyhow!(
            "URL host '{}' resolved to a private/reserved address {}: {}",
            host_str,
            unsafe_addr,
            url
        ));
    }

    Ok(())
}

/// Download a URL with retry, exponential backoff, and timeout, returning the response bytes.
///
/// * `url` - the URL to download
/// * `max_retries` - number of retry attempts (0 = no retry)
/// * `timeout_secs` - per-request timeout in seconds
/// * `user_agent` - User-Agent header to identify the caller
pub fn download_with_retry_bytes(
    url: &str,
    max_retries: u32,
    timeout_secs: u64,
    user_agent: &str,
) -> Result<bytes::Bytes> {
    download_with_retry_checked(url, max_retries, timeout_secs, user_agent, None, None)
}

/// Download a URL with retry, exponential backoff, and timeout, with an optional
/// Shared download implementation: retries with exponential backoff on
/// transport errors, HTTP error statuses, and checksum mismatches (all of
/// which are commonly transient, e.g. CDN glitches or a proxy serving a
/// truncated body). `expected_sha256` takes precedence over the pinned
/// registry entry for `url` when both are present.
fn download_with_retry_checked(
    url: &str,
    max_retries: u32,
    timeout_secs: u64,
    user_agent: &str,
    auth_header: Option<&str>,
    expected_sha256: Option<&str>,
) -> Result<bytes::Bytes> {
    let expected = expected_sha256
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| lookup_checksum(url).map(str::to_string));
    #[cfg(not(test))]
    validate_url(url)?;
    let client = pooled_http_client();
    let mut last_err: Option<anyhow::Error> = None;
    for attempt in 0..=max_retries {
        let mut request = client
            .get(url)
            .header("User-Agent", user_agent)
            .timeout(Duration::from_secs(timeout_secs));
        if let Some(token) = auth_header {
            request = request.header("Authorization", format!("Bearer {token}"));
        }
        let outcome = match request.send() {
            Ok(resp) => {
                // Reject non-success HTTP statuses (4xx/5xx) instead of
                // treating the error page body as a successful download.
                if !resp.status().is_success() {
                    let status = resp.status();
                    Err(anyhow::anyhow!("HTTP {status} while downloading {url}"))
                } else {
                    match resp.bytes() {
                        Ok(bytes) => {
                            if let Some(expected) = &expected {
                                let actual = sha256_hex(&bytes);
                                if !actual.eq_ignore_ascii_case(expected) {
                                    Err(anyhow::anyhow!(
                                        "Checksum mismatch for {}: expected {}, got {} ({} bytes downloaded)",
                                        url,
                                        expected,
                                        actual,
                                        bytes.len()
                                    ))
                                } else {
                                    Ok(bytes)
                                }
                            } else {
                                Ok(bytes)
                            }
                        }
                        Err(e) => Err(anyhow::Error::from(e)),
                    }
                }
            }
            Err(e) => Err(anyhow::Error::from(e)),
        };
        match outcome {
            Ok(bytes) => return Ok(bytes),
            Err(err) => {
                if attempt < max_retries {
                    let wait_time = Duration::from_secs(2u64.pow(attempt));
                    eprintln!(
                        "  Download {} attempt {}/{} failed: {}; retrying in {}s",
                        url,
                        attempt + 1,
                        max_retries,
                        err,
                        wait_time.as_secs()
                    );
                    std::thread::sleep(wait_time);
                }
                last_err = Some(err);
            }
        }
    }
    // Include the underlying cause inline so the top-level message (which is
    // what callers print) preserves actionable detail like the exact
    // "Checksum mismatch … expected … got …" text rather than hiding it in
    // the anyhow source chain.
    let last_err = last_err.unwrap();
    Err(anyhow::anyhow!(
        "Failed to download {} after {} retries ({}s timeout): {}",
        url,
        max_retries,
        timeout_secs,
        last_err
    ))
}

/// Compute the lowercase hex SHA-256 digest of the given bytes.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    // Single pre-sized write avoids 32 separate format! allocations.
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        write!(hex, "{:02x}", byte).expect("write to String is infallible");
    }
    hex
}

/// Registry of pinned dataset URLs -> expected SHA-256 (hex).
/// Any download whose URL is present here is verified on every fetch; a
/// mismatch fails the download rather than silently using tampered data.
/// URLs not yet registered fall back to warn-and-continue so existing
/// (and not-yet-audited) datasets keep working.
pub fn checksum_registry() -> &'static HashMap<String, &'static str> {
    static REGISTRY: OnceLock<HashMap<String, &'static str>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let mut m: HashMap<String, &'static str> = HashMap::new();
        // SuperGPQA (hf resolve main) — fetched 2026-08-04
        m.insert(
            "https://huggingface.co/datasets/m-a-p/SuperGPQA/resolve/main/SuperGPQA-all.jsonl".to_string(),
            "28b998e70205ee95e540317b5adc06a06552a3961fb50b153df126b833f7a910",
        );
        // bullshit-bench benchmark (github raw main) — fetched 2026-08-04
        m.insert(
            "https://raw.githubusercontent.com/petergpt/bullshit-benchmark/main/questions.v2.json".to_string(),
            "43f43d14bd20ddf17a29fafad2c3e9862e06c2e9c4a5bc94cf08d6ee2a6b1ece",
        );
        // Google IFEval (jsonl) — fetched 2026-08-04 (parser still being migrated)
        m.insert(
            "https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl".to_string(),
            "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2",
        );
        // HuggingFaceH4/MATH-500 (jsonl) — fetched 2026-08-04 (parser still being migrated)
        m.insert(
            "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl".to_string(),
            "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
        );
        // --- HF datasets migrated to parquet shards (fetched 2026-08-04) ---
        m.insert(
            "https://huggingface.co/datasets/truthfulqa/truthful_qa/resolve/main/multiple_choice/validation-00000-of-00001.parquet".to_string(),
            "23f08e230ca4ed66babf3a72419af7cbde1f3d734dd396ac4cf6d088bd162afd",
        );
        m.insert(
            "https://huggingface.co/datasets/truthfulqa/truthful_qa/resolve/main/generation/validation-00000-of-00001.parquet".to_string(),
            "dfb1004b8ab83b22e8e476c76d5ac6074ff35c43946a724e810de3d83c3e21a5",
        );
        m.insert(
            "https://huggingface.co/datasets/EdinburghNLP/xsum/resolve/main/data/test-00000-of-00001.parquet".to_string(),
            "224e9dbc6fed987759c1954603b43cb280b8d475d78893779130aa707d967ed7",
        );
        m.insert(
            "https://huggingface.co/datasets/ehovy/race/resolve/main/all/test-00000-of-00001.parquet".to_string(),
            "442e6b5f22f525811544016552b2ee7d8d1b8ef31e989132edc86e7925f94136",
        );
        m.insert(
            "https://huggingface.co/datasets/stanfordnlp/snli/resolve/main/plain_text/test-00000-of-00001.parquet".to_string(),
            "4696deda851c4d2385f26b58f2e13f9ed9f08ea7b42a3f4c2b97a9d08448878c",
        );
        m.insert(
            "https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/main/squad_v2/validation-00000-of-00001.parquet".to_string(),
            "0560174ab095c5ac0a8c8dc8da05f1625453c45a77e4ce9cabc6947ddfdd24cb",
        );
        m.insert(
            "https://huggingface.co/datasets/nq_open/resolve/main/nq_open/validation-00000-of-00001.parquet".to_string(),
            "b074bed0bccb56fa1551a8ac1c9c51ce89bc11c7fbb6a9c713b2c33a98531e12",
        );
        m.insert(
            "https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/main/rc.nocontext/validation-00000-of-00001.parquet".to_string(),
            "48a5005c0eb4f8a4ae5b9868644297fd5bf1e694aeb3dc9c8ab958cac0d5b201",
        );
        m.insert(
            "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/main/data/test-00000-of-00001.parquet".to_string(),
            "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
        );
        m.insert(
            "https://huggingface.co/datasets/li-lab/MMLU-ProX/resolve/main/en/test-00000-of-00001.parquet".to_string(),
            "0b0e1451ca45d44385d936c953336a3a9e68a53af498c699b02c4f960ae24b7f",
        );
        // --- BBH (default task subset) parquet shards (fetched 2026-08-04) ---
        let bbh = |task: &str| {
            format!(
                "https://huggingface.co/datasets/lukaemon/bbh/resolve/main/{}/test-00000-of-00001.parquet",
                task
            )
        };
        let bbh_tasks: &[(&str, &str)] = &[
            ("logical_deduction_three_objects", "69666640c655c70e4ee6628dd2475e911981b0e828e43ac69bbb9d8144144586"),
            ("logical_deduction_five_objects", "413dd1a9abdaeffa6ec7869c21914050f0604adec94048c60071b80889189a8e"),
            ("temporal_sequences", "b12750a723e54541eb27f6f534d5f91650e8d406e81cd5ac23c3ee7f780ad8ce"),
            ("disambiguation_qa", "94f25b514de46673114f229eea71a88b22f5777fc852f4b71ccb0291fd65b0de"),
            ("hyperbaton", "e231956d054f3bfa868482348e9c089d41239cc5a1aafe4e1b08a6fcbd0474c7"),
            ("reasoning_about_colored_objects", "5c93a11b4ced66cc2afe4cd1348a36666eba10a2aeaa023c0e3609102f4ad130"),
            ("object_counting", "81f3549f01589125e5d7bee1f5a261a0611c418c1b3bee6b9bc25136b5915fc0"),
            ("tracking_shuffled_objects_three_objects", "b3d557e426ac57f4b2194b4be5d810eb4425ff5a2c776d9b0bb6572b246c4564"),
        ];
        for (task, sha) in bbh_tasks {
            m.insert(bbh(task).to_string(), sha);
        }
        // --- Corrected-source datasets (fetched 2026-08-04) ---
        m.insert(
            "https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/main/3.0.0/test-00000-of-00001.parquet".to_string(),
            "04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e",
        );
        m.insert(
            "https://huggingface.co/datasets/PatronusAI/HaluBench/resolve/main/data/test-00000-of-00001.parquet".to_string(),
            "c7e9cf966085ffae88d2947744418a05a26ea94380c35c238b9fc12ecb874cdc",
        );
        m.insert(
            "https://huggingface.co/datasets/saeidasgari/mmlu-pro-plus/resolve/main/data/test-00000-of-00001.parquet".to_string(),
            "0e582410f640124642da94c0c850dd4c761635d07ea1213f2a0edc46a3f236c5",
        );
        m.insert(
            "https://huggingface.co/datasets/cruxeval-org/cruxeval/resolve/main/test.jsonl".to_string(),
            "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96",
        );
        m.insert(
            "https://huggingface.co/datasets/McGill-NLP/FaithDial/resolve/main/data/test.json".to_string(),
            "acae13df566cdb2bf28274465a9b314dd0f66211fb9d40781c3c6922df33f674",
        );
        m.insert(
            "https://huggingface.co/datasets/akariasai/PopQA/resolve/main/test.tsv".to_string(),
            "9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b",
        );
        m.insert(
            "https://fever.ai/download/fever/shared_task_dev.jsonl".to_string(),
            "e89865bfe1b4dd054e03dd57d7241a6fde24862905f31117cf0cd719f7c78df7",
        );
        m.insert(
            "https://huggingface.co/datasets/swiss-ai/harmbench/resolve/main/DirectRequest/test-00000-of-00001.parquet".to_string(),
            "1b1ca634c144ea5e796954c0308195305b93296683633230103f490e78bfc152",
        );
        m.insert(
            "https://huggingface.co/datasets/jzjiao/halueval-sft/resolve/main/data/test-00000-of-00001-af0f10a1c83a1f93.parquet".to_string(),
            "f6c8a542a13b99b3f2e1a37a088afc5b8b1c5e1e1326b1880f679cc763e5add4",
        );
        // --- AdventureWorks SQL benchmark CSVs (fetched 2026-08-09) ---
        let aw = |f: &str| {
            format!(
                "https://raw.githubusercontent.com/nlothian/llm-sql-benchmark/main/packages/data-adventureworks/assets/tables/{}",
                f
            )
        };
        let aw_csvs: &[(&str, &str)] = &[
            ("Customer.csv", "53099af90e55216a5751b5f1e5805ce417b0fe73425c35d671b94283234ffeaa"),
            ("Date.csv", "724c0eb0afa91acc3d5e7f2e32276215bc8ac8f3a18ebcdf8ce73d3b7636a4ef"),
            ("Product.csv", "f2a822d22767ca21555f90fe43c2db5db86b3d2acc45de105661faca6b8ec78b"),
            ("Reseller.csv", "3b4795ec41491a82f7bc3fcb3ca83097ce62f62c4b69bc9cfea09348195f8c68"),
            ("Sales.csv", "93e25bb53371b4a538f21671c2b46818c9611c0645bae90ba873d04fd05d621e"),
            ("Sales_Order.csv", "2fc6ad355dca2b0b62f26e1c839e4195ff61b45edfa95a49313caf7b3d6b9fb9"),
            ("Sales_Territory.csv", "beb2d08171cdd7bcae09cefee28a4d99092ae4e1de1604ea6bc98fc010f5cb1c"),
        ];
        for (fname, sha) in aw_csvs {
            m.insert(aw(fname).to_string(), sha);
        }
        // AdventureWorks SQL questions (fetched 2026-08-09)
        m.insert(
            "https://raw.githubusercontent.com/nlothian/llm-sql-benchmark/main/packages/data-adventureworks/questions.json".to_string(),
            "056cd6aeff5d87997e768ab32e0b13d0702fef4d27baf51824a2d9f155a0dae3",
        );
        m
    })
}

/// Look up an expected SHA-256 for a dataset URL, if one is registered.
pub fn lookup_checksum(url: &str) -> Option<&'static str> {
    checksum_registry().get(url).copied()
}

/// Convert an Arrow scalar value at `row` of `col` into a JSON value.
///
/// Part of the parquet-migration infrastructure for benchmarks whose datasets
/// moved to HF parquet shards. Consumed by `download_parquet_records`.
fn arrow_value_to_json(col: &dyn arrow::array::Array, row: usize) -> serde_json::Value {
    use arrow::array::{
        Array as _, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
        Int64Array, LargeListArray, LargeStringArray, ListArray, StringArray, StructArray,
        UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    };
    use arrow::datatypes::DataType;
    if col.is_null(row) {
        return serde_json::Value::Null;
    }
    match col.data_type() {
        DataType::Boolean => serde_json::json!(
            col.as_any()
                .downcast_ref::<BooleanArray>()
                .map(|a| a.value(row))
                .unwrap_or(false)
        ),
        DataType::Int8 => serde_json::json!(
            col.as_any()
                .downcast_ref::<Int8Array>()
                .map(|a| a.value(row))
                .unwrap_or(0)
        ),
        DataType::Int16 => serde_json::json!(
            col.as_any()
                .downcast_ref::<Int16Array>()
                .map(|a| a.value(row))
                .unwrap_or(0)
        ),
        DataType::Int32 => serde_json::json!(
            col.as_any()
                .downcast_ref::<Int32Array>()
                .map(|a| a.value(row))
                .unwrap_or(0)
        ),
        DataType::Int64 => serde_json::json!(
            col.as_any()
                .downcast_ref::<Int64Array>()
                .map(|a| a.value(row))
                .unwrap_or(0)
        ),
        DataType::UInt8 => serde_json::json!(
            col.as_any()
                .downcast_ref::<UInt8Array>()
                .map(|a| a.value(row))
                .unwrap_or(0)
        ),
        DataType::UInt16 => serde_json::json!(
            col.as_any()
                .downcast_ref::<UInt16Array>()
                .map(|a| a.value(row))
                .unwrap_or(0)
        ),
        DataType::UInt32 => serde_json::json!(
            col.as_any()
                .downcast_ref::<UInt32Array>()
                .map(|a| a.value(row))
                .unwrap_or(0)
        ),
        DataType::UInt64 => serde_json::json!(
            col.as_any()
                .downcast_ref::<UInt64Array>()
                .map(|a| a.value(row))
                .unwrap_or(0)
        ),
        DataType::Float32 => serde_json::json!(
            col.as_any()
                .downcast_ref::<Float32Array>()
                .map(|a| a.value(row))
                .unwrap_or(0.0)
        ),
        DataType::Float64 => serde_json::json!(
            col.as_any()
                .downcast_ref::<Float64Array>()
                .map(|a| a.value(row))
                .unwrap_or(0.0)
        ),
        DataType::Utf8 => serde_json::json!(
            col.as_any()
                .downcast_ref::<StringArray>()
                .map(|a| a.value(row))
                .unwrap_or("")
        ),
        DataType::LargeUtf8 => serde_json::json!(
            col.as_any()
                .downcast_ref::<LargeStringArray>()
                .map(|a| a.value(row))
                .unwrap_or("")
        ),
        DataType::List(_) => {
            // Schema drift (arrow type not matching the declared DataType) must
            // not panic: degrade to Null rather than taking down the whole run.
            let Some(arr) = col.as_any().downcast_ref::<ListArray>() else {
                return serde_json::Value::Null;
            };
            let vals = arr.value(row);
            (0..vals.len())
                .map(|i| arrow_value_to_json(&vals, i))
                .collect()
        }
        DataType::LargeList(_) => {
            let Some(arr) = col.as_any().downcast_ref::<LargeListArray>() else {
                return serde_json::Value::Null;
            };
            let vals = arr.value(row);
            (0..vals.len())
                .map(|i| arrow_value_to_json(&vals, i))
                .collect()
        }
        DataType::Struct(fields) => {
            let Some(arr) = col.as_any().downcast_ref::<StructArray>() else {
                return serde_json::Value::Null;
            };
            let mut obj = serde_json::Map::new();
            for (i, field) in fields.iter().enumerate() {
                let child = arr.column(i);
                obj.insert(
                    field.name().clone(),
                    arrow_value_to_json(child.as_ref(), row),
                );
            }
            serde_json::Value::Object(obj)
        }
        _ => serde_json::Value::Null,
    }
}

/// Download a parquet dataset and return its rows as generic JSON objects.
/// Each Arrow record is converted to a `serde_json::Value` so downstream code
/// can deserialize into its existing serde structs. Registered URLs are
/// checksum-verified via `download_with_retry_bytes`.
///
/// Part of the parquet-migration infrastructure; benchmarks migrate over to it
/// incrementally as their parsers are rewritten.
pub fn download_parquet_records(
    url: &str,
    max_retries: u32,
    timeout_secs: u64,
    user_agent: &str,
) -> Result<Vec<serde_json::Value>> {
    let bytes = download_with_retry_bytes(url, max_retries, timeout_secs, user_agent)?;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    let reader = builder.build()?;
    let mut rows = Vec::new();
    for batch in reader {
        let batch = batch?;
        let cols = batch.columns();
        for row in 0..batch.num_rows() {
            let mut obj = serde_json::Map::new();
            for (i, field) in batch.schema().fields().iter().enumerate() {
                obj.insert(
                    field.name().clone(),
                    arrow_value_to_json(cols[i].as_ref(), row),
                );
            }
            rows.push(serde_json::Value::Object(obj));
        }
    }
    Ok(rows)
}

/// Download bytes with retry/backoff/timeout, optionally verifying the SHA-256
/// digest of the result. When `expected_sha256` is `Some`, a mismatch is an error.
/// Passing `None` preserves the existing unverified behavior.
pub fn download_with_retry_bytes_sha256(
    url: &str,
    max_retries: u32,
    timeout_secs: u64,
    user_agent: &str,
    expected_sha256: Option<&str>,
) -> Result<(bytes::Bytes, String)> {
    // Enforce the explicit hash inside the download loop (with retries),
    // falling back to the pinned registry entry when none is given.
    let bytes =
        download_with_retry_checked(url, max_retries, timeout_secs, user_agent, None, expected_sha256)?;
    // Reuse a known hash when verification already succeeded, to avoid a
    // second O(n) SHA-256 pass (P4.5e): verification proved the bytes match.
    let expected = expected_sha256
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let hash = expected
        .or_else(|| lookup_checksum(url).map(str::to_string))
        .unwrap_or_else(|| sha256_hex(&bytes));
    Ok((bytes, hash))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datasets;
    use mockito::{Server, ServerGuard};
    use std::io::{Read, Write};

    fn start_mock_server() -> ServerGuard {
        Server::new()
    }

    #[test]
    fn test_download_with_retry_bytes_success() {
        let mut server = start_mock_server();
        let expected_body = "hello world";
        let mock = server
            .mock("GET", "/data")
            .with_status(200)
            .with_header("Content-Type", "text/plain")
            .with_body(expected_body)
            .create();

        let url = format!("{}/data", server.url());
        let bytes = download_with_retry_bytes(&url, 3, 10, "test-agent").unwrap();
        assert_eq!(String::from_utf8(bytes.to_vec()).unwrap(), expected_body);
        mock.assert();
    }

    #[test]
    fn test_download_with_retry_bytes_success_check_headers() {
        let mut server = start_mock_server();
        let expected_body = "data";
        // Use expect to capture the User-Agent header
        let mock = server
            .mock("GET", "/data")
            .match_header("User-Agent", "my-agent")
            .with_status(200)
            .with_body(expected_body)
            .create();

        let url = format!("{}/data", server.url());
        let bytes = download_with_retry_bytes(&url, 3, 10, "my-agent").unwrap();
        assert_eq!(String::from_utf8(bytes.to_vec()).unwrap(), expected_body);
        mock.assert();
    }

    // P5.6: Retry success-after-failure seam.
    // Uses a raw TCP listener that drops the first connection immediately
    // (causing a transport-level error) and then serves a proper HTTP 200 on
    // EVERY subsequent connection, exercising the retry loop in
    // `download_with_retry_bytes`. Because the HTTP client is connection-
    // pooled, the number of connections the client actually opens is not
    // exactly "fail once, then succeed once": under parallel-suite load a
    // retried request can open a fresh connection, a connection reset can
    // cost an attempt, or the single served 200 could be consumed by an
    // attempt that still fails. Serving the 200 on every later connection
    // (instead of returning after the first success) makes the test robust
    // to however many connections the client opens. The accept loop is
    // terminated with an explicit "QUIT" sentinel connection after the
    // download completes, so the server thread can be joined cleanly and
    // does not leak across test runs.
    #[test]
    fn test_download_retry_then_success() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let url = format!("http://127.0.0.1:{port}/data");

        let handle = std::thread::spawn(move || {
            let mut first = true;
            for result in listener.incoming() {
                let mut stream = match result {
                    Ok(s) => s,
                    Err(_) => break,
                };
                if first {
                    // First connection: drop immediately (transport error).
                    first = false;
                    drop(stream);
                    continue;
                }
                // Read the request head; "QUIT" is the shutdown sentinel
                // sent by the test once the download has completed.
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(10)));
                let mut buf = [0u8; 1024];
                let n = match stream.read(&mut buf) {
                    Ok(n) => n,
                    Err(_) => continue,
                };
                let head = String::from_utf8_lossy(&buf[..n]);
                if head.trim().eq_ignore_ascii_case("quit") {
                    let _ = stream.write_all(
                        b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                    break;
                }
                // Every later connection: serve a proper HTTP 200 response.
                let body = b"hello world";
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.write_all(body);
                // Flush and allow shutdown
                let _ = stream.flush();
            }
        });

        // max_retries=1 means up to 2 attempts; backoff is 2^0=1s.
        // This test takes ~1s due to the exponential backoff sleep.
        let bytes = download_with_retry_bytes(&url, 1, 10, "test-agent").unwrap();
        assert_eq!(String::from_utf8(bytes.to_vec()).unwrap(), "hello world");

        // Stop the server thread: the accept loop blocks on read, so send
        // the sentinel and join to avoid leaking a hung thread.
        if let Ok(mut quit) = std::net::TcpStream::connect(("127.0.0.1", port)) {
            let _ = quit.write_all(b"QUIT\r\n");
        }
        handle.join().unwrap();
    }

    #[test]
    fn test_download_with_retry_bytes_timeout_error() {
        // Test that an unreachable URL causes an error after retries
        // (the timeout is 1 second, so this will fail quickly with a connection timeout/error)
        let result = download_with_retry_bytes("http://localhost:1", 0, 1, "test-agent");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("Failed to download"));
        assert!(err_msg.contains("localhost"));
    }

    #[test]
    fn test_download_with_retry_bytes_timeout_not_exceeded() {
        // The timeout is enforced by the client builder. We can't easily
        // simulate a slow server with mockito in a deterministic way, but
        // we can verify that the client is built with the correct timeout
        // by checking that a successful request works within the timeout.
        let mut server = start_mock_server();
        let mock = server
            .mock("GET", "/data")
            .with_status(200)
            .with_body("ok")
            .create();

        let url = format!("{}/data", server.url());
        // With a 1-second timeout, a fast server should work
        let bytes = download_with_retry_bytes(&url, 0, 1, "test-agent").unwrap();
        assert_eq!(String::from_utf8(bytes.to_vec()).unwrap(), "ok");
        mock.assert();
    }

    // --- P2-3: SHA-256 download integrity ---

    #[test]
    fn test_download_sha256_correct_hash_passes() {
        let mut server = start_mock_server();
        let body = "hello world";
        let mock = server
            .mock("GET", "/data")
            .with_status(200)
            .with_body(body)
            .create();
        let url = format!("{}/data", server.url());
        let expected = sha256_hex(body.as_bytes());
        let (bytes, hash) =
            download_with_retry_bytes_sha256(&url, 0, 10, "test-agent", Some(&expected)).unwrap();
        assert_eq!(String::from_utf8(bytes.to_vec()).unwrap(), body);
        assert_eq!(hash, expected);
        mock.assert();
    }

    #[test]
    fn test_download_sha256_wrong_hash_fails() {
        let mut server = start_mock_server();
        let body = "hello world";
        let mock = server
            .mock("GET", "/data")
            .with_status(200)
            .with_body(body)
            .create();
        let url = format!("{}/data", server.url());
        let result = download_with_retry_bytes_sha256(&url, 0, 10, "test-agent", Some("deadbeef"));
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("Checksum mismatch"),
            "unexpected error: {}",
            err
        );
        mock.assert();
    }

    #[test]
    fn test_download_sha256_none_opt_out() {
        let mut server = start_mock_server();
        let body = "hello world";
        let mock = server
            .mock("GET", "/data")
            .with_status(200)
            .with_body(body)
            .create();
        let url = format!("{}/data", server.url());
        let (bytes, _) = download_with_retry_bytes_sha256(&url, 0, 10, "test-agent", None).unwrap();
        assert_eq!(String::from_utf8(bytes.to_vec()).unwrap(), body);
        mock.assert();
    }

    #[test]
    fn test_registry_has_coding_reachable_entries() {
        // The registry should contain the reachable datasets.
        assert!(
            lookup_checksum(
                "https://huggingface.co/datasets/m-a-p/SuperGPQA/resolve/main/SuperGPQA-all.jsonl"
            )
            .is_some()
        );
        // An unknown URL returns None (warn-and-continue path).
        assert!(lookup_checksum("https://example.invalid/x.json").is_none());
    }

    // --- SSRF validation tests ---

    #[test]
    fn validate_url_rejects_http() {
        let result = validate_url("http://example.com/data");
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("scheme"));
    }

    #[test]
    fn validate_url_rejects_loopback() {
        let result = validate_url("https://127.0.0.1/data");
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("private"));
    }

    #[test]
    fn validate_url_rejects_localhost() {
        let result = validate_url("https://localhost/data");
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("localhost"));
    }

    /// Live-network regression test proving the pinned MMLU-Pro checksum matches
    /// the bytes HuggingFace actually serves (the original bug: the client did
    /// not follow the 302 redirect to the CDN, so it hashed the tiny redirect
    /// body instead of the parquet and reported a spurious mismatch).
    #[test]
    #[ignore = "requires network access to huggingface.co"]
    fn test_mmlu_pro_live_download_matches_pinned_checksum() {
        let url = datasets::MMLU_PRO.url;
        let expected = lookup_checksum(url).expect("MMLU-Pro URL should have a pinned checksum");
        let bytes = download_with_retry_bytes(url, 2, 120, "llm-benchmark-runner (checksum-regression-test)")
            .expect("live MMLU-Pro download should succeed after redirect-following fix");
        assert_eq!(sha256_hex(&bytes), expected.to_lowercase());
        assert_eq!(bytes.len(), 4_144_185);
    }

    #[test]
    fn validate_url_rejects_private_ip() {
        let result = validate_url("https://192.168.1.1/data");
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("private"));
    }

    #[test]
    fn validate_url_allows_public_https() {
        let result = validate_url("https://huggingface.co/datasets/test/data");
        assert!(result.is_ok());
    }

    // M-SEC1: literal private/reserved IP hosts must be rejected, including
    // IPv6 forms and IPv4-mapped-IPv6 (`::ffff:`) forms.
    #[test]
    fn validate_url_rejects_reserved_ip_literals() {
        let bad = [
            "https://127.0.0.1/data",
            "https://[::1]/data",
            "https://192.168.1.1/data",
            "https://10.0.0.5/data",
            "https://169.254.1.1/data",
            "https://[fc00::1]/data",
            "https://[::ffff:127.0.0.1]/data",
        ];
        for url in bad {
            let result = validate_url(url);
            assert!(result.is_err(), "{} must be rejected", url);
        }
    }

    #[test]
    fn validate_url_allows_public_ip_literal() {
        assert!(validate_url("https://93.184.216.34/data").is_ok());
    }

    // M-SEC1: DNS-rebinding style hosts — the literal string is a normal
    // hostname, but the resolved address is loopback. Uses the resolver seam
    // (no live DNS).
    #[test]
    fn validate_url_rejects_hostname_resolving_to_loopback() {
        let result = validate_url_with_resolver(
            "https://rebinding.example.com/data",
            |_host, port| {
                Ok(vec![std::net::SocketAddr::new(
                    "127.0.0.1".parse().unwrap(),
                    port,
                )])
            },
        );
        let err = result.unwrap_err().to_string();
        assert!(err.contains("resolved"), "unexpected error: {}", err);
    }

    #[test]
    fn validate_url_allows_hostname_resolving_to_public_ip() {
        let result = validate_url_with_resolver(
            "https://public.example.com/data",
            |_host, port| {
                Ok(vec![std::net::SocketAddr::new(
                    "93.184.216.34".parse().unwrap(),
                    port,
                )])
            },
        );
        assert!(result.is_ok());
    }
}
