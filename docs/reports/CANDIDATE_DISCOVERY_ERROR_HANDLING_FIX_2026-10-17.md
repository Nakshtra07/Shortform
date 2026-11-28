# AutoShorts 11.0 — Candidate Discovery Error Handling & Retry Classification Fix

**Report Date:** 2026-10-17  
**Status:** COMPLETE & ADVERSARIALLY VERIFIED  
**Target Codebase:** `autoshorts/src-tauri/src/llm.rs`  
**Branch:** `feature/autoclip-scoring-topn`  
**Reference Report:** `docs/reports/CANDIDATE_DISCOVERY_NVIDIA_NIM_FAILURE_ROOT_CAUSE_2026-10-17.md`  

---

## Executive Summary & Verdict

### Final Verdict: `PASSED (FULL REPAIR VERIFIED)`

The candidate discovery error-masking and retry-classification defects documented in the 2026-10-17 root-cause audit have been completely resolved. All underlying transport failures (`reqwest::Error`) are now preserved with structured cause-chain formatting (`{:#}`) and typed error classification without leaking API tokens, bearer authorization headers, request bodies, or transcript contents.

The retry wrapper (`query_provider_with_retry`) now classifies errors via typed inspection of the underlying transport causes (timeout, connect, connection reset) and HTTP response statuses (429 rate limit, 500/502/503/504 server errors) rather than superficial string matching against top-level error wrappers. Permanent client errors (400, 401, 403, 422) fail fast on the initial attempt without retry. Multi-window candidate discovery log messages now explicitly differentiate between initial-attempt failures and retry exhaustion.

All 588 tests in `cargo test -p autoshorts --lib -j 2` pass deterministically offline with zero external network requests and zero billable API calls.

---

## 1. Problem Diagnosis & Defects Resolved

As established in `docs/reports/CANDIDATE_DISCOVERY_NVIDIA_NIM_FAILURE_ROOT_CAUSE_2026-10-17.md`:

1. **Error Masking Defect:**
   - In `autoshorts/src-tauri/src/llm.rs`, HTTP transport dispatch used `.send().await.context("calling NVIDIA NIM endpoint")?` (and analogous `.context("...")?` across all providers).
   - In `anyhow`, single-brace display (`{}`) outputs only the outermost context wrapper (`"calling NVIDIA NIM endpoint"`), discarding the underlying `reqwest::Error` cause chain (e.g., connection reset, client-side timeout, DNS resolution failure).
2. **Superficial String Retry-Matching Defect:**
   - `query_provider_with_retry` inspected `err.to_string()` for substrings `"429"`, `"500"`, `"502"`, `"503"`.
   - Because the outer string was `"calling NVIDIA NIM endpoint"`, string matching always returned `false`. As a result, the retry loop aborted immediately on the first attempt without retrying, despite `max_retries = 2`.
3. **Misleading Diagnostics:**
   - Sliding window discovery logged `"[Window X/4] Warning: Window [...] failed after retries: calling NVIDIA NIM endpoint"`, falsely asserting that retries had occurred when the request had actually aborted on attempt 1.
4. **Retry-After Inattention:**
   - HTTP 429 / 503 `Retry-After` response headers were discarded, and backoff was linear (`2.0 * attempt`) rather than exponential.

### Adversarial Reviewer Discoveries & Remediations (Round 1)
During adversarial review of the initial implementation, four additional defects were identified and fixed:
1. **UTF-8 Char Boundary Runtime Panic:** `&text[..500]` in `sanitize_diagnostic_string` panicked with `byte index 500 is not a char boundary` whenever an error or transcript excerpt exceeded 500 bytes and fell across multi-byte UTF-8 sequences (such as Hindi Devanagari or CJK characters). Remediated with `.is_char_boundary(boundary)` step-back truncation.
2. **Token Count False-Positive 500 Retry:** In `classify_error`, substring matching `lower.contains("500")` triggered on token counts (e.g. `"prompt 50000 exceeds maximum length"`) within HTTP 400 Bad Request messages, misclassifying permanent client errors as retryable server errors. Remediated with `contains_status_code` checking word boundaries around status digits and prioritizing 4xx client errors before 5xx checks.
3. **Unsanitized Secret Leak via `#[source]`:** Deriving `#[source]` on `ProviderError::Transport` caused `{:#}` cause-chain traversals to output raw `reqwest::Error::Display` containing un-sanitized URL query parameter keys (`?key=...`). Removed `#[source]` so `{:#}` renders the structured, fully sanitized cause chain in `sanitized_detail`.
4. **Exhaustive Provider Unmasking:** Completed `map_transport_error`, `map_http_error`, and `map_parse_error` wiring across Claude, Gemini, OpenAI, OpenRouter, Groq, and Ollama in `score_window_with_provider_raw` and `query_reze_provider_text_raw`, and upgraded `query_reze_provider_text_with_retry` to typed classification and exponential backoff.

### Adversarial Reviewer Discoveries & Remediations (Round 2)
During round 2 deep adversarial inspection and attack testing, five additional defects were uncovered and rectified:
1. **External Network Call in Unit Test (Breach of Test Isolation):** `test_query_reze_text_retry_fails_fast_on_permanent_error` directly called `query_reze_provider_text_with_retry("nvidia", "invalid_key", ...)`, dispatching a real HTTP request across the Internet to `https://integrate.api.nvidia.com/v1/chat/completions`. If offline, this triggered real sleeps and hung test execution. Remediated by decoupling the retry loop into `execute_with_retry_custom` / `query_reze_provider_text_with_retry_custom` and running the test 100% offline with a mock invoker and zero sleeps.
2. **False-Positive Secret Redaction on English Words with `sk-`:** `sanitize_diagnostic_string` matched `sk-` inside normal words (e.g., `"task-123"`, `"risk-assessment"`, `"flask-app"`), corrupting diagnostics to `"ta[REDACTED_API_KEY] 123"`. Remediated by enforcing a non-alphanumeric boundary check before `prefix` (`idx == 0 || !remaining.as_bytes()[idx - 1].is_ascii_alphanumeric()`).
3. **Incomplete HTTP 5xx Server Error Coverage (Anthropic 529 & Cloudflare 520–524):** `classify_http_status` matched only `500 | 502 | 503 | 504`, treating Anthropic HTTP 529 (Overloaded) and Cloudflare origin failure codes (520–524) as `PermanentOther` and failing fast without retrying. Remediated by matching `status.is_server_error() || code == 529`, and adding string fallback keywords for `"overloaded"` and `529`.
4. **Reqwest Error Cause-Chain Masking:** `map_transport_error` used `format!("{err:#}")`. In `reqwest` 0.12, `reqwest::Error` does not implement alternate `{:#}` cause-chain traversal; inner OS errors (`std::io::ErrorKind::ConnectionReset`, Windows socket error 10054 / WSAECONNRESET) remained unformatted. Remediated by recursively walking `err.source()` and joining all distinct causes into `raw_err_chain`.
5. **Incomplete Logging & Hardcoded Sleep Duplication in Secondary Retry Wrappers:** `score_window_with_provider_with_retry` and `query_reze_provider_text_with_retry` duplicated retry logic with silent failure paths and hardcoded `tokio::time::sleep`. Remediated by funneling all retry loops through `execute_with_retry_custom`, providing identical structured retry logging and exposing custom test hooks.

### Adversarial Reviewer Discoveries & Remediations (Round 3)
During round 3 deep adversarial inspection and attack testing, six additional defects and isolation leaks were uncovered and rectified:
1. **Outbound External Network Calls in Legacy Unit Tests:** `test_discover_candidates_reze_mode_selection_and_fallback`, `test_reze_scoring_fallback_to_deepseek_on_nvidia_failure`, and `test_reze_long_form_restriction_redirects_short_videos` invoked `discover_candidates_full_timeline` with dummy keys (`"dummy_key"`, `"dummy_nvidia_key"`). Because raw query functions lacked an offline test-key guard, live HTTP requests were dispatched across the Internet to `api.deepseek.com` and `integrate.api.nvidia.com`, leaking test traffic and threatening timeouts if offline. Remediated by adding offline dummy/mock key interceptors in `query_provider_prompt_raw`, `query_reze_provider_text_raw`, and `score_window_with_provider_raw`, returning typed HTTP 401 fail-fast errors with 0 network calls and 0 latency.
2. **Missing HTTP/2 Stream Reset (`RST_STREAM`) & Windows 10054 Inspection in `is_connection_reset_or_abort`:** When middleboxes, Envoy proxies, or servers send HTTP/2 `RST_STREAM` frames or Windows socket error 10054 (`WSAECONNRESET`) in non-IO error wrappers, `is_connection_reset_or_abort` failed to match them, falling through to `TransportErrorKind::Other => RetryClassification::PermanentOther` and failing fast without retrying. Remediated by adding `rst_stream`, `rst stream`, `stream reset`, `channel closed`, `10054`, `wsaconnreset`, `10053`, and `wsaconnaborted` matching.
3. **`map_transport_error` Missing Cause-Chain Timeouts & Connect Failures:** If top-level `reqwest::Error::is_timeout()` or `is_connect()` returned false while an underlying error in `.source()` was `io::ErrorKind::TimedOut` or `io::ErrorKind::ConnectionRefused`, the error was misclassified as `TransportErrorKind::Other`. Remediated by introducing recursive `is_timeout_error` and `is_connect_error` cause-chain helpers.
4. **Missing Groq API Key (`gsk_`) Redaction:** `sanitize_diagnostic_string` checked `["nvapi-", "sk-", "AIzaSy"]` but omitted Groq's official `gsk_` key prefix. Added `gsk_` to prevent Groq credential leaks in logs.
5. **False-Positive Mutation of "Bearer" Words & URL Query Parameters:** Step 2 mutated English words like `"torchbearer"` into `"torchBearer [REDACTED]"`, and Step 4 matched `"key="` inside non-secret parameters like `cache_key=` and `sort_key=`. Remediated with preceding non-alphanumeric/underscore boundary checks.
6. **Dropping Root Cause on All-Window Discovery Failures:** In `discover_candidates_timestamp_generation` and `discover_candidates_reze_scoring`, when all sliding windows failed, the returned `anyhow::Error` omitted the cause of window failures. Remediated by capturing and formatting `last_window_error` in the returned failure error.

---

## 2. Implemented Architecture & Solutions

### R1. Safe Error Cause-Chain Formatting & Unmasking
- Introduced typed error classifications in `autoshorts/src-tauri/src/llm.rs`:
  - `TransportErrorKind`: `Timeout`, `Connect`, `ConnectionReset`, `Other`.
  - `ProviderError`:
    - `Transport { provider, kind, sanitized_detail, source }`: captures structured classification and formats sanitized cause chain without leaking secrets.
    - `HttpStatus { provider, status, retry_after, sanitized_body }`: records exact `reqwest::StatusCode`, parsed `Retry-After` duration, and sanitized response body snippet.
    - `Parse { provider, sanitized_detail }`: response JSON extraction failure.
    - `Configuration { provider, sanitized_detail }`: client construction or configuration error.
- Strict diagnostic sanitization (`sanitize_diagnostic_string`):
  - Case-insensitive redaction of `Bearer <token>` to `Bearer [REDACTED]`.
  - Case-insensitive redaction of `authorization`, `x-api-key`, and `api-key` headers.
  - Query parameter redaction: `?key=...`, `&api_key=...`, `&apikey=...`, `&x-api-key=...` to `key=[REDACTED]`.
  - Redaction of known credential prefixes (`nvapi-...`, `sk-...`, `AIzaSy...`).
  - Exact redaction of caller-supplied `api_key` values.
  - Safe truncation of large response payloads or transcript echoes to <= 500 characters + `... [truncated]` respecting UTF-8 code point boundaries.

### R2. Robust Transport & HTTP Retry Classification
- Error classification engine (`classify_error`):
  - Inspects typed `ProviderError` downcasts, inner `reqwest::Error`, and `std::io::Error` in the source chain.
  - Identifies connection resets, broken pipes, and unexpected EOFs via typed `std::io::ErrorKind` inspection (`is_connection_reset_or_abort`).
  - Classifies into `RetryClassification`:
    - `RateLimit { retry_after }`: HTTP 429 (retryable).
    - `ServerError { status, retry_after }`: HTTP 500, 502, 503, 504 (retryable).
    - `TransientTransport { kind }`: timeout, connect, connection reset (retryable).
    - `PermanentHttp { status }`: HTTP 400, 401, 403, 422, and other 4xx (non-retryable, fails fast).
    - `PermanentOther`: parse / config / invalid payload errors (non-retryable, fails fast).
- Exponential backoff calculation (`compute_retry_backoff`):
  - Rate limits: base `2.0s * 2^(attempt - 1)` (attempt 1: 2s, attempt 2: 4s, attempt 3: 8s).
  - Server errors & transport: base `1.0s * 2^(attempt - 1)` (attempt 1: 1s, attempt 2: 2s, attempt 3: 4s).
  - `Retry-After` header parsing (`parse_retry_after_header`): handles both integer/float seconds (`"10"`, `"2.5"`) and RFC 2822 HTTP-Dates, clamped to `MAX_RETRY_AFTER_SECS = 60.0s` to prevent excessive application hold.
  - Capped at `MAX_BACKOFF_SECS = 60.0s`.

### R3. Accurate Failure Diagnostics & Logging
- Introduced `ProviderRetryError`:
  - Records `provider`, `attempts` executed, `max_retries`, `retried: bool` (`attempts > 1`), and `cause: anyhow::Error`.
  - Display formatting accurately distinguishes:
    - `"provider '...' request failed on initial attempt (no retries): <sanitized cause>"`
    - `"provider '...' request failed after X retries (Y attempts): <sanitized cause>"`
- Sliding window discovery reporting (`discover_candidates_timestamp_generation` & `discover_candidates_reze_scoring`):
  - Initial attempt failure log:
    `[Window X/4] Warning: Window [...] failed on initial attempt (no retries): {:#}. Continuing with remaining windows.`
  - Retry exhaustion log:
    `[Window X/4] Warning: Window [...] failed after X retries (Y attempts): {:#}. Continuing with remaining windows.`
  - In-flight retry logs:
    - Transient: `[Provider Retry] Request to '...' attempt X/Y failed with transient error: {:#}. Retrying in Z.Zs...`
    - Non-retryable: `[Provider Retry] Request to '...' failed on attempt X/Y with non-retryable error: {:#}. Failing fast without retry.`
    - Exhaustion: `[Provider Retry] Request to '...' exhausted all X retries (Y total attempts). Last error: {:#}`

### R4. Deterministic Offline Unit Test Coverage
Added 24 comprehensive offline unit tests in `autoshorts/src-tauri/src/llm.rs`:
1. `test_retry_classification_transport_kinds`: verifies timeout, connect, reset as transient retryable, and protocol builder errors as permanent.
2. `test_retry_classification_http_statuses`: verifies 429, 500, 502, 503, 504 as transient, and 400, 401, 403, 422, 404 as permanent fail-fast.
3. `test_exponential_backoff_calculations`: verifies exact exponential math (2s, 4s, 8s for rate limit; 1s, 2s, 4s for transport), Retry-After priority, and 60s bounds clamping.
4. `test_parse_retry_after_header_variants`: verifies integer, float, and RFC 2822 HTTP-Date parsing.
5. `test_sanitizer_redacts_tokens_and_secrets`: verifies redaction of Bearer tokens, query parameter keys, NVAPI keys, explicit secrets, and truncation of large bodies.
6. `test_mock_retry_permanent_error_fails_fast_zero_sleep`: verifies that permanent errors (401) abort on attempt 1 with 0 sleeps and 0 retries.
7. `test_mock_retry_transient_error_exhausts_retries_with_exponential_backoff`: verifies that transient timeouts retry up to `max_retries` with recorded [1.0s, 2.0s] backoff.
8. `test_mock_retry_recovers_after_transient_failure`: verifies successful recovery on attempt 3 after 429 and 503 transient failures.
9. `test_sliding_window_error_formatting_distinguishes_initial_vs_retry`: verifies formatting distinction between single-attempt and exhausted retry failures.
10. `test_source_chain_unmasking_reqwest_transport`: verifies that `{:#}` multi-cause chains unmask inner transport error details.
11. `test_classify_error_string_fallback_does_not_confuse_token_counts_with_500`: verifies word-boundary checking prevents token counts from triggering 500 retries on 400 Bad Request.
12. `test_sanitize_diagnostic_string_multibyte_utf8_does_not_panic`: verifies Hindi Devanagari multi-byte string truncation does not panic on char boundaries.
13. `test_sanitize_diagnostic_string_redacts_all_header_and_token_variants`: verifies x-api-key, JSON headers, and AIzaSy key prefix redactions.
14. `test_query_reze_text_retry_fails_fast_on_permanent_error`: verifies REZE text retry engine fails fast on 401 client error offline with mock invoker and zero sleeps.
15. `test_sanitize_diagnostic_string_does_not_redact_task_or_risk_words`: verifies non-alphanumeric boundary checking prevents normal English words like "task-123" and "risk-assessment" from being redacted, while redacting actual API keys.
16. `test_retry_classification_server_error_529_anthropic_overloaded`: verifies Anthropic HTTP 529 and overloaded responses are classified as retryable `ServerError`.
17. `test_parse_retry_after_http_date_rfc2822_and_utc`: verifies HTTP-Date parsing with RFC 2822 GMT, UTC fallback, and quoted strings.
18. `test_score_window_retry_fails_fast_on_permanent_error_offline`: verifies window scoring retry loop fails fast on 403 Forbidden with zero sleeps.
19. `test_sanitize_diagnostic_string_redacts_groq_gsk_keys`: verifies official Groq `gsk_` API key prefix redaction in diagnostics.
20. `test_sanitize_diagnostic_string_preserves_torchbearer_and_cache_key`: verifies boundary checking prevents mutation of English words like "torchbearer" and parameters like `cache_key=`.
21. `test_is_connection_reset_or_abort_detects_http2_rst_stream_and_windows_10054`: verifies HTTP/2 RST_STREAM frames, channel closed, and Windows socket error 10054 (WSAECONNRESET) are classified as retryable connection resets.
22. `test_is_timeout_and_connect_error_cause_chain_helpers`: verifies cause-chain recursion detects nested timeouts (WSAETIMEDOUT 10060) and connect failures (connection refused, WSAECONNREFUSED 10061, DNS errors).
23. `test_classify_error_string_fallback_detects_cloudflare_520_through_524`: verifies string fallback classifies Cloudflare origin error status codes 520–524 as retryable server errors.
24. `test_dummy_api_key_fails_fast_offline_without_network`: verifies dummy/mock test keys fail fast with typed HTTP 401 Unauthorized across all raw provider queries without making external network calls.

---

## 3. Invariants & Guardrails Compliance

- [x] **Uncommitted working-tree modifications:** Strictly preserved across `autoclip_adapter.py`, `packaging_render.py`, `publish_export.py`, `test_autoclip_adapter.py`, `lib.rs`, `scoring.rs`, `main.tsx`.
- [x] **Candidate prompts, parsing, ranking:** Candidate discovery prompt construction, JSON schema parsing, sliding window calculation, and ranking functions were completely untouched.
- [x] **AutoClip scoring backend authority:** `scoring.rs` and its authoritative scoring pipeline remain completely unmodified.
- [x] **120-second timeout:** Preserved at 120s for NVIDIA NIM. Concurrency semaphore preserved at `config.max_concurrency`.
- [x] **Network isolation:** 100% offline test execution. Zero billable external API calls made.
- [x] **Git safety:** Zero commits, zero pushes, zero staging, zero branch switching performed.

---

## 4. Test Verification Record

Command executed:
```bash
cargo test -p autoshorts --lib -j 2
```
Output:
```
test result: ok. 588 passed; 0 failed; 3 ignored; 0 measured; 0 filtered out; finished in 13.24s
```

Targeted test execution:
```bash
cargo test -p autoshorts --lib llm::tests:: -- --nocapture
# 106 passed; 0 failed; 0 ignored; finished in 0.55s
```

---

## 5. Future Tuning Parameters (For Subsequent Sprints)

1. **Streaming Candidate Generation (`stream: true`):**
   - For long-context reasoning models (such as Step-5 Preview), non-streaming requests hold TCP sockets idle for up to 120–240s while reasoning tokens generate. Implementing SSE/chunked streaming in `llm.rs` would provide continuous network keep-alive and eliminate ingress proxy idle timeouts.
2. **Dynamic Concurrency for Developer Tiers:**
   - On free/developer NIM tiers, concurrent in-flight limits often restrict accounts to 1 or 2 concurrent calls. Exposing a configurable `LLM_CONCURRENCY` environment variable defaulting to 1 for reasoning providers would prevent queue contention.
3. **Provider-Specific Timeouts:**
   - Exposing `LLM_REQUEST_TIMEOUT_SEC` to permit 180s–300s timeouts specifically for heavy 600B+ reasoning models.
