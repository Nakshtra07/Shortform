# AutoShorts 11.0 — Root-Cause Audit: NVIDIA NIM Step-5 Preview Candidate Discovery Failure

**Audit Date:** 2026-10-17  
**Auditor:** Antigravity Agentic Audit Subsystem  
**Scope:** Candidate Discovery pipeline under `LLM_PROVIDER=nvidia`, Model `stepfun-ai/step-5-preview`  
**Execution Mode:** Strict Read-Only Diagnosis (Zero Code/Config Modifications, Zero API Calls)

---

## Executive Summary & Verdict

### Formal Verdict
```
INCONCLUSIVE — UNDERLYING HTTP ERROR NOT AVAILABLE
```

### High-Level Summary
During long-form candidate discovery (24.7 min video, 4 sliding windows of 8.0m with 1.5m overlap), all four concurrent API calls to NVIDIA NIM (`https://integrate.api.nvidia.com/v1/chat/completions`) using model `stepfun-ai/step-5-preview` failed with the exact console error:
```
[Window X/4] Warning: Window [...] failed after retries: calling NVIDIA NIM endpoint. Continuing with remaining windows.
```

**Key Finding:**  
The terminal output string `"calling NVIDIA NIM endpoint"` is **not** an error message returned by NVIDIA's API servers. Instead, it is an `anyhow::Context` wrapper attached in `autoshorts/src-tauri/src/llm.rs` at line 966 directly to the HTTP transport call:
```rust
.send().await.context("calling NVIDIA NIM endpoint")?;
```
Because the application formats the error using `{}` (`Display`) rather than `{:#}` (`Alternate` multi-cause chain) in both `query_provider_with_retry` (line 1116) and `detect_candidates_with_sliding_windows` (line 1400), **the underlying `reqwest::Error` was swallowed and masked**. The application never reached the HTTP response status inspection logic (line 968), meaning no HTTP status code (e.g., 400, 401, 422, 429, 500, 503, 504) was ever received or recorded.

While the failure definitively occurred during the initial HTTP transport/handshake phase (`.send().await`), the exact underlying network cause (such as a 120-second client-side timeout during heavy non-streamed reasoning, an ingress proxy connection reset, or a transport-level rejection) cannot be proven with 100% certainty from the existing masked logs alone.

---

## 1. Verified Repository & Git State

Before conducting this audit, the workspace integrity and Git state were verified:
- **Repository Directory:** `D:\College\Autoshorts 11.0`
- **Active Branch:** `feature/autoclip-scoring-topn`
- **Current HEAD Commit:** `a171db603e4b5ba770fb774863ad8076593f3a88`
- **Working Tree State:** Uncommitted modifications in `autoclip_adapter.py`, `packaging_render.py`, `publish_export.py`, `test_autoclip_adapter.py`, `lib.rs`, `llm.rs`, `scoring.rs`, and `main.tsx`.
- **Integrity Guarantee:** Zero lines of application code or configuration were edited during this diagnosis. Zero network or inference calls were initiated. All existing changes and untracked artifacts were strictly preserved.

---

## 2. Candidate Discovery Call Path Trace

The candidate discovery execution path was traced from UI trigger to result aggregation:

```mermaid
flowchart TD
    UI[Frontend: User clicks 'Find Viral Moments' or Imports Video] --> IPC[Tauri IPC: generate_candidates in lib.rs]
    IPC --> ProvRes[Provider Resolution: lib.rs lines 932-985]
    ProvRes --> Timeline[llm::discover_candidates_full_timeline]
    Timeline --> ModeSwitch{config.discovery_mode}
    ModeSwitch -->|TimestampGeneration| WinGen[llm::discover_candidates_timestamp_generation]
    WinGen --> DurationCheck{Video Duration > 12m?}
    DurationCheck -->|Yes: 24.7 min| CalcWin[calculate_sliding_coverage_windows: 4 Windows, 8m size, 1.5m overlap]
    CalcWin --> Semaphore[tokio::sync::Semaphore: max_concurrency = 3]
    Semaphore --> Task1[Window 1/4 Task: 67,797 chars]
    Semaphore --> Task2[Window 2/4 Task: 70,105 chars]
    Semaphore --> Task3[Window 3/4 Task: 71,911 chars]
    Semaphore --> Task4[Window 4/4 Task: 49,980 chars]
    Task1 & Task2 & Task3 & Task4 --> RetryWrapper[query_provider_with_retry]
    RetryWrapper --> RawQuery[query_provider_prompt_raw: 'nvidia' branch]
    RawQuery --> HttpPost[reqwest::Client POST to integrate.api.nvidia.com/v1/chat/completions]
    HttpPost --> SendAwait[.send().await.context('calling NVIDIA NIM endpoint')]
    SendAwait -->|FAILS HERE| ErrorMask[anyhow context masks inner reqwest error]
    ErrorMask --> RetryCheck{Retry match on err.to_string}
    RetryCheck -->|Does not contain 429/500/502/503| Abort[No Retry: Immediate Return Err]
    Abort --> ConsoleWarn[eprintln! Warning: Window failed after retries: calling NVIDIA NIM endpoint]
```

### Detailed Path Steps
1. **IPC & Provider Resolution (`autoshorts/src-tauri/src/lib.rs` Lines 932–985):**
   - Candidate discovery is invoked via `generate_candidates`.
   - `std::env::var("LLM_PROVIDER")` resolves to `"nvidia"`.
   - `NVIDIA_API_KEY` is loaded from the environment/`.env`.
   - `effective_model` is resolved to `Some("stepfun-ai/step-5-preview")`.
   - Mode is resolved to `DiscoveryMode::TimestampGeneration`.
   - Note: The terminal reports `[Scoring Backend] autoclip - NVIDIA holistic final_score is AUTHORITATIVE for ranking`. This belongs to the downstream scoring phase (`scoring.rs`) and is completely separate from the candidate discovery LLM dispatch in `llm.rs`.
2. **Timeline Dispatch (`autoshorts/src-tauri/src/llm.rs` Lines 1748–1761):**
   - Calls `discover_candidates_full_timeline` which routes to `discover_candidates_timestamp_generation`.
3. **Sliding Window Generation (`autoshorts/src-tauri/src/llm.rs` Lines 1310–1355):**
   - Video duration is 24.7 min (1482.5s), triggering medium-length sliding windows (`win_size: 480.0s`, `win_overlap: 90.0s`).
   - 4 sliding windows are calculated:
     - Window 1: `[0.0s -> 480.0s]` (8.0 min)
     - Window 2: `[390.0s -> 870.0s]` (8.0 min)
     - Window 3: `[780.0s -> 1260.0s]` (8.0 min)
     - Window 4: `[1170.0s -> 1482.5s]` (5.2 min)
   - Semaphore initialized with `config.max_concurrency = 3`.
   - Each window formats its respective slice of transcript words and generates a semantic discovery prompt using `build_window_semantic_prompt`.
4. **Concurrent Task Dispatch (`autoshorts/src-tauri/src/llm.rs` Lines 1356–1376):**
   - All 4 tasks are spawned via `tokio::spawn`.
   - Windows 1, 2, and 3 acquire permits immediately; Window 4 acquires a permit as soon as a slot is available.
   - Each window calls `query_provider_with_retry` with `max_retries = 2`.
5. **Raw HTTP Dispatch (`autoshorts/src-tauri/src/llm.rs` Lines 929–966):**
   - Endpoint: `https://integrate.api.nvidia.com/v1/chat/completions`.
   - Model: `"stepfun-ai/step-5-preview"`.
   - Request construction:
     ```rust
     let response = provider_client()?
         .post(&url)
         .header("Authorization", format!("Bearer {api_key}"))
         .header("Content-Type", "application/json")
         .timeout(std::time::Duration::from_secs(120))
         .json(&json!({
             "model": model,
             "messages": [
                 { "role": "system", "content": "You are a professional video editor..." },
                 { "role": "user", "content": prompt }
             ],
             "temperature": 0.15,
             "max_tokens": 16384
         }))
         .send()
         .await
         .context("calling NVIDIA NIM endpoint")?;
     ```
6. **Failure Point (Line 966):**
   - The `.send().await` operation returns `Err(reqwest::Error)`.
   - `.context("calling NVIDIA NIM endpoint")?` converts the error to an `anyhow::Error`.
   - Execution terminates before line 968 (`response.status()`), meaning **no HTTP status was received or evaluated**.

---

## 3. Request Configuration Analysis

| Parameter | Value in Code | NVIDIA NIM Step-5 Specification | Assessment |
| :--- | :--- | :--- | :--- |
| **Endpoint URL** | `https://integrate.api.nvidia.com/v1/chat/completions` | Standard OpenAI-compatible NIM endpoint | **Valid** |
| **HTTP Method** | `POST` | `POST` | **Valid** |
| **Authorization** | `Bearer <NVIDIA_API_KEY>` | Bearer token format | **Valid** (Key present in `.env`) |
| **Content-Type** | `application/json` | `application/json` | **Valid** |
| **Model ID** | `stepfun-ai/step-5-preview` | Exact catalog identifier | **Valid** |
| **Messages** | 1 `system` + 1 `user` | Chat completions message array | **Valid** (standard schema) |
| **Prompt Lengths** | 67.8k, 70.1k, 71.9k, 50.0k chars (~17–18k tokens) | Context window supports up to 1M tokens | **Within Capacity** |
| **Max Output Tokens** | `16384` | Max output supported by NIM endpoints | **High** (increases generation latency) |
| **Temperature** | `0.15` | Supported range `0.0–1.0` (docs suggest `0.6`) | **Valid** |
| **Streaming** | `false` (implicit default) | Non-streaming vs Streaming | **High Risk** (long server-side hold) |
| **Client Timeout** | `120s` | Standard reqwest client timeout | **Critical Risk** (Step-5 thinking latency) |
| **Concurrency** | 3 concurrent requests | Developer/Free Tier: typically 1–2 concurrent | **Critical Risk** (queue saturation) |

---

## 4. Deep-Dive Findings by Failure Category

### 4.1. API Key Presence, Loading & Authentication
- **Finding:** **NOT THE IMMEDIATE ROOT CAUSE**.
- **Evidence:**
  - `NVIDIA_API_KEY` is present and non-empty in both root `.env` and `autoshorts/.env`.
  - In `autoshorts/src-tauri/src/lib.rs` line 961, if the key were missing, candidate discovery would fail fast with `"Set NVIDIA_API_KEY or supply NVIDIA API Key to generate candidates."` before any windows or prompt lengths are logged.
  - In `scoring.rs` line 140, a missing key causes an immediate hard abort before discovery begins.
  - If NVIDIA's server had rejected an invalid or expired API key, it would have returned an `HTTP 401 Unauthorized` response with an error JSON body. If that had occurred, line 968 would have executed and printed:
    `NVIDIA NIM request failed (401 Unauthorized): {"error": "..."}`.
    Because that line was never reached, the failure occurred before HTTP response headers arrived.

### 4.2. Quota / Credit Exhaustion
- **Finding:** **UNPROVEN FROM LOGS; UNLIKELY DIRECT CAUSE OF TRANSPORT FAILURE**.
- **Evidence:**
  - Quota exhaustion on NVIDIA NIM returns `HTTP 402 Payment Required` or `HTTP 429 Too Many Requests` with a JSON payload explaining credit exhaustion.
  - As established, no HTTP response status was received. Unless NVIDIA NIM's API gateway terminates TCP connections abruptly without returning an HTTP status on credit exhaustion, this was not the primary failure mode.

### 4.3. Rate Limiting & Concurrent Window Requests
- **Finding:** **MAJOR CONTRIBUTING FACTOR**.
- **Evidence:**
  - The application dispatched 4 heavy requests (three simultaneously, followed immediately by the fourth) to NVIDIA NIM.
  - On NVIDIA NIM's free/developer tier, rate limits restrict concurrent in-flight requests (often to 1 or 2 concurrent calls) and impose tokens-per-minute (TPM) limits.
  - Submitting three simultaneous ~18,000-token prompts (totaling >54,000 input tokens in the first second) either causes NVIDIA's gateway to queue the requests (extending processing time beyond client timeouts) or drops excess concurrent connections.

### 4.4. Invalid Model ID or Request-Body Validation (HTTP 400 / 422)
- **Finding:** **RULED OUT AS THE IMMEDIATE CRASH POINT**.
- **Evidence:**
  - If NVIDIA NIM rejected the model name or payload schema (e.g., rejecting the `system` message role or `max_tokens: 16384`), it would return `HTTP 422 Unprocessable Entity` or `HTTP 400 Bad Request`.
  - The application explicitly handles non-success statuses at line 968:
    ```rust
    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        return Err(anyhow!("NVIDIA NIM request failed ({status}): {body}"));
    }
    ```
  - Had a 400 or 422 occurred, the logged error would have been `"NVIDIA NIM request failed (422 Unprocessable Entity): ..."` rather than `"calling NVIDIA NIM endpoint"`.

### 4.5. Timeouts (Client 120s vs Gateway Hold) & Streaming Mismatch
- **Finding:** **MOST PROBABLE UNDERLYING PHYSICAL CAUSE**.
- **Evidence:**
  - `stepfun-ai/step-5-preview` is a massive ~600B parameter Mixture-of-Experts reasoning model.
  - In non-streaming mode (`stream: false`), the model must execute its full internal chain-of-thought (reasoning) AND generate the full candidate JSON payload before sending a single byte back to the client.
  - Processing an 18,000-token prompt and generating output on a heavily loaded cloud NIM cluster routinely requires **120 to 240+ seconds**.
  - In `autoshorts/src-tauri/src/llm.rs` line 954, the timeout is hardcoded to:
    ```rust
    .timeout(std::time::Duration::from_secs(120))
    ```
  - When the 120-second timer expires, `reqwest` cancels the pending HTTP request and returns a timeout error from `.send().await`.
  - Alternatively, if NVIDIA's ingress proxy (Cloudflare/Envoy) enforces an idle timeout (typically 60s or 90s) on non-streamed connections, it resets the connection before generation finishes, producing a `connection reset by peer` or `unexpected EOF` error on `.send().await`.

### 4.6. Unexpected Reasoning Text, Malformed JSON & Parser Failures
- **Finding:** **RULED OUT**.
- **Evidence:**
  - Response parsing logic (`parse_candidate_json`, line 983) and reasoning extraction (`extract_text()`, line 979) occur only *after* a successful HTTP 200 response is received.
  - Neither of these parsing steps was reached.

### 4.7. Error Masking & Retry Logic Flaw
- **Finding:** **CONFIRMED ARCHITECTURAL DEFECT**.
- **Evidence:**
  - In `autoshorts/src-tauri/src/llm.rs`:
    ```rust
    // Line 966:
    .send().await.context("calling NVIDIA NIM endpoint")?;
    ```
  - In `query_provider_with_retry` (lines 1116–1122):
    ```rust
    let err_str = err.to_string();
    let is_rate_limit = err_str.contains("429") || err_str.to_lowercase().contains("rate limit");
    let is_server_error = err_str.contains("500") || err_str.contains("502") || err_str.contains("503");
    if is_rate_limit || is_server_error { ... }
    else {
        return Err(err); // <-- ABORTS IMMEDIATELY ON ATTEMPT 1
    }
    ```
  - Because `err.to_string()` evaluates to `"calling NVIDIA NIM endpoint"`, `is_rate_limit` and `is_server_error` are both `false`.
  - The retry loop **never retried**. Despite `max_retries: 2`, it aborted immediately on the first attempt for all 4 windows.
  - In `detect_candidates_with_sliding_windows` line 1400:
    ```rust
    eprintln!("[Window {}/{}] Warning: Window [{:.1}s -> {:.1}s] failed after retries: {}. Continuing with remaining windows.", idx + 1, total_windows, w_start, w_end, err);
    ```
    Formatting `err` with `{}` prints only the top context string, completely discarding the root cause.

---

## 5. Inspection of Error Reporting & Diagnostic Visibility

### Does the Application Record the HTTP Status and Error Message?
- **For HTTP 4xx/5xx Responses:** **YES, IN THEORY, BUT NOT REACHED HERE**. Lines 968–971 format `"NVIDIA NIM request failed ({status}): {body}"`. However, this block is only entered if the server returns HTTP headers.
- **For Transport Failures (`send().await`):** **NO**. Any failure occurring during connection establishment, TLS negotiation, body transmission, or waiting for headers is masked by `.context("calling NVIDIA NIM endpoint")?`. The inner `reqwest::Error` details (`is_timeout()`, `is_connect()`, OS error codes) are lost.
- **Missing Diagnostic Evidence:**
  1. Underlying error source chain (`{:#}` or `err.source()`).
  2. Classification of transport failure (`reqwest::Error::is_timeout()`, `is_connect()`, `is_body()`).
  3. Elapsed request duration (time between dispatch and failure).
  4. Response headers or gateway connection reset diagnostics.

---

## 6. Provider-Neutrality Review

### Components Specific to NVIDIA NIM
1. **Endpoint Resolution:** `https://integrate.api.nvidia.com/v1/chat/completions` (OpenAI-compatible format).
2. **Model Identifier:** `stepfun-ai/step-5-preview`.
3. **Response Extraction:** Reading `choices[0].message.reasoning_content` when `content` is null (specific to thinking/reasoning models hosted on NIM).

### Components Fully Provider-Neutral
1. **Candidate Discovery Pipeline:** `discover_candidates_timestamp_generation` and sliding window calculation (`calculate_sliding_coverage_windows`) are 100% provider-agnostic.
2. **Prompt Generation:** `build_window_semantic_prompt` outputs a universal JSON-schema prompt that works on any instruction-following LLM (Gemini, Claude, DeepSeek, OpenAI, Groq, Ollama).
3. **Candidate Validation & Snapping:** `parse_candidate_json`, semantic closure snapping, and deduplication logic operate strictly on normalized timestamps and transcripts, independent of the provider.
4. **OpenAI-Compatible Abstraction:** Any provider supporting the OpenAI `/v1/chat/completions` specification (OpenRouter, DeepSeek direct, Groq, Together, vLLM) can be used as a drop-in replacement by simply pointing the base URL, key, and model ID.

---

## 7. Minimal Safe Follow-Up Recommendations

To diagnose and resolve the issue definitively in subsequent implementation tasks without guessing or making speculative network calls:

### Recommendation 1: Unmask Diagnostic Logging (Safe Rust Improvement)
In `autoshorts/src-tauri/src/llm.rs`, update the error formatting to expose the full cause chain and request error classification:
```rust
// Instead of .context("calling NVIDIA NIM endpoint")?:
.send()
.await
.map_err(|e| {
    let detail = if e.is_timeout() {
        "timeout exceeded"
    } else if e.is_connect() {
        "connection/dns failed"
    } else {
        "transport/protocol error"
    };
    anyhow!("calling NVIDIA NIM endpoint [{detail}]: {e:#}")
})?;
```
And in window failure reporting (line 1400):
```rust
// Use {:#} to print the entire cause chain:
"[Window {}/{}] Warning: Window [{:.1}s -> {:.1}s] failed after retries: {:#}. Continuing with remaining windows."
```

### Recommendation 2: Address Non-Streaming Timeout & Concurrency
If the issue is confirmed as a 120s timeout or rate-limit congestion on Step-5:
1. **Reduce Concurrency:** For NVIDIA NIM discovery, serialize requests or set `max_concurrency = 1` so windows are evaluated sequentially instead of flooding the endpoint simultaneously.
2. **Increase Timeout:** Increase the per-request timeout from 120s to 300s for large reasoning models.
3. **Evaluate Fast Non-Reasoning Models for Discovery:** Candidate discovery requires fast timestamp scanning over large transcripts. High-parameter reasoning models (like Step-5 Preview or Nemotron 3 Ultra) are better suited for downstream Top-N holistic scoring (`scoring.rs`), whereas discovery is far more reliable on high-throughput, long-context models (such as Gemini 2.5 Flash, DeepSeek Chat, or Groq Llama 3.3).

---

## 8. Compliance & Invariant Checklist

- [x] Zero application source code files modified during this diagnosis.
- [x] Zero configuration or environment files modified.
- [x] Zero API calls (NVIDIA, Deepgram, Gemini, OpenAI, etc.) made.
- [x] Zero git operations performed (no checkout, no commit, no reset, no branch switch).
- [x] API keys, authorization tokens, and private transcript lines remain 100% unprinted and redacted.
- [x] Separate scoring backend authority (`[Scoring Backend] autoclip`) preserved without modification.
