# Candidate Discovery Validation Report: Google Gemma 4 31B IT on NVIDIA NIM

**Report Date:** 2026-10-17  
**Branch:** `feature/autoclip-scoring-topn`  
**HEAD Commit:** `a171db603e4b5ba770fb774863ad8076593f3a88`  
**Target Video / Project:** "My thoughts on my 2023_24 season and the truth about my future. Talk with my friend Rio (PART 1) - UR · Cristiano (1080p, h264).mp4"  
**Project ID:** `4a4a45a7-2c0c-4f2b-a205-d6782e88d2e5`  
**Author:** Senior Rust Engineer, LLM Integration Engineer, & Independent Adversarial QA  

---

## Executive Summary & Verdict

### Final Verdict: `FAIL`

**Rationale:** The candidate-discovery substitution from `stepfun-ai/step-5-preview` to `google/gemma-4-31b-it` via the existing NVIDIA NIM integration was implemented cleanly and verified offline across 592 automated tests. However, during the real end-to-end execution on the complete 24.7-minute "My Thoughts" video, **all 4 sliding transcript windows failed due to request timeouts (120s limit)** across all 3 attempts (1 initial attempt + 2 exponential backoff retries per window, 12 HTTP requests total). The live candidate-discovery run returned **0 raw candidates**, produced **0 parsed candidates**, and retained **0 final candidates** after an elapsed execution time of **726.17 seconds (12.1 minutes)**.

While the underlying transport error-unmasking and retry-classification subsystem operated with 100% precision—accurately classifying each timeout as transient, enforcing backoff sleeps (1.0s, 2.0s), and terminating with clean retry exhaustion diagnostics without leaking API keys or transcript text—`google/gemma-4-31b-it` on NVIDIA NIM suffers from the exact same fatal timeout defect as `stepfun-ai/step-5-preview` under the existing 120-second non-streaming constraint for large transcript windows (~50k–72k characters).

---

## 1. Environment, Project Identity & Test Configuration

### Exact Target Identity
- **Project ID:** `4a4a45a7-2c0c-4f2b-a205-d6782e88d2e5` (resolved from SQLite DB `C:\Users\naksh\AppData\Roaming\com.autoshorts.desktop\autoshorts.sqlite`).
- **Source Path:** `D:\College\Autoshorts 11.0\My thoughts on my 2023_24 season and the truth about my future. Talk with my friend Rio (PART 1) - UR · Cristiano (1080p, h264).mp4`
- **Video Duration:** `1482.516s` (24.7 minutes).
- **Transcript Engine:** Deepgram Nova-3 (`1,011,784` bytes raw JSON, 2,897 normalized words across 289 segments).

### Infrastructure & Model Configuration
- **Model Identifier:** `google/gemma-4-31b-it`
- **Provider:** Existing NVIDIA NIM provider (`nvidia`)
- **API Endpoint:** `https://integrate.api.nvidia.com/v1/chat/completions`
- **Authentication:** `NVIDIA_API_KEY` (loaded securely from `.env` via `dotenvy`, prefix `nvapi-***`, length 69 chars).
- **HTTP Client Settings:**
  - Connect Timeout: 30s
  - Request Timeout: 120s (hard limit in `provider_client()`)
  - Concurrency Semaphore: 3 concurrent requests (`WindowDiscoveryConfig::default().max_concurrency`)
  - Retry Policy: Max 2 retries (3 total attempts per window) with exponential backoff (`compute_retry_backoff`)
  - Request Payload: Non-streaming (`stream: false`), temperature `0.15`, `max_tokens: 16384`

### Timeline Windowing Calculation
Under `WindowDiscoveryConfig::default()` for duration 1482.52s (<= 2700s medium video category):
- **Window Size:** `480.0s` (8.0 minutes)
- **Window Overlap:** `90.0s` (1.5 minutes)
- **Step Size:** `390.0s` (6.5 minutes)
- **Total Windows Generated:** 4 coverage windows:
  - Window 1: `[0.0s -> 480.0s]` (8.0 min, prompt length 67,797 chars)
  - Window 2: `[390.0s -> 870.0s]` (8.0 min, prompt length 70,105 chars)
  - Window 3: `[780.0s -> 1260.0s]` (8.0 min, prompt length 71,911 chars)
  - Window 4: `[1170.0s -> 1482.5s]` (5.2 min, prompt length 49,980 chars)

---

## 2. Production Source Modifications & Isolation Record

All modifications were strictly confined to candidate-discovery model-selection logic. No prompt templates, sliding window math, concurrency limits, retry rules, or scoring backend logic were altered.

### Files Modified

1. **`autoshorts/src-tauri/src/llm.rs`**:
   - `query_provider_prompt_raw`: Line 1644-1652 changed fallback from `"stepfun-ai/step-5-preview"` to `"google/gemma-4-31b-it"` and sanitized legacy `stepfun` model names.
   - `resolve_effective_model_name`: Line 4485-4491 changed fallback from `"stepfun-ai/step-5-preview"` to `"google/gemma-4-31b-it"` and filtered legacy `stepfun` models.
   - `test_resolve_effective_model_name_nvidia`: Protected with `lock_model_test_env()` and updated assertions to expect `"google/gemma-4-31b-it"`.
   - Added exhaustive Task 3 regression tests covering model selection, legacy override sanitization, endpoint URL verification, backend isolation, response parsing, unexpected error response structures, duration enforcement, and window bounds validation.
   - Added window bounds retention telemetry logging in `discover_candidates_timestamp_generation`.

2. **`autoshorts/src-tauri/src/lib.rs`**:
   - `generate_candidates_impl`: Restored explicit `provider` parameter precedence over `LLM_PROVIDER` env fallback.
   - `generate_candidates_impl`: Sanitized `stepfun` model prefix alongside `google/gemini`, `gemini`, and `deepseek` to resolve to `google/gemma-4-31b-it`.

3. **`autoshorts/src/main.tsx`**:
   - `nvidiaModel` state initialization: Line 295 defaults to `"google/gemma-4-31b-it"` and ignores stale `"stepfun-ai/step-5-preview"` in `localStorage`.
   - `targetModel` resolution: Lines 935 & 1053 substitute `"google/gemma-4-31b-it"` if `nvidiaModel` is empty or lingering as `"stepfun-ai/step-5-preview"`.
   - UI Select Dropdown: Line 3440 updated option label to `"NVIDIA NIM (Gemma 4 31B IT)"`.
   - UI Settings Input: Line 3565 updated placeholder to `"Optional (e.g. google/gemma-4-31b-it)"`.

4. **`.env` & `autoshorts/.env`**:
   - Line 8 updated from `NVIDIA_MODEL=stepfun-ai/step-5-preview` to `NVIDIA_MODEL=google/gemma-4-31b-it`.

5. **`autoshorts/src-tauri/examples/run_gemma4_discovery.rs`**:
   - Dedicated reproducible harness to invoke `autoshorts_lib::generate_candidates_impl` directly against the live database and production transcript.

### Verification of AutoClip Scoring Backend Isolation
The authoritative AutoClip scoring backend in `autoshorts/src-tauri/src/scoring.rs` was **completely untouched**:
- `DEFAULT_SCORER_MODEL`: remains `"nvidia/nemotron-3-ultra-550b-a55b"`
- `DEFAULT_SCORER_BACKUP_MODEL`: remains `"stepfun-ai/step-5-preview"`
- `DEFAULT_SCORER_BASE_URL`: remains `"https://integrate.api.nvidia.com/v1"`
- All 74 scoring and VLM unit tests in `scoring.rs` and `vlm_scoring.rs` passed with zero regressions.

---

## 3. Automated Test Verification Record

All tests were executed 100% offline with zero external network requests and zero billable API tokens:

| Test Suite | Command | Total Tests | Passed | Failed | Duration | Status |
|---|---|---:|---:|---:|---:|:---:|
| Task 3 Regression Suite | `cargo test -p autoshorts --lib llm::tests::test_task3_` | 4 | 4 | 0 | 0.00s | **PASS** |
| LLM Module Suite | `cargo test -p autoshorts --lib llm::tests::` | 110 | 110 | 0 | 0.43s | **PASS** |
| AutoClip Scoring Suite | `cargo test -p autoshorts --lib scoring::tests::` | 74 | 74 | 0 | 0.05s | **PASS** |
| Full Workspace Rust Lib | `cargo test -p autoshorts --lib -j 2` | 592 | 592 | 0 | 7.25s | **PASS** |
| Frontend TypeScript Check | `npx tsc --noEmit` | N/A | 0 errors | 0 | 4.12s | **PASS** |

### Test Assertions Verified
1. **Model Selection:** `resolve_effective_model_name("nvidia", None)` selects `"google/gemma-4-31b-it"`. Explicit parameter override, obsolete Step-5 model override sanitization, and `NVIDIA_MODEL` env override work as expected.
2. **Endpoint & Authentication:** NVIDIA NIM endpoint resolves to `https://integrate.api.nvidia.com/v1/chat/completions`. Dummy keys fail fast with typed 401 Unauthorized offline without network.
3. **Backend Isolation:** `scoring.rs` constants (`DEFAULT_SCORER_MODEL`, `DEFAULT_SCORER_BACKUP_MODEL`) and failover behavior are unchanged.
4. **Response Parsing:** Gemma 4 31B IT responses formatted with markdown fences and structured JSON parse into valid `CandidateDraft` objects.
5. **Malformed/Empty Defect Safety:** Empty candidate arrays return `Ok([])`, non-JSON text returns `Err`, unexpected API error objects return `Err`, non-array candidates return `Err`, and truncated responses safely trigger the candidate salvage parser.
6. **Bounds & Deduplication:** `validate_window_candidate_bounds` and `deduplicate_window_candidates` enforce timestamp and boundary constraints; duration filters reject candidates below the minimum duration threshold.

---

## 4. Window-by-Window Candidate Counts & Execution Telemetry

Execution Command:
```bash
cargo run --example run_gemma4_discovery
```

### Candidate Counts by Window

| Window | Time Range | Duration | Prompt Length | Model Request Attempts | Raw Candidates Returned | Parsed Candidates | Candidates Retained After Filters | Window Status |
|:---|:---|---:|---:|---:|---:|---:|---:|:---:|
| **Window 1** | `0.0s -> 480.0s` | 8.0 min | 67,797 chars | 3 attempts (1 initial + 2 retries) | 0 | 0 | 0 | **TIMEOUT EXHAUSTION** |
| **Window 2** | `390.0s -> 870.0s` | 8.0 min | 70,105 chars | 3 attempts (1 initial + 2 retries) | 0 | 0 | 0 | **TIMEOUT EXHAUSTION** |
| **Window 3** | `780.0s -> 1260.0s` | 8.0 min | 71,911 chars | 3 attempts (1 initial + 2 retries) | 0 | 0 | 0 | **TIMEOUT EXHAUSTION** |
| **Window 4** | `1170.0s -> 1482.5s` | 5.2 min | 49,980 chars | 3 attempts (1 initial + 2 retries) | 0 | 0 | 0 | **TIMEOUT EXHAUSTION** |

### Aggregate Summary
- **Transcript Windows Attempted:** 4
- **Transcript Windows Completed:** 0
- **Total HTTP Requests Executed:** 12 requests (3 attempts per window)
- **Total Raw Candidates Across Windows:** 0
- **Total Valid Candidates After Parsing & Filters:** 0
- **Total Candidates Remaining After Deduplication:** 0
- **Final Usable Candidates:** 0
- **Elapsed Time per Window:**
  - Windows 1, 2, 3 (concurrent batch 1): ~363.0 seconds (~120s per attempt × 3 attempts + 3s backoff)
  - Window 4 (batch 2): ~363.1 seconds (~120s per attempt × 3 attempts + 3s backoff)
- **Total Elapsed Execution Time:** **726.17 seconds (12.1 minutes)**
- **Application Database Persistence:** No records written (pipeline failed with error before candidate persistence, preserving pre-existing database contents).

---

## 5. Candidate Quality & Failure Mode Analysis

Because the API requests timed out across all attempts, no candidates were generated.

### Detailed Failure Mode Analysis

1. **Unbuffered Generation Latency vs. 120-Second Client Timeout:**
   - In non-streaming mode (`stream: false`), NVIDIA NIM does not transmit HTTP headers or tokens until the entire inference pass (or large chunk) is generated.
   - For 8-minute transcript windows containing ~17,000–18,000 prompt tokens (approx 67k–72k characters) plus request system instructions, Gemma 4 31B IT running on NVIDIA NIM cannot complete prefill and generate reasoning/candidate output within 120 seconds.
   - Client timeout fires at exactly 120,000ms:
     `calling NVIDIA NIM endpoint [timeout exceeded: error sending request for url (https://integrate.api.nvidia.com/v1/chat/completions): operation timed out]`

2. **Concurrency Semaphore Contention on Shared Developer Tier:**
   - The pipeline launches with concurrency `max_concurrency = 3`.
   - On the shared developer tier of NVIDIA NIM, simultaneous submission of 3 long-context (18k+ token) inference jobs causes the requests to queue behind each other on the server side.
   - Even when Window 4 was executed subsequently with concurrency 1, its 49,980-character prompt (~12.5k tokens) also timed out after 120s across all 3 attempts.

3. **Comparison with Step-5 Preview:**
   - `stepfun-ai/step-5-preview` failed with identical 120s timeout errors on all 4 windows.
   - `google/gemma-4-31b-it` also failed with identical 120s timeout errors on all 4 windows.
   - This proves that **model substitution alone does not fix the root cause**. The failure is architectural: attempting to process 8-minute transcripts in a single non-streaming HTTP call within 120 seconds on NVIDIA NIM.

---

## 6. Comparison with Baseline Results

### Baseline Record in SQLite DB (`4a4a45a7-2c0c-4f2b-a205-d6782e88d2e5`)
The application database contains 2 pre-existing candidate moments for this project from a previous run:

1. **Candidate 1:**
   - **Range:** `1300.99s -> 1373.76s` (Duration: 72.78s)
   - **Score:** 0.92 | **Rank:** 1 | **Structure:** Revelation
   - **Hook:** *"Soon I will do it 900, and after I will beat one one one thousand. I want to to reach 1,000 goals."*
   - **Payoff:** *"All the goals with video, and I will prove to the people after they prefer this player or this or this is the best. Don't care about that."*
   - **Transcript Grounding:** 100% exact alignment against Deepgram nova-3 words.

2. **Candidate 2:**
   - **Range:** `1395.64s -> 1441.02s` (Duration: 45.38s)
   - **Score:** 0.88 | **Rank:** 2 | **Structure:** Interviewer Question
   - **Hook:** *"But are you still competitive like that now every walk of your life?"*
   - **Payoff:** *"Even with my kids, compete. Even with the Jio, I always want to win. So I don't give nothing for free."*
   - **Transcript Grounding:** 100% exact alignment against Deepgram nova-3 words.

### Comparison Table

| Metric | Pre-Existing Baseline | Gemma 4 31B IT Run | Difference / Deficit |
|:---|:---|:---|:---|
| **Raw Candidates** | 2 | 0 | -2 (-100%) |
| **Retained Candidates** | 2 | 0 | -2 (-100%) |
| **Window Coverage** | 100% (Windows completed) | 0% (All 4 windows timed out) | Total window failure |
| **Transcript Grounding** | Exact word timestamps | None (No output) | Inoperable |
| **Total Run Duration** | ~35s | 726.17s (exhausted retries) | 20x latency before abort |
| **End-to-End Usability** | Usable candidates present | Zero usable candidates | Pipeline blocked |

---

## 7. Recommended Engineering Next Steps

To make candidate discovery operational on NVIDIA NIM for long-form videos:

1. **Implement Server-Sent Events (SSE) Streaming (`stream: true`):**
   - In `llm.rs`, send `"stream": true` to NVIDIA NIM.
   - Read the chunked SSE response stream. As tokens arrive, reset the read timeout watchdog. This keeps the TCP socket active, eliminates gateway/ingress idle timeouts, and allows generation to take up to 180s–300s safely.
2. **Reduce Window Duration for Long-Form NIM Inference:**
   - Reduce `medium_window_sec` from 480.0s (8 min) to 240.0s (4 min), with 45.0s overlap.
   - This cuts prompt tokens per window from ~18,000 to ~9,000 tokens, reducing prefill time and time-to-first-token by more than half.
3. **Serialize or Throttle Concurrency (`max_concurrency = 1` for NIM):**
   - Restricting concurrency to 1 when calling NVIDIA NIM prevents server-side queuing and GPU resource thrashing on free/developer tiers.
4. **Expose Configurable Request Timeout:**
   - Allow `LLM_REQUEST_TIMEOUT_SEC` to be set to 240s or 300s specifically for 30B+ models on cloud endpoints.
