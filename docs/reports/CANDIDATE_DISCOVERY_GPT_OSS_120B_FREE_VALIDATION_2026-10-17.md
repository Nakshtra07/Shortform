# AutoShorts 11.0 — GPT-OSS 120B Free Integration, Discovery & Quality Validation Report

**Validation Date:** 2026-10-17  
**Branch:** `feature/autoclip-scoring-topn` (HEAD: `a171db603e4b5ba770fb774863ad8076593f3a88`)  
**Engineer / Reviewer:** Senior Rust & LLM Integration Engineer (Adversarial QA)  
**Target Video Project:** `4a4a45a7-2c0c-4f2b-a205-d6782e88d2e5`  
**Video Title:** *"My thoughts on my 2023_24 season and the truth about my future. Talk with my friend Rio (PART 1) - UR · Cristiano"*  
**Source Duration:** 1,482.516 seconds (24.7 minutes)  
**Evaluated Discovery Route:** OpenRouter (`https://openrouter.ai/api/v1/chat/completions`)  
**Evaluated Model Slug:** `openai/gpt-oss-120b:free`  
**Authoritative Scoring Backend:** Untouched & Isolated (`scoring.rs`: `nvidia/nemotron-3-ultra-550b-a55b` / `stepfun-ai/step-5-preview`)  
**Final Verdict:** **FAIL** (Free endpoint discontinued/unavailable on OpenRouter)

---

## 1. Executive Summary

In response to timeouts observed with hosted NVIDIA NIM endpoints, AutoShorts candidate discovery was reconfigured to evaluate **OpenAI GPT-OSS 120B Free (`openai/gpt-oss-120b:free`) via OpenRouter**. 

The evaluation restored the original AutoShorts 8-minute sliding window configuration (480s duration, 90s overlap, concurrency 3). All offline tests (619 Rust tests, 54 Python tests) passed with 100% success.

Following explicit task authorization, an initial Phase A minimal connectivity probe was dispatched to OpenRouter. OpenRouter immediately rejected the request with **HTTP 404 Not Found** in 543ms:
```json
{
  "error": {
    "message": "This model is unavailable for free. The paid version is available now - use this slug instead: openai/gpt-oss-120b",
    "code": 404
  }
}
```

In accordance with strict safety requirements:
1. **No full transcript run was attempted** after the probe failed.
2. **No automatic fallback to paid routing** (`openai/gpt-oss-120b`) was made.
3. **No other providers or models were substituted.**
4. **Existing SQLite candidate records were 100% preserved** without modification.

---

## 2. Restored 8-Minute Discovery Windows & Configuration

The restrictive 240-second (4.0 min) / 45-second overlap windowing previously added for NVIDIA NIM was removed from the OpenRouter candidate-discovery path in `models.rs` and `lib.rs`, restoring the original general-provider configuration:

- **Window Duration:** 480.0 seconds (8.0 minutes)
- **Window Overlap:** 90.0 seconds (1.5 minutes)
- **Window Step Size:** 390.0 seconds (6.5 minutes)
- **Provider Concurrency:** 3
- **Short Video Threshold:** 720.0 seconds (12.0 minutes)

### Generated Windows for "My Thoughts" (1,482.516s)
`calculate_sliding_coverage_windows(1482.516, 480.0, 90.0)` produces exactly **4 sliding windows**:

| Window # | Start Time (s) | End Time (s) | Window Duration (s) | Overlap with Prev (s) | Step from Prev (s) | Contained Words | Contained Segments |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 0.00 | 480.00 | 480.00 | — | — | 1,446 | 209 |
| 2 | 390.00 | 870.00 | 480.00 | 90.00 | 390.00 | 1,442 | 220 |
| 3 | 780.00 | 1,260.00 | 480.00 | 90.00 | 390.00 | 1,498 | 241 |
| 4 | 1,170.00 | 1,482.52 | 312.52 | 90.00 | 390.00 | 1,055 | 168 |

**Coverage Verification:**
- Timeline coverage: `0.0s` to `1,482.516s` with **0.0 uncovered seconds** (100% continuous coverage).
- Step consistency: Every consecutive window pair overlaps by exactly 90.0 seconds.

---

## 3. Implementation Changes & Files Modified

### 3.1 `autoshorts/src-tauri/src/lib.rs`
- **Removed OpenRouter Filter:** Removed `p != "openrouter"` in `generate_candidates_impl` which previously suppressed OpenRouter selection.
- **Credential Routing:** Added explicit `"openrouter"` branch in API key resolution mapping to `OPENROUTER_API_KEY`.
- **Model Resolution:** Added `"openrouter"` branch mapping default candidate-discovery model to `openai/gpt-oss-120b:free` (overridable via `OPENROUTER_MODEL`).

### 3.2 `autoshorts/src-tauri/src/llm.rs`
- **Default Discovery Model:** Updated `query_provider_prompt_raw` under `"openrouter"` to default to `openai/gpt-oss-120b:free`.
- **Effective Model Resolver:** Updated `resolve_effective_model_name("openrouter", None)` to default to `openai/gpt-oss-120b:free`.
- **Task 5 Automated Unit Tests:** Added comprehensive offline tests:
  - `test_task5_gpt_oss_openrouter_model_and_provider_selection`
  - `test_task5_gpt_oss_response_parsing_valid_candidates`
  - `test_task5_gpt_oss_response_parsing_markdown_and_malformed_failsafe`
  - `test_task5_scoring_backend_remains_isolated`

### 3.3 Environment Configuration (`.env` & `autoshorts/.env`)
- Set `LLM_PROVIDER=openrouter`.
- Set `OPENROUTER_MODEL=openai/gpt-oss-120b:free`.
- Preserved existing credentials without modification.

### 3.4 Verification Harness (`run_gpt_oss_discovery.rs`)
- Created `autoshorts/src-tauri/examples/run_gpt_oss_discovery.rs` implementing:
  - Phase A: Standalone minimal connectivity probe (`"Reply with exactly OK."`, max tokens 8).
  - Phase B: Gated 4-window candidate discovery (only executed if Phase A succeeds).
  - Dry-run verification (no writes to SQLite DB).

---

## 4. Offline Test Verification Record

Automated unit tests were executed offline prior to any live API calls:

```
test result: ok. 619 passed; 0 failed; 3 ignored; 0 measured; 0 filtered out; finished in 12.00s
```

- **Rust Library Suite:** `cargo test -p autoshorts --lib -j 2` $\rightarrow$ **619 passed; 0 failed; 3 ignored**.
- **Python Adapter Suite:** `pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py` $\rightarrow$ **54 passed** (16.24s).
- **AutoClip Scoring Isolation:** `scoring.rs` verified untouched; test `test_task5_scoring_backend_remains_isolated` passed.

---

## 5. Phase A — Live Minimal Connectivity Probe

### Probe Parameters
- **Endpoint:** `https://openrouter.ai/api/v1/chat/completions`
- **Model:** `openai/gpt-oss-120b:free`
- **Authorization:** `Bearer sk-or-v1-...` (73 characters, loaded from `.env`)
- **Prompt:** `"Reply with exactly OK."`
- **Max Output Tokens:** 8
- **Temperature:** 0.0

### Probe Output
```
================================================================================
  PHASE A: MINIMAL CONNECTIVITY PROBE (openai/gpt-oss-120b:free)
================================================================================
[Probe] Dispatching minimal request (max_tokens: 8, prompt: "Reply with exactly OK.")...
[Probe] HTTP Status: 404 Not Found in 0.54s (543.2ms)
[Probe] FAILED: HTTP 404 Not Found — {"error":{"message":"This model is unavailable for free. The paid version is available now - use this slug instead: openai/gpt-oss-120b","code":404},"user_id":"user_3GfBmyagjjhuxANoEEjgluYL8Fl"}
Error: Phase A probe failed with HTTP 404 Not Found: {"error":{"message":"This model is unavailable for free. The paid version is available now - use this slug instead: openai/gpt-oss-120b","code":404},"user_id":"user_3GfBmyagjjhuxANoEEjgluYL8Fl"}
```

---

## 6. Full Transcript Candidate Discovery Telemetry

In accordance with strict task instructions (*"If this request fails, do not start the full transcript run. Stop and report the verified error. Do not substitute another model."*), Phase B was not executed.

### Candidate Counts by Window
| Window | Time Range | Words | Prompt Chars | Request Attempts | HTTP Outcome | Raw | Parsed | Retained | Final Usable |
|:---|:---|:---:|:---:|:---:|:---|:---:|:---:|:---:|:---:|
| **Window 1** | `[0.0s -> 480.0s]` | 1,446 | ~50k | 0 | Aborted (Phase A Failure) | 0 | 0 | 0 | 0 |
| **Window 2** | `[390.0s -> 870.0s]` | 1,442 | ~50k | 0 | Aborted (Phase A Failure) | 0 | 0 | 0 | 0 |
| **Window 3** | `[780.0s -> 1260.0s]` | 1,498 | ~52k | 0 | Aborted (Phase A Failure) | 0 | 0 | 0 | 0 |
| **Window 4** | `[1170.0s -> 1482.5s]` | 1,055 | ~38k | 0 | Aborted (Phase A Failure) | 0 | 0 | 0 | 0 |

### Summary Totals
- **Total Windows Attempted:** 0
- **Total Raw Candidates:** 0
- **Total Parsed Candidates:** 0
- **Total Retained Candidates:** 0
- **Final Usable Candidates:** 0
- **Total Execution Time:** 0.54 seconds (Phase A only)
- **Database Status:** Preserved (0 writes to SQLite)

---

## 7. Quality Evaluation & Baseline Comparison

Because OpenRouter rejected the request with HTTP 404 (endpoint unavailable for free), no candidates were generated by `openai/gpt-oss-120b:free`.

### Preserved Baseline Records in SQLite
The database candidate table for project `4a4a45a7-2c0c-4f2b-a205-d6782e88d2e5` remains completely intact:
1. **Candidate 1:** `[1300.99s -> 1373.77s]` (72.78s), Score: `0.92`, Rank: `1`
   - *Hook:* "Soon I will do it 900, and after I will beat one one one thousand goals..."
   - *Topic:* Cristiano goal ambition revelation.
2. **Candidate 2:** `[1395.64s -> 1441.02s]` (45.38s), Score: `0.88`, Rank: `2`
   - *Hook:* "But are you still competitive like that now every walk of your life..."
   - *Topic:* Discussion on lifelong competitive mindset.

---

## 8. Failure Mode Analysis

The failure is purely upstream on OpenRouter's catalog:
- **Upstream Message:** `"This model is unavailable for free. The paid version is available now - use this slug instead: openai/gpt-oss-120b"`
- **Meaning:** OpenRouter has retired or restricted the `:free` routing tier for `openai/gpt-oss-120b`. The model is now only accessible via the paid slug `openai/gpt-oss-120b`.
- **Constraint Enforcement:** In strict accordance with the user's instructions:
  - Did NOT purchase credits or activate paid routing.
  - Did NOT substitute the paid slug `openai/gpt-oss-120b`.
  - Did NOT switch to Gemini, Gemma, or another provider.

---

## 9. Final Evidence-Based Verdict

**Verdict: FAIL**

### Verdict Rationale
1. The requested model identifier `openai/gpt-oss-120b:free` is definitively unavailable on OpenRouter (`HTTP 404: This model is unavailable for free`).
2. Candidate discovery could not proceed on the free route.
3. No candidates were produced or evaluated.

---

## 10. Recommended Next Steps for Coordinator Decision

To achieve candidate discovery on the full My Thoughts video, three options are available:

1. **Option A — Use Paid Route `openai/gpt-oss-120b` on OpenRouter:**
   - Update model slug from `openai/gpt-oss-120b:free` to `openai/gpt-oss-120b`. Requires positive credit balance on the OpenRouter account.
2. **Option B — Use a Verified Active Free Model on OpenRouter:**
   - E.g. `meta-llama/llama-3.3-70b-instruct:free` or `google/gemini-2.0-flash-exp:free`.
3. **Option C — Use Direct Gemini Provider:**
   - AutoShorts native Gemini candidate discovery path (`LLM_PROVIDER=gemini`, `gemini-2.5-flash`), which is already tested, robust, and fast.
