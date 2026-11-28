# Implementation Plan: Gemini Output Capacity & AutoClip Step-5 Scoring Backup

## 1. Overview
Implement two critical resilience enhancements in AutoShorts 11.0:
1. Fix Gemini 2.5 Flash token budget and multi-part response handling in `llm.rs` so candidate JSON is never truncated mid-thought.
2. Add automatic failover in `scoring.rs` to `stepfun-ai/step-5-preview` when the primary NVIDIA NIM model (`nvidia/nemotron-3-ultra-550b-a55b`) times out or stalls.

## 2. Tasks

### Task 1: Gemini 2.5 Flash Thinking Budget & Output Capacity Fix
- **File:** `autoshorts/src-tauri/src/llm.rs`
- **Actions:**
  - Update `query_provider_prompt_raw` (Gemini arm):
    - `maxOutputTokens: 32768`
    - `"thinkingConfig": { "thinkingBudget": 2048 }`
    - Response parsing: iterate over all `p in &c.content.parts`, collecting `p.text` and joining with `""`.
  - Update other Gemini calls (e.g. line 3048, 3744) to also use multi-part concatenation and extended output tokens.
  - Add unit test: `test_gemini_generation_config_and_multipart_parsing`.
- **Verification:** `cargo test -p autoshorts --lib -j 2 -- test_gemini_generation_config_and_multipart_parsing`.

### Task 2: AutoClip Scoring Backup Model (`stepfun-ai/step-5-preview`)
- **File:** `autoshorts/src-tauri/src/scoring.rs`
- **Actions:**
  - Add `pub const DEFAULT_SCORER_BACKUP_MODEL: &str = "stepfun-ai/step-5-preview";`.
  - Extend `AutoClipScorerConfig` with `pub backup_model: Option<String>`.
  - In `AutoClipScorerConfig::from_env()`, resolve `backup_model` from `AUTOSHORTS_SCORER_BACKUP_MODEL`, defaulting to `Some(DEFAULT_SCORER_BACKUP_MODEL.to_string())`.
  - In `request_final_scores`:
    - If attempts on the primary model encounter `ScoringFailure::Timeout`, attempt a failover request using `config.backup_model` before failing the batch.
    - Log: `[AutoClip Scoring] Primary model {} timed out; failing over to backup model {}...`.
  - Add unit tests for backup model resolution and timeout failover logic.
- **Verification:** `cargo test -p autoshorts --lib -j 2 -- scoring::tests`.

### Task 3: Full System Verification & Regression Run
- **Actions:**
  - Run `cargo test -p autoshorts --lib -j 2`.
  - Run `pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py`.
  - Run `npm run build` in `autoshorts/`.
  - Verify zero billable calls during unit tests.

## 3. Global Constraints & Invariants
- Zero billable API calls made during tests.
- Respected Windows cargo flag `-j 2`.
- Mode 1 presentation logic and AutoClip adapter remain untouched.
- Do NOT commit or push to Git.
