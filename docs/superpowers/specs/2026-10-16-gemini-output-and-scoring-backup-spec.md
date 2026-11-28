# Specification: Gemini 2.5 Flash Output Capacity & AutoClip Step-5 Scoring Backup

## 1. Context & Motivation
- **Gemini Truncation Issue (Photo 1):**
  When running Candidate Discovery on long transcripts, `gemini-2.5-flash`'s dynamic thinking consumed almost the entire default 8,192 `maxOutputTokens` allocation. This caused the model to terminate mid-word (`peopl`), causing candidate JSON parsing to fail for whole transcript windows.
  Additionally, the client only inspected `content.parts.first()`, ignoring any subsequent content parts.
- **AutoClip Scoring Timeout Issue (Photo 2):**
  When AutoClip holistic scoring runs, NVIDIA NIM's 550B cluster for `nvidia/nemotron-3-ultra-550b-a55b` times out repeatedly (3 retries x 180s = 9 minutes), causing all candidates to become un-scored fallbacks.
  The user explicitly specified using **`stepfun-ai/step-5-preview`** as the backup model on NVIDIA NIM (which responded in 0.61s–2.46s during empirical probes).

## 2. Requirements

### R1. Gemini 2.5 Flash Generation Configuration
- In `autoshorts/src-tauri/src/llm.rs`:
  - `generationConfig` for Gemini must specify:
    - `"maxOutputTokens": 32768` (extended from 8192).
    - `"thinkingConfig": { "thinkingBudget": 2048 }` (capping internal reasoning to ensure at least 30,000 tokens for candidate output).
  - In response parsing for `GeminiResponse`:
    - Concatenate text across all parts in `c.content.parts` (`c.content.parts.iter().filter_map(|p| p.text.as_deref()).collect::<Vec<_>>().join("")`) instead of reading only `parts.first()`.
  - Apply this uniformly to all Gemini endpoints in `llm.rs`.

### R2. AutoClip Scoring Backup Model (`stepfun-ai/step-5-preview`)
- In `autoshorts/src-tauri/src/scoring.rs`:
  - Support `backup_model` in `AutoClipScorerConfig`.
  - Default backup model: `stepfun-ai/step-5-preview`.
  - Configurable via `AUTOSHORTS_SCORER_BACKUP_MODEL` in `.env`.
  - If the primary model request encounters a `Timeout` or persistent transient failure during the batch, fail over to the backup model (`stepfun-ai/step-5-preview`) for the batch and complete scoring.
  - Log clearly: `[AutoClip Scoring] Primary model <model> failed with <reason>; failing over to backup model <backup_model>...`.

### R3. Quality & Regression Invariants
- Zero billable API calls made during tests.
- Rust concurrency flag `-j 2` respected on Windows.
- No git staging or committing.
- All 557+ Rust tests, 54 Python tests, and Vite build must pass.
