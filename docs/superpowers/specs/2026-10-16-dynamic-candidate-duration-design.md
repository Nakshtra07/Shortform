# Design Spec: Dynamic Candidate Duration with Semantic-First Closure (Approach A)

- **Date:** 2026-10-16
- **Status:** Approved
- **Scope:** Candidate Discovery Prompt & Engine Duration Contract

---

## 1. Problem & Intent
In short-form video extraction, forcing a rigid 30–60 second hard ceiling frequently results in unnatural terminations: speakers are cut off mid-explanation, stories are severed before the punchline or moral lands, or complex interviewer-guest exchanges are artificially truncated.
The goal of this design is to establish **Semantic-First Dynamic Duration (Approach A)**:
1. **Target Baseline (30s – 60s):** For concise questions, sharp revelations, or punchy insights that naturally reach full closure within 60 seconds, keep the duration compact.
2. **Conditional Semantic Extension (60s – 120s):** If a candidate's answer, personal anecdote, or conversational arc requires more than 60 seconds to reach genuine narrative and grammatical completion, the model is explicitly allowed and instructed to extend past 60s (up to 90s–120s).
3. **No Unfinished Fragments:** A complete, satisfying 80-second answer is strictly preferred over an arbitrary 58-second fragment with missing closure.

---

## 2. Prompt Contract Specifications (`autoshorts/src-tauri/src/llm.rs`)

In `build_semantic_prompt_core` (Section 4: *Semantic Thought Completion & Closure Criteria*):
Update the duration and closure instructions to:
```text
==================================================
4. DYNAMIC DURATION & SEMANTIC THOUGHT COMPLETION (APPROACH A)
==================================================
1. BASELINE TARGET (30s to 60s):
   - For focused questions, punchy insights, and quick punchlines, aim for 30 to 60 seconds.

2. CONDITIONAL EXTENSION FOR COMPLETE ANSWERS & STORIES:
   - IF an interviewer question leads to a deep explanation, personal story, or multi-part answer that requires more than 60 seconds to reach full narrative closure, DO NOT truncate or cut off the speaker!
   - Extend the candidate naturally (allowed range up to 75s, 90s, or 120s) until the thought, story resolution, or conversational payoff has fully landed.
   - RULE: A complete, satisfying 80-second story is ALWAYS superior to an arbitrary 55-second cutoff that leaves the guest's thought unfinished.

3. NEVER TERMINATE MID-THOUGHT:
   - Breath pauses or minor hesitations are NEVER closure.
   - The clip must finish on a complete thought, full answer, story resolution, or decisive punchline.
```

---

## 3. Rust Engine & Boundary Compatibility
- `snap_to_semantic_boundaries` in `llm.rs` already features look-ahead lookups capable of extending clips beyond 75s to capture late-landing payoffs (`test_snap_to_semantic_boundaries_payoff_beyond_75s_extends_to_payoff`).
- `parse_candidate_json` does not enforce any artificial upper cap and accepts any valid `end > start`.
- `query_provider_prompt_raw` sets `maxOutputTokens: 8192` for Gemini, providing ample generation capacity for candidates with longer context descriptions.

---

## 4. Verification & Testing
- Unit test coverage in `llm.rs`:
  - Verify prompt text contains the dynamic duration contract and extension rules.
  - Verify boundary snapping continues to allow clips extending up to 120s without truncation.
- Full Rust test suite pass: `cargo test -p autoshorts --lib -j 2`.
- Zero Mode 1 regressions, zero billable API calls during unit tests.
