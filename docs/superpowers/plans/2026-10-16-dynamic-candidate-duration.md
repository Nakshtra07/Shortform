# Implementation Plan: Dynamic Candidate Duration with Semantic-First Closure (Approach A)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Approach A for candidate discovery in AutoShorts: update candidate discovery prompt contract in `autoshorts/src-tauri/src/llm.rs` so that 30–60s is the baseline target while conditionally allowing extension beyond 60s (up to 90s–120s) whenever a thought, story, or answer requires it for full closure.

**Tech Stack:** Rust, Tauri, Gemini Flash / DeepSeek

---

### Task 1: Update Prompt Contract & Unit Tests in `llm.rs`

**Files:**
- Modify: `autoshorts/src-tauri/src/llm.rs:100-140` (Section 4 in `build_semantic_prompt_core`)
- Modify: `autoshorts/src-tauri/src/llm.rs` (`mod tests`)

- [ ] **Step 1: Write/Update unit test in `llm.rs`**
  Add unit test `test_semantic_prompt_contains_dynamic_duration_approach_a` verifying the prompt contains the 30–60s baseline and the conditional extension rule up to 120s for full narrative closure.
- [ ] **Step 2: Update `build_semantic_prompt_core` in `llm.rs`**
  Update Section 4 to articulate the baseline 30–60s and explicit conditional extension rule.
- [ ] **Step 3: Run Rust unit tests**
  `cargo test -p autoshorts --lib -j 2 -- test_semantic_prompt_contains_dynamic_duration_approach_a`

---

### Task 2: Full System Verification & Regression Testing

**Files:**
- Verify: `autoshorts/src-tauri/src/llm.rs`

- [ ] **Step 1: Run full Rust library test suite**
  `cargo test -p autoshorts --lib -j 2`
  Verify all 556+ tests pass.
- [ ] **Step 2: Verify Python adapter tests remain intact**
  `pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py`
  Verify 54 tests pass.
- [ ] **Step 3: Verify frontend build**
  `npm run build` in `autoshorts`
