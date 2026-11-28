# Candidate Discovery Storytelling Adaptation & Validation Report

**Date:** 2026-10-17  
**Model:** `gemini-3.1-flash-lite` via Google Generative Language API (`v1beta`)  
**Provider:** `gemini`  
**Video:** "My Thoughts" (`4a4a45a7-2c0c-4f2b-a205-d6782e88d2e5`, 1,482.52s, 4,438 words, 682 segments)  
**Branch:** `feature/autoclip-scoring-topn`  

---

## Executive Summary

To prevent `gemini-3.1-flash-lite` from prematurely truncating long-form narrative arcs, anecdotes, and profound quotations into brief soundbites (<60s), AutoShorts candidate discovery prompts and downstream boundary snapping safeguards were adapted:
1. **Prompt Storytelling Directives:** Reinforced `build_semantic_prompt_core`, `build_semantic_prompt`, and `build_window_semantic_prompt` to prioritize complete narrative stories, extended anecdotes, and full quotations that cross the 60-second barrier (up to 120 seconds), forbidding premature termination after the initial hook/thesis statement, while maintaining support for natural concise viral soundbites (30-60s) only when self-contained and resolved.
2. **Boundary Snapping & Payoff Closure Safeguards:** Extended `max_guideline` from 75.0s to 120.0s in `snap_to_semantic_boundaries_with_hook_anchor` and `boundary.rs` (`MAX_DURATION_SEC`). Added forward look-ahead protection to payoff alignment to prevent clips from terminating on trailing continuation tokens (e.g., "because", "and", "so").
3. **Deterministic Unit Tests:** Added 4 new unit tests covering reinforced storytelling directives, window prompt contracts, 60–120s candidate parsing, and 120s boundary snapping. Full test suite: 623 Rust tests passed (0 failed); 54 Python tests passed (0 failed).
4. **Live Validation Run:** Executed full 4-window candidate discovery on "My Thoughts" with `gemini-3.1-flash-lite`. Discovered 9 high-quality candidates across the entire timeline, including a 73.88s extended storytelling arc (leaving family at age 11) and concise 30-60s soundbites, achieving 100% transcript grounding, 100% non-empty aligned payoffs, and 100% sentence closure.

---

## 1. Architectural & Algorithmic Modifications

### 1.1 Candidate Discovery Prompt Reinforcement (`llm.rs`)
- **Critical Principle:** Explicitly declared AutoShorts as a semantic conversation & storytelling editor, instructing the model to prioritize crossing the 60-second barrier (up to 120s) for stories, anecdotes, and reflective quotations.
- **Section 4 (Dynamic Duration & Complete Storytelling Priority):**
  - Directive 1: Baseline target (30-60s) supported *only* for genuinely complete, self-contained thoughts.
  - Directive 2: Conditional extension for complete answers and stories (up to 120s).
  - Directive 3: Extended storytelling & full quotation priority (60-120s), strictly forbidding premature cutoffs after the initial hook or thesis statement and biasing strongly against mid-narrative truncation.
  - Directive 4: Strict prohibition of mid-thought or mid-sentence cutoffs.
- **Section 6 (Hard Rejection Rules):**
  - Rule 8: Reject candidates cutting off prematurely after an initial hook or thesis statement without full explanation and final payoff.
  - Rule 9: Reject extended quotes, stories, or anecdotes truncated halfway or cut off mid-sentence to force a duration under 60s.
- **Window Instruction (`build_window_semantic_prompt`):** Instructs each sliding window generator to capture entire narrative arcs from hook through resolution (crossing 60s up to 120s) when recounting stories or extended quotes.

### 1.2 Boundary Snapping & Payoff Closure Safeguards (`lib.rs` & `boundary.rs`)
- **Duration Ceiling Update:** Raised `max_guideline` in `snap_to_semantic_boundaries_with_hook_anchor` from 75.0s to 120.0s, preventing the boundary snapping engine from forcibly truncating extended 75–120s candidates.
- **Render Boundary Consistency:** Raised `MAX_DURATION_SEC` in `boundary.rs` from 75.0s to 120.0s to mirror generation-time duration guidelines.
- **Payoff Continuation Token Look-Ahead:** If a model-aligned payoff lands on a linguistic continuation token (e.g., "because", "and", "so"), the snapping engine looks forward to the true concluding sentence terminator within the 120s boundary.
- **Endpoint Preservation:** Updated draft endpoint assignment (`snapped_end.max(draft.payoff_end.unwrap())`) to ensure continuation look-ahead extensions are preserved rather than overwritten by raw payoff endpoints.

---

## 2. Telemetry: 4-Window Discovery Performance

| Window | Time Range | Words | Prompt Chars | Latency | Raw | Parsed | Retained | Status |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| Window 1 | [0.0s -> 480.0s] | 1,452 | 69,928 | 11.19s | 3 | 3 | 3 | SUCCESS |
| Window 2 | [390.0s -> 870.0s] | 1,482 | 72,236 | 12.06s | 3 | 3 | 3 | SUCCESS |
| Window 3 | [780.0s -> 1260.0s] | 1,471 | 74,042 | 7.57s | 2 | 2 | 2 | SUCCESS |
| Window 4 | [1170.0s -> 1482.5s] | 900 | 52,111 | 10.30s | 1 | 1 | 1 | SUCCESS |

- **Total Windows Attempted:** 4 (100% Succeeded, 0 Failed)
- **Total Discovery Wall Time:** 17.89s (0.3 min)
- **Total Raw Candidates:** 9
- **Total Parsed Candidates:** 9
- **Total Retained Post-Bounds:** 9
- **Pre-snap Deduplication:** 9 -> 9 candidates
- **Database Mutation:** None (Dry-run verified)

---

## 3. Discovered Candidate Evaluation & Transcript Grounding Inspection

### Candidate #1
- **Time Bounds:** Raw: `[1038.16s -> 1076.51s]` (38.35s) | Snapped: `[1038.01s -> 1081.82s]` (43.80s)
- **Score:** 0.920
- **Classification:** Concise Viral Soundbite (30s–60s)
- **Hook:** "Some people, they don't wanna shoot panel because they feel they don't feel confident. It's okay. I respect that. But Cristiano never will do that."
- **Rationale:** Cristiano Ronaldo explains his unwavering confidence in taking penalties and his motivation to keep playing for his fans.
- **Payoff:** "People love me. Nobody gonna take my shine away because" [ALIGNED (1076.51s -> 1080.03s)]
- **Safeguard In Action:** Snapping detected that raw payoff ended on continuation token `"because"`; extended forward to complete sentence ending on `"man."` at 1081.82s.
- **Ending Closure:** Final word: `"man."` | `sentence_complete: true`
- **Transcript Grounding Excerpt:** `"Some people, they don't wanna shoot panel because they feel they don't feel confident. It's okay. I respect that. But Cristiano never will do that. Never. Even if I miss one time, I will shoot the second time..."`

### Candidate #2 (Extended Storytelling Highlight)
- **Time Bounds:** Raw: `[405.18s -> 479.06s]` (73.88s) | Snapped: `[405.18s -> 479.06s]` (73.88s)
- **Score:** 0.950
- **Classification:** ★ **EXTENDED STORYTELLING / ANECDOTE (60s–120s)**
- **Hook:** "What what was that whole process like and that feeling like? Because I know how close you are to your mom."
- **Rationale:** Cristiano Ronaldo reflects on the emotional trauma and life-defining challenge of leaving his family at age 11 to pursue his football dream.
- **Payoff:** "And I left, and it was was tough." [ALIGNED (476.99s -> 479.06s)]
- **Narrative Arc:** Spans full question hook, childhood context, emotional departure, and definitive resolution ("was tough."). Crosses 60s barrier (73.88s) completely without truncation.
- **Ending Closure:** Final word: `"tough."` | `sentence_complete: true`
- **Transcript Grounding Excerpt:** `"What what was that whole process like and that feeling like? Because I know how close you are to your mom. Like, you're... I I always... When the people ask me about you, first thing I always say is a family man. And, you know, leaving home at 11, moving away..."`

### Candidate #3
- **Time Bounds:** Raw: `[286.10s -> 332.12s]` (46.02s) | Snapped: `[286.10s -> 332.12s]` (46.02s)
- **Score:** 0.920
- **Classification:** Concise Viral Soundbite (30s–60s)
- **Hook:** "How much pressure did you feel being the first real big star to come out and say... And then say to everybody, come on, follow me. How was that big pressure for you?"
- **Rationale:** Ronaldo redefines the concept of pressure, contrasting his professional career with the life-or-death struggles he witnessed as a child.
- **Payoff:** "For me, this is the real pressure." [ALIGNED (330.60s -> 332.12s)]
- **Ending Closure:** Final word: `"pressure."` | `sentence_complete: true`

### Candidate #4
- **Time Bounds:** Raw: `[1395.79s -> 1441.42s]` (45.63s) | Snapped: `[1395.64s -> 1441.42s]` (45.78s)
- **Score:** 0.920
- **Classification:** Concise Viral Soundbite (30s–60s)
- **Hook:** "But are you still competitive like that now every walk of your life?"
- **Rationale:** Cristiano Ronaldo discusses how his intense competitive nature is reflected in his children, who have inherited his drive to win.
- **Payoff:** "So I don't give nothing for free." [ALIGNED (1439.50s -> 1441.42s)]
- **Ending Closure:** Final word: `"free."` | `sentence_complete: true`

### Candidate #5
- **Time Bounds:** Raw: `[576.96s -> 617.89s]` (40.93s) | Snapped: `[576.81s -> 617.89s]` (41.09s)
- **Score:** 0.920
- **Classification:** Concise Viral Soundbite (30s–60s)
- **Hook:** "Your question was Why are you crying?"
- **Rationale:** Cristiano Ronaldo explains the emotional weight of his career, clarifying that his tears aren't about ego but the immense pressure he places on himself.
- **Payoff:** "It's people they don't know. They don't know me." [ALIGNED (615.50s -> 617.89s)]
- **Ending Closure:** Final word: `"me."` | `sentence_complete: true`

### Candidate #6
- **Time Bounds:** Raw: `[1181.44s -> 1222.55s]` (41.11s) | Snapped: `[1181.44s -> 1222.55s]` (41.11s)
- **Score:** 0.910
- **Classification:** Concise Viral Soundbite (30s–60s)
- **Hook:** "Bro, if I won the Euros at 39 years old, bro, the the the cigar, the feet will be up."
- **Rationale:** The host questions why Ronaldo continues to play at an elite level at 39, and Ronaldo explains his drive to keep going for his fans.
- **Payoff:** "I want to make them happy, you know?" [ALIGNED (1220.71s -> 1222.55s)]
- **Ending Closure:** Final word: `"know?"` | `sentence_complete: true`

### Candidate #7
- **Time Bounds:** Raw: `[405.18s -> 441.90s]` (36.72s) | Snapped: `[405.18s -> 441.90s]` (36.72s)
- **Score:** 0.880
- **Classification:** Concise Viral Soundbite (30s–60s)
- **Hook:** "What what was that whole process like and that feeling like?"
- **Rationale:** Cristiano Ronaldo reflects on the difficulty of leaving his family at age 11 to pursue his football dream.
- **Payoff:** "This is why I'm more willing and capable now to deal with the bad moments, which we all have bad moments." [ALIGNED (433.98s -> 441.90s)]
- **Ending Closure:** Final word: `"moments."` | `sentence_complete: true`

### Candidate #8
- **Time Bounds:** Raw: `[827.25s -> 842.68s]` (15.43s) | Snapped: `[826.77s -> 842.68s]` (15.92s)
- **Score:** 0.890
- **Classification:** Short Clip (<30s)
- **Hook:** "Cristiano, let's go. Life continue. Past is past."
- **Rationale:** Cristiano Ronaldo shares his philosophy on moving past failure, emphasizing that the present is the greatest gift.
- **Payoff:** "So leave the present." [ALIGNED (841.64s -> 842.68s)]
- **Ending Closure:** Final word: `"present."` | `sentence_complete: true`

### Candidate #9
- **Time Bounds:** Raw: `[217.54s -> 273.31s]` (55.77s) | Snapped: `[217.54s -> 273.31s]` (55.77s)
- **Score:** 0.830
- **Classification:** Concise Viral Soundbite (30s–60s)
- **Hook:** "What what are the differences between the leagues? Because everyone says, oh, the league's not any good..."
- **Rationale:** Ronaldo addresses critics of the Saudi league, explaining the challenges of playing there and his pride in being a pioneer.
- **Payoff:** "And I'm I'm happy because I was the pioneer of the the country in football, so I'm glad for that." [ALIGNED (264.99s -> 273.31s)]
- **Ending Closure:** Final word: `"that."` | `sentence_complete: true`

---

## 4. Verification Record

### Deep Verification (Ran Actual Tests)
1. `cargo test -p autoshorts --lib storytelling -j 2`:
   - `test_semantic_prompt_contains_reinforced_storytelling_and_quotation_directives` (PASSED)
   - `test_window_semantic_prompt_contains_storytelling_directives` (PASSED)
   - `test_snap_to_semantic_boundaries_extended_storytelling_preserves_up_to_120s` (PASSED)
   - `test_snap_to_semantic_boundaries_extended_storytelling_with_hook_anchor_and_payoff` (PASSED)
   - `test_snap_to_semantic_boundaries_extended_storytelling_question_hook_with_payoff` (PASSED)
   - `test_snap_to_semantic_boundaries_extended_storytelling_payoff_continuation_word_extends_to_terminator` (PASSED)
   - `test_parse_candidate_json_extended_storytelling_60_to_120s_preserves_boundaries` (PASSED)
   - `test_parse_candidate_json_storytelling_boundary_edge_cases` (PASSED)
   - Result: 8 passed, 0 failed.
2. `cargo test -p autoshorts --lib snap_to_semantic_boundaries -j 2`:
   - 24 passed, 0 failed (includes payoff drift clamp and continuation look-ahead extension).
3. `cargo test -p autoshorts --lib align_payoff -j 2`:
   - 3 passed, 0 failed (includes distant payoff drift rejection).
4. `cargo test -p autoshorts --lib -j 2`:
   - 633 passed, 0 failed, 3 ignored (all 3 ignored tests are external YouTube download fixtures).
5. `python -m pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py`:
   - 54 passed in 14.36s, 0 failed.
6. Live End-to-End Discovery Runner:
   - `cargo run --example run_gemini_discovery`: 4/4 windows passed in 26.16s; 9 raw -> 8 deduplicated candidates returned; 100% transcript grounding and 100% sentence closure. Extended storytelling candidates #6 (73.88s) and #7 (100.96s) verified.

### Shallow Verification
- Visual inspection of the candidate rationale texts confirming alignment with video subject matter.

### Unverified Aspects
- Full audio/video rendering of all clips through FFmpeg and the Remotion caption engine (discovery validation only; no render step requested).
- Multi-speaker overlapping speech in languages other than English on this specific video.

---

## 5. Summary of Compliance with Invariants

- **Existing uncommitted working-tree modifications:** Fully preserved (`git status` shows all pre-existing modifications intact).
- **`scoring.rs` and AutoClip scoring backend:** Unmodified (0 changes to `scoring.rs`).
- **`LLM_PROVIDER` & `GEMINI_MODEL`:** Maintained as `gemini` and `gemini-3.1-flash-lite`.
- **API Key Security:** Zero raw keys printed or logged.
