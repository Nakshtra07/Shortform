# Individual Candidate Selection Specification

## 1. Overview
Users need the ability to select arbitrary, non-contiguous candidates (e.g., selecting only Candidate #1, Candidate #36, and Candidate #47 out of 50 candidates) by clicking their individual checkboxes, and render only those selected candidates using the "Cut Selected" action.

Existing batch selection controls (Top N and From/To Range) must be preserved alongside this feature.

---

## 2. Root Cause Analysis
In the current implementation:
1. `autoshorts/src-tauri/src/db.rs` only supports bulk contiguous selection:
   - `set_selected_clip_count` (sets `selected = 1` for `rank <= count`).
   - `set_selected_rank_range` (sets `selected = 1` for `start_rank <= rank <= end_rank`).
2. `autoshorts/src/main.tsx` (`toggleCandidateSelection`):
   - When a checkbox is toggled, it computes `newFrom = min(ranks)` and `newTo = max(ranks)` and calls `updateSelectionRange(newFrom, newTo)`.
   - This forcibly checks every candidate in between, preventing non-contiguous selections.

---

## 3. Architecture & Functional Requirements

### R1. Backend: Individual Candidate Toggle (`db.rs`)
- Add method `pub fn toggle_candidate_selection(&self, candidate_id: &str) -> Result<Vec<Candidate>>`
- SQL Execution:
  ```sql
  UPDATE candidates
  SET selected = CASE WHEN selected = 1 THEN 0 ELSE 1 END
  WHERE id = ?1;
  ```
- Look up the candidate's `project_id` and return `self.list_candidates(project_id)`.
- If the candidate does not exist, return an error (`anyhow::bail!("Candidate not found")`).

### R2. Tauri IPC Command (`lib.rs`)
- Add command:
  ```rust
  #[tauri::command]
  fn toggle_candidate_selection(
      state: tauri::State<'_, AppState>,
      candidate_id: String,
  ) -> Result<Vec<Candidate>, String> {
      state.db.toggle_candidate_selection(&candidate_id).map_err(to_command_error)
  }
  ```
- Register `toggle_candidate_selection` in `tauri::generate_handler![...]`.

### R3. Frontend Checkbox Toggle (`main.tsx`)
- Update `toggleCandidateSelection(candidate: Candidate)`:
  - Invoke `toggle_candidate_selection({ candidateId: candidate.id })`.
  - Update `detail.candidates` with the authoritative candidate list returned by the backend.
  - Evaluate if the new selected set forms a pure contiguous Top-N (`1..N`) or contiguous Range (`From..To`):
    - If non-contiguous, set `topNValue("")`, `rangeFromValue("")`, `rangeToValue("")` so input boxes do not display misleading ranges.
    - If it matches a clean range or count, sync the inputs accordingly.
- Keep Top N and Range inputs fully functional so typing into them still selects Top N or Range if desired.

### R4. Cut Selected & Individual Cut Integrity
- Existing `cutSelected()` in `main.tsx` iterates over `detail.candidates.filter(c => c.selected)`.
- With individual selection, clicking "Cut Selected (3)" cuts exactly the 3 chosen candidates (`#1`, `#36`, `#47`).
- Single-candidate "Cut" / "Re-cut" button on each card remains 100% operational.

---

## 4. Verification Plan
1. **Rust Unit Tests**:
   - Test single toggle: flipping unselected candidate to selected.
   - Test non-contiguous multi-toggle: toggling candidates 1, 3, and 5 leaves 2 and 4 unselected.
   - Test toggle off: flipping selected candidate back to unselected.
   - Run `cargo test -p autoshorts --lib -j 2 -- db::tests::test_toggle_candidate_selection`.
2. **Frontend Type Check & Vite Build**:
   - Run `npm run build` in `autoshorts` to confirm zero TypeScript and bundling errors.
