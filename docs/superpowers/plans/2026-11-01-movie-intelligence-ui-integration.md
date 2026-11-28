# Movie Intelligence UI Integration & Title Overlay Removal Implementation Plan

> **Goal:** Remove movie title text overlays forever from all movie clips, add an "Import Recording" choice modal (Podcast vs. Movie) in the AutoShorts UI, and connect the isolated Movie Intelligence pipeline with live terminal logging and candidate display.

- **Proposed Plan Location:** `docs/superpowers/plans/2026-11-01-movie-intelligence-ui-integration.md`
- **Spec Reference:** `docs/superpowers/specs/2026-11-01-movie-intelligence-ui-integration-design.md`

---

## File Structure & Responsibilities

| File | Responsibility |
| :--- | :--- |
| `movie_intelligence/viewport_composer.py` | Update `generate_ffmpeg_sendcmd_and_filtergraph`: make `movie_title_header: Optional[str] = None`, omit `drawtext` title overlay permanently. |
| `movie_intelligence/run_movie_pipeline.py` | Add CLI arguments (`--movie`, `--output-json`, `--top-k`) to export discovered candidates as JSON for the UI while printing real-time logs to stdout/stderr. |
| `autoshorts/src-tauri/src/movie_bridge.rs` | Isolated Tauri backend module that invokes the Python movie intelligence runner, streams terminal logs in real-time, and parses candidates. |
| `autoshorts/src-tauri/src/lib.rs` | Register `movie_bridge::analyze_movie_pipeline` command in Tauri's handler. |
| `autoshorts/src/main.tsx` | Add the Import Recording selection modal (Podcast vs Movie), handle movie file selection, and populate the UI candidates list. |

---

## Tasks

### Task 1: Permanently Remove Movie Title Overlay in Viewport Composer
- **Files to Modify:**
  - `movie_intelligence/viewport_composer.py`
  - `movie_intelligence/render_fixed_fresh_clips_8_9_10.py`
- **Actions:**
  - Update `generate_ffmpeg_sendcmd_and_filtergraph` in `viewport_composer.py`:
    - Set default `movie_title_header: Optional[str] = None`.
    - If `movie_title_header` is None or empty, do NOT append `drawtext` filter.
  - Update render script calls so `movie_title_header` is omitted.
- **Verification:**
  - Run python test generating filtergraph string; verify that `drawtext=fontfile=...:text=` does NOT exist in the output filtergraph.

---

### Task 2: Enable CLI & JSON Output in Movie Pipeline Runner
- **Files to Modify:**
  - `movie_intelligence/run_movie_pipeline.py`
- **Actions:**
  - Use `argparse` to parse `--movie`, `--output-json`, and `--top-k`.
  - Save candidate clips to `--output-json` as a structured array:
    ```json
    [
      {
        "id": "movie-cand-1",
        "rank": 1,
        "title": "...",
        "startSec": 6378.0,
        "endSec": 6432.0,
        "durationSec": 54.0,
        "viralityScore": 96.1,
        "category": "Visceral Action",
        "hook": "...",
        "rationale": "..."
      }
    ]
    ```
  - Ensure all logs are flushed (`sys.stdout.flush()`) so terminal output streams live.
- **Verification:**
  - Run `python movie_intelligence/run_movie_pipeline.py --movie "Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4" --output-json "movie_intelligence/.cache/test_candidates.json" --top-k 3`.
  - Verify that `test_candidates.json` is generated with valid candidate objects.

---

### Task 3: Implement Isolated Tauri Movie Bridge
- **Files to Create:**
  - `autoshorts/src-tauri/src/movie_bridge.rs`
- **Files to Modify:**
  - `autoshorts/src-tauri/src/lib.rs`
- **Actions:**
  - In `movie_bridge.rs`:
    - Define `MovieCandidate` struct (with `serde::Serialize`, `serde::Deserialize`).
    - Define Tauri command `analyze_movie_pipeline(movie_path: String) -> Result<Vec<MovieCandidate>, String>`.
    - Locate Python virtual environment (`.venv\Scripts\python.exe`).
    - Spawn `run_movie_pipeline.py` with inherited/piped stdout and stderr so that all logs appear live in the developer terminal.
    - Read output JSON and return `Vec<MovieCandidate>` to frontend.
  - In `lib.rs`:
    - Add `pub mod movie_bridge;`
    - Register `movie_bridge::analyze_movie_pipeline` in `.invoke_handler(tauri::generate_handler![...])`.
- **Verification:**
  - Run `cargo check` in `autoshorts/src-tauri` to ensure clean compilation without warnings.

---

### Task 4: Add Import Choice Modal & Movie Flow in React UI
- **Files to Modify:**
  - `autoshorts/src/main.tsx`
  - `autoshorts/src/styles.css`
- **Actions:**
  - Add state `showImportChoiceModal: boolean` (default: false).
  - Add state `isMovieMode: boolean` (default: false).
  - Add state `movieCandidates: MovieCandidate[]` (default: []).
  - Update both "Import Recording" buttons (header + empty state) to open `showImportChoiceModal`.
  - In `showImportChoiceModal`:
    - **Option 1 (Podcast Clips Generation):** Closes modal, calls existing `importMedia()`. The entire podcast pipeline proceeds 100% as-is.
    - **Option 2 (Movie Clip Generation):** Closes modal, opens native file dialog with video filters (`mp4`, `mkv`, `mov`), sets `busy="movie_analyzing"`, and invokes `analyze_movie_pipeline({ moviePath: selected })`.
  - When movie candidates return:
    - Display the movie candidates in the Candidate Discovery panel with their virality scores (e.g. `96.1/100`), titles, category badges, and duration.
  - Keep "Import from YouTube" button 100% untouched.
- **Verification:**
  - Run `npm run build` or `npx tsc --noEmit` in `autoshorts/` to ensure 0 TypeScript errors.

---

### Task 5: End-to-End Verification
- **Actions:**
  - Verify `cargo check` succeeds.
  - Verify frontend builds cleanly.
  - Verify Python movie pipeline runs standalone and outputs clean JSON.
  - Verify no movie title text appears in `viewport_composer.py`.
