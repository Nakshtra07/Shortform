# Design Spec: Movie Intelligence UI Integration & Title Overlay Removal
Date: 2026-11-01
Status: Approved by User

## 1. Overview & Objectives
This specification defines the integration of the **Movie Intelligence Pipeline** into the **AutoShorts 11.0** desktop application (Tauri + React + Python), while strictly maintaining 100% isolation from the pre-existing podcast pipeline:
1. **Permanent Removal of Movie Title Header Overlays:** Omit the `drawtext` movie title header filter permanently from all movie rendering pipelines to eliminate copyright risks on YouTube Shorts.
2. **Import Recording UI Split Mode:**
   - Clicking **"Import Recording"** presents an import choice modal:
     - 🎙️ **Podcast Clips Generation**: Calls the existing file picker and follows the existing podcast styling/generation pipeline 100% untouched.
     - 🎬 **Movie Clip Generation**: Opens a file picker for movie video files (`.mp4`, `.mkv`, `.mov`) and executes the newly integrated Movie Intelligence pipeline.
3. **Live Terminal Logging:** While the movie scenes are being analyzed, all pipeline stdout/stderr logs stream in real-time to the terminal.
4. **Candidate Discovery & Virality Score Display:** The discovered scene candidates, their virality scores, hook quotes, and timestamps are displayed in the application UI, ready for review and rendering.
5. **YouTube URL Import Untouched:** The "Import from YouTube" button remains 100% as-is, routing to the existing podcast discovery pipeline.

---

## 2. Architectural Design & Component Isolation

### A. Movie Title Header Permanent Removal
- **File:** `movie_intelligence/viewport_composer.py`
- **Changes:**
  - `movie_title_header` argument defaults to `None`.
  - The `drawtext` filter for top title text is conditionally omitted whenever `movie_title_header` is `None` or empty.
  - All rendering scripts (`render_fixed_fresh_clips_8_9_10.py`, `render_all_fresh_clips.py`, etc.) omit `movie_title_header`.
  - Result: 1080x1920 canvas has 4:3 centered viewport with pure blurred wings and specular borders, with ZERO identifying movie title text.

### B. Movie Intelligence CLI & JSON Interface
- **File:** `movie_intelligence/run_movie_pipeline.py`
- **Additions:**
  - Add CLI arguments: `--movie <path>` and `--output-json <path>`.
  - When `--output-json` is provided, dumps the discovered candidate scenes as a structured JSON list:
    ```json
    [
      {
        "id": "movie-cand-1",
        "rank": 1,
        "title": "Vision Awakening & Skyline Hover",
        "startSec": 6378.0,
        "endSec": 6432.0,
        "durationSec": 54.0,
        "viralityScore": 96.1,
        "category": "Visceral Action",
        "hook": "Thor lightning strike -> Cradle burst",
        "rationale": "High-velocity combat resolution with iconic cinematic payoff."
      }
    ]
    ```
  - Standard output prints all stage headers, progress meters, and candidate details directly to stdout for live terminal monitoring.

### C. Isolated Tauri Backend Bridge
- **File:** `autoshorts/src-tauri/src/movie_bridge.rs`
- **Commands:**
  - `analyze_movie_pipeline(movie_path: String) -> Result<Vec<MovieCandidate>, String>`
  - `render_movie_clip(movie_path: String, start_sec: f64, dur_sec: f64, output_path: String) -> Result<String, String>`
- **Behavior:**
  - Resolves Python virtual environment (`.venv\Scripts\python.exe`).
  - Spawns `movie_intelligence/run_movie_pipeline.py` with inherited stdout/stderr so logs stream live to the developer/user terminal.
  - Reads output JSON and returns structured candidates to the frontend.
  - Zero imports from or modifications to existing podcast modules (`llm.rs`, `transcription.rs`, `pacing.rs`).

### D. Frontend UI Flow
- **File:** `autoshorts/src/main.tsx`
- **New State:**
  - `showImportChoiceModal: boolean` (default: false)
  - `isMovieProject: boolean` (default: false)
  - `movieCandidates: MovieCandidate[]` (default: [])
- **Flow:**
  1. User clicks **"Import Recording"** on the dashboard or empty state.
  2. Modal opens displaying two modern action cards:
     - **Card 1: Podcast Clips Generation**
       - Icon: `AudioLines` / `Mic`
       - Description: "Transcribe speech, track active speakers, and generate vertical podcast shorts."
       - Action: Closes modal and calls existing `importMedia()`.
     - **Card 2: Movie Clip Generation**
       - Icon: `Film` / `Clapperboard`
       - Description: "Analyze cinematic shots, dual-stream tension, dialogue hooks, and narrative payoffs."
       - Action: Closes modal, opens file dialog for video (`mp4`, `mkv`, `mov`), sets `busy="movie_analyzing"`, and invokes `analyze_movie_pipeline`.
  3. Discovered movie candidates display in the Candidate Discovery panel with their virality scores (e.g. `96.1 / 100`), titles, and timestamps.
  4. Clicking "Import from YouTube" remains unchanged and continues to trigger the YouTube URL modal and podcast pipeline.

---

## 3. Verification Plan
1. **Title Text Verification:** Run a test render and confirm via `ffprobe` / frame inspection that no text overlays exist.
2. **CLI Verification:** Run `python movie_intelligence/run_movie_pipeline.py --movie <path> --output-json <path>` and verify JSON generation.
3. **Rust Compilation:** Run `cargo check` in `autoshorts/src-tauri` to ensure clean build.
4. **Frontend TypeScript Check:** Verify `main.tsx` compiles with zero type errors (`npm run build` or `tsc --noEmit`).
