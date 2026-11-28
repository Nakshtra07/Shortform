# AutoShorts Codebase Discovery: Architecture & Sports Signals Extension

**Date:** 2026-10-28  
**Target:** Extension for Sports (Football / Cricket) Highlight Signals  
**Mode:** Discovery Only (No source files modified)  
**Output Document:** `SPORTS_DISCOVERY.md`  

---

## 1. Where Audio is Extracted (ffmpeg call, format, sample rate)

* **File Path:** [`autoshorts/src-tauri/src/media.rs`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/media.rs)
* **Function:** `pub fn extract_audio(source_path: &str, project_dir: &Path) -> Result<PathBuf>` (lines 541–645)
* **Execution Mechanism:** Invokes external `ffmpeg` binary discovered via `find_ffmpeg_cmd()` (lines 43–92), bounded by `crate::proc_guard::run_bounded` to prevent deadlocks.
* **Format & Sample Rate Ladder:**
  1. **Primary (Voice-Optimized MP3):**
     * **FFmpeg Call:**
       ```bash
       ffmpeg -y -i <source_path> -vn -ac 1 -ar 16000 -c:a libmp3lame -b:a 64k <project_dir>/transcription_audio.mp3
       ```
     * **Channels:** `1` (Mono `-ac 1`)
     * **Sample Rate:** `16000` Hz (`-ar 16000`)
     * **Format:** MP3 (`libmp3lame`, 64 kbps)
  2. **Fallback 1 (AAC M4A):**
     * **FFmpeg Call:**
       ```bash
       ffmpeg -y -i <source_path> -vn -ac 1 -ar 16000 -c:a aac -b:a 64k <project_dir>/transcription_audio.m4a
       ```
     * **Channels:** `1` (Mono)
     * **Sample Rate:** `16000` Hz
     * **Format:** M4A (`aac`, 64 kbps)
  3. **Fallback 2 (Uncompressed WAV):**
     * **FFmpeg Call:**
       ```bash
       ffmpeg -y -i <source_path> -vn -ac 1 -ar 16000 <project_dir>/transcription_audio.wav
       ```
     * **Channels:** `1` (Mono)
     * **Sample Rate:** `16000` Hz
     * **Format:** Uncompressed 16-bit PCM WAV

*(Note: PANNs acoustic analysis also has a dedicated 32 kHz extractor in [`autoshorts/src-tauri/src/media.rs:720`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/media.rs#L720) `extract_audio_panns_32k()` targeting 32000 Hz WAV for CNN14 models).*

---

## 2. Transcription: Crate, Where Produced, Struct Holding Timestamps

* **Crate Used:** 
  * **Deepgram (Cloud REST API):** Uses `reqwest = "0.12"` to post audio bytes to Deepgram Nova-3 / Nova-2 endpoints ([`autoshorts/src-tauri/src/transcription.rs:113-216`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/transcription.rs#L113-L216)).
  * **Local Whisper:** Uses **no native Rust whisper crate**. Invokes an external subprocess CLI (`whisper` binary or `python -m whisper`) via `std::process::Command` ([`autoshorts/src-tauri/src/transcription.rs:476-550`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/transcription.rs#L476-L550)).
* **Where Produced in Pipeline:**
  * **Tauri Command:** `pub async fn transcribe(...) -> Result<String, String>` in [`autoshorts/src-tauri/src/lib.rs:800-863`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/lib.rs#L800-L863).
  * Calls `transcription::transcribe_deepgram()` or `transcription::transcribe_local()`.
  * Normalized by `crate::transcript_normalizer::normalize_transcript_semantic(&transcript)` ([`autoshorts/src-tauri/src/transcript_normalizer.rs:520`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/transcript_normalizer.rs#L520)).
  * Persisted to SQLite via `db.save_transcript(&project_id, ...)` ([`autoshorts/src-tauri/src/db.rs:898`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/db.rs#L898)).
* **Structs Holding Timestamps:**
  * Defined in [`autoshorts/src-tauri/src/models.rs:220-250`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/models.rs#L220-L250):
    ```rust
    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase")]
    pub struct NormalizedTranscript {
        pub language: String,
        pub duration: f64,                     // Total duration in seconds
        pub speakers: Vec<String>,
        pub words: Vec<TranscriptWord>,        // Word-level timestamps
        pub segments: Vec<TranscriptSegment>,  // Sentence / pause-delimited chunks
        pub raw_words: Option<Vec<TranscriptWord>>,
        pub correction_metadata: Option<TranscriptCorrectionMetadata>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase")]
    pub struct TranscriptWord {
        pub text: String,
        pub start: f64,                        // Start time in seconds (float)
        pub end: f64,                          // End time in seconds (float)
        pub speaker: Option<String>,           // e.g. "S1", "S2"
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase")]
    pub struct TranscriptSegment {
        pub start: f64,                        // Start time in seconds
        pub end: f64,                          // End time in seconds
        pub speaker: Option<String>,
        pub text: String,
    }
    ```

---

## 3. Where Candidate Clips / Hooks are Generated and Scored

### A. Candidate Discovery & Initial Generation
* **File Path:** [`autoshorts/src-tauri/src/llm.rs`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/llm.rs)
* **Function Signature:**
  ```rust
  pub async fn discover_candidates_full_timeline(
      transcript: &NormalizedTranscript,
      provider: &str,
      api_key: &str,
      model_name: Option<&str>,
      config: &WindowDiscoveryConfig,
  ) -> Result<Vec<CandidateDraft>>
  ```
  *(Lines 3377–3430)*
* **Subordinate Generators in `llm.rs`:**
  1. `discover_candidates_timestamp_generation(...)` (lines 2823–3040): Multi-window prompt instructing the LLM to emit Hook + Story + Payoff timestamps.
  2. `discover_candidates_reze_scoring(...)` (lines 3041–3370): Sliding-window binary/scalar scoring aggregated via Kadane maximum subarray and Otsu thresholding.
* **First-Pass Quality Evaluation & Scoring:**
  * **Function:** `pub async fn evaluate_candidate_clip(...) -> Result<CandidateDraft>` in [`autoshorts/src-tauri/src/llm.rs:4973-5090`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/llm.rs#L4973-L5090).
  * **Evaluation Result Struct:** [`CandidateEvaluationResult`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/llm.rs#L4456-L4466):
    ```rust
    pub struct CandidateEvaluationResult {
        pub clip_score: f64,
        pub hook_first_3s: f64,
        pub payoff_lands: f64,
        pub standalone_works: bool,
        pub endpoint_state: Option<crate::models::EndpointState>,
        pub mid_thought_risk: f64,
        pub answer_complete: bool,
        pub story_completeness: bool,
        pub reasoning: String,
    }
    ```

### B. Second-Pass Candidate Scoring (AutoClip Top-N)
* **File Path:** [`autoshorts/src-tauri/src/scoring.rs`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/scoring.rs)
* **Function Signature:**
  ```rust
  pub async fn run_autoclip_scoring(
      source_identity: &str,
      drafts: &mut [CandidateDraft],
      words: &[TranscriptWord],
      api_key: &str,
  ) -> Result<ScoringRunSummary, ScoringFailure>
  ```
  *(Lines 1161–1365)*
* **Return Structs:**
  * `ScoringRunSummary` in [`autoshorts/src-tauri/src/scoring.rs:278-290`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/scoring.rs#L278-L290):
    ```rust
    pub struct ScoringRunSummary {
        pub candidates_entering: usize,
        pub candidates_scored_by_llm: usize,
        pub candidates_from_cache: usize,
        pub candidates_fallback: usize,
        pub candidates_eligible: usize,
        pub candidates_selected: usize,
        pub recommend_threshold: f64,
        pub top_n: Option<usize>,
    }
    ```
  * Core Candidate Struct: `CandidateDraft` in [`autoshorts/src-tauri/src/models.rs:255-325`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/models.rs#L255-L325) (carrying `score`, `hook_score`, `coherence_score`, `payoff_score`, `composite_score`, `start`, `end`, etc.).

---

## 4. Where Clip Start/End Boundaries are Decided

Clip boundaries are determined through a two-stage pipeline:

### Stage 1: Initial Generation-Time Semantic Boundary Snapping
* **File Path:** [`autoshorts/src-tauri/src/lib.rs`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/lib.rs)
* **Function:**
  ```rust
  pub fn snap_to_semantic_boundaries_with_hook_anchor(
      words: &[TranscriptWord],
      start: f64,
      end: f64,
      video_duration: f64,
      closure: Option<&CandidateClosureSignals>,
      hook_anchor: Option<f64>,
      payoff_anchor: Option<f64>,
  ) -> (f64, f64)
  ```
  *(Lines 2065–2545)*
* **Invoked in:** `generate_candidates_impl` ([`autoshorts/src-tauri/src/lib.rs:1271`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/lib.rs#L1271)).
* **Responsibility:** Snaps raw LLM timestamps to exact word boundaries, respects hook anchors, extends to sentence terminators (`.`, `!`, `?`, Hindi `।`), and prevents mid-thought truncations using closure signals.

### Stage 2: Render-Time Final Boundary Optimization
* **File Path:** [`autoshorts/src-tauri/src/boundary.rs`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/boundary.rs)
* **Function:**
  ```rust
  pub fn optimize_boundaries(
      words: &[TranscriptWord],
      start_sec: f64,
      end_sec: f64,
      video_duration: f64,
      meta: Option<&BoundaryCandidateMeta>,
  ) -> BoundaryOptimization
  ```
  *(Lines 526–579)*
* **Invoked in:** `render_candidate_video` ([`autoshorts/src-tauri/src/lib.rs:2773`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/lib.rs#L2773)).
* **Responsibility:** Strips conversational lead-in fillers ("so", "like", "you know"), repairs question-and-answer lead-ins, clamps strictly to authoritative payoff endpoints, and outputs `optimized_start_sec` and `optimized_end_sec`.

---

## 5. Any Content-Type / Mode Concept? If Not, Best Place to Add One

* **Current Status:** **NOT FOUND** for content domain / genre.
  * The existing "mode" concepts are limited to:
    1. `Project.presentation_mode`: `"autoshorts"` vs `"autoclip"` (controls layout/visual templates in [`autoshorts/src-tauri/src/models.rs:52`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/models.rs#L52)).
    2. `Project.transcription_mode`: `"deepgram"` vs `"local"` (controls ASR provider in [`autoshorts/src-tauri/src/models.rs:46`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/models.rs#L46)).
    3. `WindowDiscoveryConfig.discovery_mode`: `TimestampGeneration` vs `WindowScoring` (controls LLM prompt protocol in [`autoshorts/src-tauri/src/models.rs:360`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/models.rs#L360)).
  * There is **no** concept of content type (e.g. `podcast`, `sports_football`, `sports_cricket`, `gaming`). Everything assumes narrative spoken dialogue.

* **Best Place to Add Content-Type:**
  1. **Database Schema:** In [`autoshorts/src-tauri/src/db.rs:155`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/db.rs#L155), add `content_type TEXT DEFAULT 'podcast'` column to the `projects` table.
  2. **Domain Model:** In [`autoshorts/src-tauri/src/models.rs:40-55`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/models.rs#L40-L55), add `pub content_type: Option<String>` to `pub struct Project`.
  3. **Tauri IPC Command:** In [`autoshorts/src-tauri/src/lib.rs:640`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/lib.rs#L640) `create_project(...)`, accept `content_type: Option<String>`.
  4. **Discovery Routing:** In [`autoshorts/src-tauri/src/lib.rs:1006`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/lib.rs#L1006) `generate_candidates_impl`, branch candidate discovery:
     * If `content_type == "podcast"`: Run standard speech-driven narrative pipeline (`discover_candidates_full_timeline`).
     * If `content_type.starts_with("sports")`: Run excitement/signal-driven detector (`sports_intelligence`).

---

## 6. Cargo.toml Deps for Media/ML (ffmpeg, whisper, ort, ocr)

From direct inspection of [`autoshorts/src-tauri/Cargo.toml`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/Cargo.toml):

| Target Dep | Present in Cargo.toml? | Actual How-It-Is-Executed Mechanism |
|---|:---:|---|
| **ffmpeg** | **NO** | Discovered as system/bundled binary on PATH via `find_ffmpeg_cmd()`; executed as an external process with `std::process::Command` wrapped by `crate::proc_guard::run_bounded`. |
| **whisper** | **NO** | Discovered as external executable `whisper` or `python -m whisper`; or called via remote REST API (`reqwest` to Deepgram Nova-3). |
| **ort** (ONNX Runtime) | **NO** | ONNX models (e.g., YuNet face detector) are executed via OpenCV `cv2.FaceDetectorYN` inside Python sidecars (`speaker_tracker.py`), not inside Rust. |
| **ocr** (Tesseract / etc.) | **NO** | NOT FOUND in Rust Cargo dependencies. |

**Complete `[dependencies]` in `Cargo.toml`:**
* `anyhow = "1.0"`
* `base64 = "0.22"`
* `chrono = { version = "0.4", features = ["serde"] }`
* `dirs = "6.0"`
* `dotenvy = "0.15"`
* `log = "0.4"`
* `reqwest = { version = "0.12", features = ["json", "multipart", "rustls-tls"] }`
* `rusqlite = { version = "0.32", features = ["bundled"] }`
* `serde = { version = "1.0", features = ["derive"] }`
* `serde_json = "1.0"`
* `sha2 = "0.10"`
* `tauri = { version = "2.2.5", features = [] }`
* `tauri-plugin-dialog = "2.2.0"`
* `thiserror = "2.0"`
* `tokio = { version = "1.43", features = ["macros", "rt-multi-thread"] }`
* `uuid = { version = "1.12", features = ["v4", "serde"] }`

---

## 7. Eval Module Structure (Inputs, Labels, Metrics)

* **Online Candidate Evaluator (Production Pipeline):**
  * **File:** [`autoshorts/src-tauri/src/llm.rs`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/llm.rs)
  * **Function:** `pub async fn evaluate_candidate_clip(...)` (line 4973)
  * **Inputs:** `transcript: &NormalizedTranscript`, `draft: &CandidateDraft`, `provider: &str`, `model_name: Option<&str>`.
  * **Labels/Outputs:** `CandidateEvaluationResult` (`clip_score`, `hook_first_3s`, `payoff_lands`, `standalone_works`, `endpoint_state`, `mid_thought_risk`, `answer_complete`, `story_completeness`).
  * **Metric:** `composite_score` = weighted combination of Hook (35%), Story Arc (25%), Payoff (25%), and Coherence (15%), penalized by mid-thought and unclosed narrative risks.
* **Offline Benchmark Suites:**
  * **Active Speaker Fusion:** [`autoshorts/src-tauri/scripts/phase2_benchmark_fusion.py`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/scripts/phase2_benchmark_fusion.py)
    * **Inputs:** Pre-recorded multi-speaker synthetic/real track scenarios.
    * **Labels:** Ground-truth speaker intervals (`{"ground_truth": {0.0: "S1", 5.0: "S2"}}`).
    * **Metrics:** Speaker-switch precision, recall, false-alarm switch count, frame-level latency.
  * **Speaker Re-ID (OSNet):** [`autoshorts/src-tauri/scripts/phase2_benchmark_reid.py`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/scripts/phase2_benchmark_reid.py)
    * **Inputs:** Cropped gallery & query face bounding boxes.
    * **Labels:** Subject identity IDs.
    * **Metrics:** Rank-1 accuracy, top-k accuracy, cosine distance separation, inference wall-clock ms.
  * **Pause Classifier (LightGBM):** [`autoshorts/src-tauri/scripts/pause_train.py`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/scripts/pause_train.py)
    * **Inputs:** 23 acoustic & lexical pause features (`gapRmsDb`, `hfRatio`, `vadSpeechProb`, etc.).
    * **Labels:** 6 classes (`breath_pause`, `waiting_pause`, `sentence_pause`, `normal_word_gap`, `nonspeech_unknown`, `speaker_transition`).
    * **Metrics:** Multi-class log-loss, per-class F1 score, confusion matrix.
* **Offline Clip Ground-Truth Benchmark for Sports / Highlights:** **NOT FOUND** (AutoShorts currently lacks a standardized offline ground-truth benchmark harness for sports event clipping).

---

## 8. Minimal Plug-In Point for a New Signal Module Returning `Vec<{timestamp, score}>`

Depending on whether the sports signal should **generate candidate clips** or **boost pre-discovered clips**, there are two clean plug-in points:

### Option A: Candidate Seeding / Generation Plug-In (Recommended for Sports)
For sports like football and cricket, speech transcription alone often misses exciting action moments (goals, sixes, wickets) where commentators shout or crowd roars erupt.
* **Plug-in Location:** In [`autoshorts/src-tauri/src/lib.rs:1130`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/lib.rs#L1130) inside `generate_candidates_impl`.
* **Pattern:** Convert continuous audio/crowd excitement or visual action into candidate seeds:
  ```rust
  // Suggested signature for sports signal module:
  pub struct SportsSignalEvent {
      pub timestamp: f64,
      pub score: f64,           // 0.0 - 1.0 excitement intensity
      pub event_type: String,   // e.g. "goal_cheer", "boundary_applause", "wicket"
  }

  pub fn extract_sports_candidates(
      signals: &[SportsSignalEvent],
      video_duration: f64,
  ) -> Vec<CandidateDraft>
  ```
* **Algorithm:** Feed `Vec<{timestamp, score}>` into the existing Kadane / Otsu span aggregator in [`autoshorts/src-tauri/src/llm.rs:3255`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/llm.rs#L3255) (`aggregate_window_scores_to_spans`), which smoothly converts timestamp scores into candidate `[start, end]` clips!

### Option B: Advisory Score Enhancement Plug-In (Exact Mirror of PANNs)
* **Plug-in Location:** In [`autoshorts/src-tauri/src/lib.rs:1442`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/lib.rs#L1442).
* **Reference Pattern:** Mirror [`panns_reactions::annotate_candidates_with_reactions`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/src/panns_reactions.rs#L568):
  ```rust
  pub fn annotate_candidates_with_sports_signals(
      signals: &[SportsSignalEvent],
      drafts: &mut [CandidateDraft],
  ) {
      for draft in drafts.iter_mut() {
          // Find peak excitement within candidate interval [draft.start, draft.end]
          let max_signal = signals.iter()
              .filter(|s| s.timestamp >= draft.start && s.timestamp <= draft.end)
              .map(|s| s.score)
              .fold(0.0, f64::max);
          if max_signal > 0.6 {
              draft.score = (draft.score + max_signal * 0.20).min(1.0);
              draft.rationale.push_str(&format!(" [Sports Excitement: {:.2}]", max_signal));
          }
      }
  }
  ```

---

## 9. End-to-End Flow as Numbered List with `file:function`

1. **Project Ingestion & Video Setup:**
   * User creates project or supplies a YouTube/local video link.
   * `autoshorts/src-tauri/src/lib.rs::create_project`
   * `autoshorts/src-tauri/src/youtube.rs::download_video` (if YouTube URL provided).
   * `autoshorts/src-tauri/src/db.rs::create_project` (persists project metadata to SQLite).

2. **Video Metadata Probing:**
   * `autoshorts/src-tauri/src/media.rs::probe_video`
   * Invokes `ffprobe` to extract width, height, duration, fps, and audio streams.

3. **Audio Extraction:**
   * `autoshorts/src-tauri/src/media.rs::extract_audio`
   * Runs `ffmpeg` to extract voice-optimized mono 16 kHz audio (`transcription_audio.mp3` or fallback `.wav`).

4. **Speech Transcription & Word Alignment:**
   * `autoshorts/src-tauri/src/lib.rs::transcribe`
   * `autoshorts/src-tauri/src/transcription.rs::transcribe_deepgram` (calls Deepgram Nova-3 API with `diarize=true`) OR `transcription::transcribe_local` (calls local Whisper subprocess).
   * `autoshorts/src-tauri/src/transcription.rs::normalize_deepgram` (maps raw word timestamps and speaker labels `S1`/`S2`).
   * `autoshorts/src-tauri/src/transcript_normalizer.rs::normalize_transcript_semantic` (token cleanup, Hindi/English punctuation normalization).
   * `autoshorts/src-tauri/src/db.rs::save_transcript` (saves normalized JSON transcript).

5. **Timeline Candidate Discovery (Clips & Hooks Generation):**
   * `autoshorts/src-tauri/src/lib.rs::generate_candidates`
   * `autoshorts/src-tauri/src/lib.rs::generate_candidates_impl`
   * `autoshorts/src-tauri/src/llm.rs::discover_candidates_full_timeline`
     * Sub-branch 1: `autoshorts/src-tauri/src/llm.rs::discover_candidates_timestamp_generation` (LLM prompt-based hook/payoff discovery).
     * Sub-branch 2: `autoshorts/src-tauri/src/llm.rs::discover_candidates_reze_scoring` (sliding window scoring + Kadane/Otsu peak detection).
   * `autoshorts/src-tauri/src/llm.rs::evaluate_candidate_clip` (evaluates hook strength, payoff landing, and narrative closure).
   * `autoshorts/src-tauri/src/llm.rs::deduplicate_candidates_pre_snap` (removes temporal duplicates across overlapping discovery windows).

6. **Generation-Time Semantic Boundary Snapping:**
   * `autoshorts/src-tauri/src/lib.rs::snap_to_semantic_boundaries_with_hook_anchor`
   * Snaps start and end boundaries to word boundaries, sentence terminators, and ensures closure integrity.

7. **Multimodal Signal Enrichment & Deduplication:**
   * `autoshorts/src-tauri/src/candidate_redundancy.rs::run_redundancy_detection` (filters semantically redundant candidate clips).
   * `autoshorts/src-tauri/src/panns_reactions.rs::annotate_candidates_with_reactions` (runs PANNs CNN14 sidecar to detect laughter, applause, crowd reactions).
   * `autoshorts/src-tauri/src/vlm_scoring.rs::enhance_candidates_with_vlm` (attaches visual quality ratings via NVIDIA Nemotron VLM).
   * `autoshorts/src-tauri/src/db.rs::replace_candidates` (persists candidates to SQLite).

8. **Candidate Selection & AutoClip Top-N Scoring:**
   * `autoshorts/src-tauri/src/scoring.rs::run_autoclip_scoring`
   * Performs second-pass LLM final score ranking and selects Top-N candidates for export.

9. **Render Pipeline Initialization:**
   * User clicks "Render" or auto-render fires.
   * `autoshorts/src-tauri/src/lib.rs::render_candidate_video`

10. **Render-Time Final Boundary Optimization:**
    * `autoshorts/src-tauri/src/boundary.rs::optimize_boundaries`
    * Trims conversational filler, repairs question lead-ins, and enforces authoritative payoff endpoints.

11. **Retention-Aware Smart Pacing (Pause Cutting):**
    * `autoshorts/src-tauri/src/pacing.rs::plan_smart_pacing_v2`
    * Runs LightGBM pause intelligence sidecar ([`pause_intelligence.py`](file:///d:/College/Autoshorts%2011.0/autoshorts/src-tauri/scripts/pause_intelligence.py)) to identify breath pauses and silence gaps for millisecond removal.

12. **Speaker Intelligence & Diarization Mapping:**
    * `autoshorts/src-tauri/src/speaker_intelligence.rs::SpeakerIntelligenceEngine::process_source_video`
    * Extracts speaker turns via `build_diarization_from_transcript_words` (or runs `speaker_diarization.py`).
    * Builds Host/Guest mapping via `build_speaker_map`.
    * Computes Re-ID gallery embeddings via `reid.py`.

13. **Smart Framing & Visual Subject Tracking (9:16 Vertical Reframing):**
    * `autoshorts/src-tauri/src/media.rs::run_smart_framing`
    * Invokes `autoshorts/src-tauri/scripts/speaker_tracker.py`.
    * Detects faces with OpenCV YuNet (`face_detection_yunet_2023mar.onnx`) or bodies with YOLO11 (`yolo11n.pt`).
    * Tracks visual subjects via BoT-SORT / ByteTrack using `ResolutionScaler`.
    * Solves camera modes (Solo Centered, DualFrame Vertical Stack, Reaction Cut).

14. **Caption Generation & Word-Level Highlighting:**
    * `autoshorts/src-tauri/src/captions.rs::generate_ass_subtitles`
    * Remaps word timings across paced intervals and compiles styled ASS subtitles (`Bhaukal`, `Bold`, `Minimal`, etc.).

15. **Final Video Compositing & Encoding:**
    * `autoshorts/src-tauri/src/media.rs::render_candidate_video_with_audio_track` OR `autoshorts/src-tauri/scripts/autoclip_studio/render.py`
    * Executes `ffmpeg` with hardware acceleration (NVENC / QuickSync / MediaFoundation fallback to libx264).
    * Composites smart crop, burned ASS subtitles, audio pacing cuts, and optional brand outro.
    * Outputs final `.mp4` 9:16 short and updates DB record via `db.update_candidate_render`.
