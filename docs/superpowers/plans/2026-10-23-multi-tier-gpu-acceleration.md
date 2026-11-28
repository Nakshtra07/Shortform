# Multi-Tier GPU Acceleration Implementation Plan

AutoShorts 11.0 GPU acceleration across Video Export Rendering, Face & Speaker AI Tracking, and Scene Intelligence Pre-Warming with multi-tier fail-safe fallbacks.

- **Spec Document:** [`docs/superpowers/specs/2026-10-23-multi-tier-gpu-acceleration-design.md`](file:///d:/College/Autoshorts%2011.0/docs/superpowers/specs/2026-10-23-multi-tier-gpu-acceleration-design.md)
- **Target Hardware:** NVIDIA GeForce GTX 1650 (4 GB VRAM) + AMD Ryzen 5 5600H CPU

---

## Proposed Changes

### 1. Multi-Tier Video Export (`media.rs`)
- In `autoshorts/src-tauri/src/media.rs`:
  - Define `VideoEncoderTier`:
    - `Nvenc`: `-c:v h264_nvenc -preset p5 -rc vbr -cq 19 -b:v 0`
    - `MediaFoundation`: `-c:v h264_mf -b:v 4500k`
    - `Libx264`: `-c:v libx264 -preset medium -crf 16`
  - Implement `probe_and_select_encoder()`: Tests hardware encoder initialization with an instant probe or tries Tier 1 $\rightarrow$ Tier 2 $\rightarrow$ Tier 3 fallback during render execution.
  - Cache the active working encoder in a thread-safe `OnceCell` / static so subsequent renders skip probing.

### 2. PyTorch CUDA AI Tracking (`.venv`, `reid.py`, `speaker_tracker.py`)
- Install `torch` and `torchvision` with CUDA 12.1 (`cu121`) in `d:\College\Autoshorts 11.0\.venv`.
- Add explicit `torch.cuda.OutOfMemoryError` defense in `reid.py` and `speaker_tracker.py` so that if VRAM ever runs out, inference falls back to CPU for that frame without failing the tracking run.

### 3. Scene Intelligence Pre-Warming (`lib.rs`, `scene_intelligence.rs`)
- In `autoshorts/src-tauri/src/lib.rs`:
  - In `generate_transcription()`, right after Deepgram returns the transcript, launch a detached background worker (`tokio::task::spawn_blocking`) to run `SceneIntelligenceEngine::process_source(&source_path)`.
  - The scene detector saves cut boundaries into `pyscenes_<hash>.json`.
  - When the user later clicks "Render" or "Cut", `lib.rs` line 2744 hits `load_cache(&source_hash)` in `0.00ms (`CACHE HIT`)`, eliminating the 10–15 minute rendering freeze.

---

## Tasks

### Task 1: Multi-Tier Video Encoder in `media.rs` (TDD)
1. Write failing unit tests in `media.rs`:
   - `test_video_encoder_tier_cli_args()`
   - `test_encoder_fallback_sequence()`
2. Run test to verify failure: `cargo test -p autoshorts --lib -j 2 -- media::tests::test_video_encoder`
3. Implement `VideoEncoderTier` and encoder selection in `media.rs`.
4. Re-run tests to verify pass: `cargo test -p autoshorts --lib -j 2 -- media::tests::test_video_encoder`

### Task 2: PyTorch CUDA Installation & AI Tracking Defense
1. Install `torch` and `torchvision` with `cu121` in `.venv`.
2. Verify CUDA device detection via python:
   `python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"`
3. Add OOM try-catch fallback in `reid.py` and `speaker_tracker.py`.
4. Run Re-ID verification test on GPU:
   `pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py`

### Task 3: Scene Intelligence Background Pre-Warming in `lib.rs`
1. Add background pre-warming spawn in `lib.rs` inside `generate_transcription()`.
2. Add unit test in `scene_intelligence.rs` validating background dispatch and cache behavior.
3. Run test: `cargo test -p autoshorts --lib -j 2 -- scene_intelligence::tests`

### Task 4: Small Video Render & Tracker Verification on GPU (Pre-Flight Requirement)
1. Run a real 10-second vertical 9:16 render of `clip-01_flat.mp4` through the accelerated pipeline.
2. Measure:
   - FPS & speedup vs CPU baseline.
   - Low CPU utilization (< 25%).
   - GPU utilization in `nvidia-smi`.
   - Output video playback, audio sync, and visual sharpness.

### Task 5: Full Regression Testing & Summary Report
1. Run full Rust test suite: `cargo test -p autoshorts --lib -j 2`
2. Run full Python test suite: `pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py`
3. Verify Vite frontend build: `npm run build` in `autoshorts`
4. Produce final comprehensive summary report detailing what was implemented across all three GPU targets.
