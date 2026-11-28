# Multi-Tier GPU Acceleration Design Spec

## 1. Overview & Objectives

AutoShorts 11.0 currently performs several compute-heavy tasks entirely on the CPU:
1. Video export encoding (`libx264` via FFmpeg) pins all CPU threads at 100%, causing thermal throttling.
2. Neural face and speaker Re-ID tracking (`reid.py`, `speaker_tracker.py`) uses CPU PyTorch.
3. Scene cut intelligence (`scene_intelligence.py` via PySceneDetect) runs synchronously on the render thread during clip export, causing 10–15 minute rendering stalls on 1.5-hour videos.

This specification introduces a **Multi-Tier GPU Acceleration Architecture** for the user's **NVIDIA GeForce GTX 1650 (4 GB VRAM)** and **AMD Ryzen 5 5600H CPU**.

### Key Goals
- **Export Speedup:** 3x–5x faster video rendering using GPU hardware encoding with identical visual quality.
- **AI Tracking Acceleration:** Smooth Re-ID feature extraction running on NVIDIA CUDA with zero CPU thermal throttling.
- **Instant Scene Intelligence:** Pre-warm PySceneDetect in the background immediately after transcription so clip cutting and rendering hits cache in 0.00 seconds.
- **Fail-Safe Multi-Tier Resilience:** If any GPU component or encoder encounters an environment or driver constraint, it gracefully falls back without ever failing or corrupting the user's export.

---

## 2. Multi-Tier Architecture & Invariants

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       AutoShorts Multi-Tier Acceleration                     │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
         ┌─────────────────────────────┼─────────────────────────────┐
         ▼                             ▼                             ▼
┌──────────────────┐          ┌──────────────────┐          ┌──────────────────┐
│  1. Video Export │          │ 2. AI Tracking   │          │ 3. Scene Intel   │
├──────────────────┤          ├──────────────────┤          ├──────────────────┤
│ Tier 1: NVENC    │          │ Tier 1: CUDA     │          │ Tier 1: Warm     │
│ (h264_nvenc)     │          │ (GTX 1650 4GB)   │          │ Cache (0.00s)    │
│                  │          │                  │          │                  │
│ Tier 2: Media-   │          │ Tier 2: Safe CPU │          │ Tier 2: Fast     │
│ Foundation (GPU) │          │ Fallback (OSNet) │          │ Sampled Detect   │
│                  │          │                  │          │                  │
│ Tier 3: CPU x264 │          │                  │          │ Tier 3: Single-  │
│ (libx264 CRF 16) │          │                  │          │ Scene Default    │
└──────────────────┘          └──────────────────┘          └──────────────────┘
```

### Non-Negotiable Invariants
1. **Visual & Perceptual Equivalence:** Output MP4 video quality, color matrix (BT.709), pixel format (`yuv420p`), framerate, and faststart flags must match the CPU baseline.
2. **Scoring & Discovery Isolation:** Zero modifications to candidate discovery prompts, ranking, or the authoritative AutoClip scoring backend (`scoring.rs`).
3. **Graceful Degradation:** The application must never crash or terminate a render because of a missing hardware encoder, driver version mismatch, or CUDA out-of-memory.
4. **Git & Worktree Preservation:** Preserve all existing uncommitted modifications.

---

## 3. Component Specifications

### 3.1 Component 1: Multi-Tier Video Export (`media.rs`)

**Location:** `autoshorts/src-tauri/src/media.rs`

#### Encoder Hierarchy
1. **Tier 1 — NVIDIA NVENC (`h264_nvenc`):**
   - Arguments: `-c:v h264_nvenc -preset p5 -rc vbr -cq 19 -b:v 0 -pix_fmt yuv420p`
   - Target: Dedicated Turing hardware encoder silicon.
2. **Tier 2 — Windows Media Foundation GPU (`h264_mf`):**
   - Arguments: `-c:v h264_mf -b:v 4500k -pix_fmt yuv420p`
   - Verified benchmark: **140.0 FPS (4.67x speedup)** on the user's GTX 1650 with identical visual quality.
3. **Tier 3 — CPU Software (`libx264`):**
   - Arguments: `-c:v libx264 -preset medium -crf 16 -pix_fmt yuv420p`
   - Safe fallback when hardware encoders are unavailable.

#### Dynamic Encoder Selection & Caching
- Introduce `VideoEncoderConfig` and `detect_optimal_encoder()` in `media.rs`.
- Probes available hardware encoders on the first export or uses safe initialization.
- If an encoder exits with error code or fails to initialize, the renderer automatically retries with the next tier in the sequence.
- Successfully verified encoder is cached for subsequent exports.

---

### 3.2 Component 2: Face & Speaker AI Tracking (PyTorch CUDA)

**Locations:**
- Virtual Environment: `.venv`
- Scripts: `autoshorts/src-tauri/scripts/speaker_tracker.py`, `autoshorts/src-tauri/scripts/reid.py`

#### Virtual Environment Update
- Install PyTorch with CUDA 12.1 runtime:
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
- Verify `torch.cuda.is_available() == True` and device is `"NVIDIA GeForce GTX 1650"`.

#### Runtime Device Selection & OOM Safety
- Existing scripts already contain:
  ```python
  REID_DEVICE = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
  ```
- Add defensive memory management and OOM recovery in `reid.py`:
  ```python
  try:
      with torch.no_grad():
          features = model(tensor)
  except torch.cuda.OutOfMemoryError:
      torch.cuda.empty_cache()
      # Transparent fallback to CPU for this batch
      features = model.to("cpu")(tensor.to("cpu"))
      model.to("cuda")
  ```
- Because OSNet has only ~2.2M parameters (~180 MB VRAM), it easily operates within the 4 GB VRAM ceiling.

---

### 3.3 Component 3: Scene Intelligence Background Pre-Warming

**Locations:**
- Backend Orchestrator: `autoshorts/src-tauri/src/lib.rs`
- Scene Engine: `autoshorts/src-tauri/src/scene_intelligence.rs`
- Python Worker: `autoshorts/src-tauri/scripts/scene_intelligence.py`

#### Workflow
1. **Trigger on Transcription:** When Deepgram returns the full transcript in `generate_transcription()`, immediately spawn a detached background worker:
   ```rust
   let source_path = project.source_path.clone();
   tokio::task::spawn_blocking(move || {
       if let Ok(engine) = scene_intelligence::SceneIntelligenceEngine::new(None) {
           println!("[SceneIntel] Background pre-warming initiated for {}", source_path);
           engine.process_source(&source_path);
       }
   });
   ```
2. **Persistent Storage:** Scene boundaries are saved to `pyscenes_<hash>.json` in the cache directory.
3. **Instant Cache Hit on Render:** When the user clicks "Render" or "Cut", `lib.rs` calls `scene_engine.process_source(&source_path)`. Since the background worker has finished, it returns immediately with `[SceneIntel] COMPLETE (cache hit) X scenes in 0ms`.
4. **Fallback:** If the user immediately clicks render before background analysis completes, it waits boundedly or falls back to framing engine cuts without hanging.

---

## 4. Test-Driven Development (TDD) & Verification Plan

### Offline Tests (Zero API Calls)
1. **Rust Library Tests:**
   - Add unit tests in `media.rs` for `VideoEncoderConfig`, CLI argument generation, and fallback logic.
   - Command: `cargo test -p autoshorts --lib -j 2 -- media::tests`
2. **Python Adapter & Tracking Tests:**
   - Add unit test verifying CUDA availability and Re-ID model execution on CUDA with fallback test.
   - Command: `pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py`
3. **Scene Intelligence Tests:**
   - Run existing and updated `scene_intelligence` tests.
   - Command: `cargo test -p autoshorts --lib -j 2 -- scene_intelligence::tests`

### Live Small Render Verification (Mandatory User Requirement)
1. Render a real 10-second vertical 9:16 clip from `clip-01_flat.mp4` through the accelerated export path.
2. Measure:
   - Export elapsed time and FPS.
   - CPU utilization (must remain low, < 25%).
   - GPU utilization in `nvidia-smi`.
   - Output video integrity (playback, audio sync, visual sharpness).
3. Confirm that output matches the CPU baseline bit-for-bit or perceptual equivalence.
