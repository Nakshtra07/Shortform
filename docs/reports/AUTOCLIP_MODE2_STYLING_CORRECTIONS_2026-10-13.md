# AutoClip Mode 2 Styling Corrections — Implementation & Verification Report

**Date:** 2026-10-13  
**Branch:** `feature/autoclip-scoring-topn`  
**Base HEAD:** `a171db6` (`feat: integrate AutoClip Presentation Mode 2 + watcher fix + styling audit`)  
**Workspace:** `D:\College\Autoshorts 11.0`  
**Document Status:** Complete & Verified  

---

## 1. Initial Git State

Prior to applying any changes, the repository was verified as clean at commit `a171db6`:
- **Current Branch:** `feature/autoclip-scoring-topn`
- **Tracking:** Up to date with `origin/feature/autoclip-scoring-topn`
- **HEAD Commit:** `a171db671ad1ee44fe5f5a8c9cfddc3be3132646`
- **Initial Working Tree:** Clean (`nothing to commit, working tree clean`)

---

## 2. Root Cause of Each Styling Gap Confirmed Against Current Source

### 2.1 GAP-01: Packaging Template Shadows Subtitle Look, Title Art Style, and Title Motion (CRITICAL)
- **Source Verification:** In `autoclip_studio/render.py` (lines 132–265):
  ```python
  packaged = draft.packaging is not None
  hook = "" if packaged else draft.hook
  ...
  elif packaged:
      built = packaging_render.scene_video_graph(draft, scene, i, ass_path, w, h)
  else:
      built = _build_filter(req, spec, ..., draft.subtitle_style)
  ...
  elif hook and i == 0 and draft.title_style in title_art.STYLES:
      # Render TitleArt overlay...
  ```
  When `draft.packaging` is not `None`:
  1. The renderer clears `hook = ""`.
  2. It enters `elif packaged:`, calling `packaging_render.scene_video_graph()`.
  3. `_build_filter()` is never called, so `draft.subtitle_style` (`clean`, `bold`, `box`, `accent`) is bypassed.
  4. The title overlay branch requires `hook and draft.title_style in STYLES`; because `hook` was wiped, title artwork (`comic`, `neon`, `arena`, etc.) and title motion are never rendered.
- **The Defect:** AutoShorts frontend `main.tsx` only offered `interview_zh` and `podcast_en`, with no option to select `none` (Standalone). The adapter therefore always instantiated a `Packaging` object, permanently shadowing the custom styling controls.

### 2.2 GAP-02: Interview Template Inherited Incompatible Platform Layout Defaults (HIGH)
- **Source Verification:** In `autoclip_adapter.py`, `layout_val` defaulted to `config.get("layout") or strat.layout`.
  - For `douyin`, `strat.layout` is `"blur"`.
  - For `youtube_shorts` and `tiktok`, `strat.layout` is `"crop"`.
- **The Defect:** AutoClip's original interview packaging (`packaging_render.py` lines 196–236) places a 4:3 speaker window (`1080x810`) at `y = 560` on a dark canvas, with pinned titles at the top (`y = 150, 300`) and subtitles at `y = 1348`. When paired with `strat.layout = "blur"` or `"crop"`, the video frame did not use the 4:3 window geometry, producing a blurred 9:16 background instead of the native AutoClip interview window.

### 2.3 GAP-03: Bilibili Landscape (16:9) Distorted by Vertical Portrait Packaging (HIGH)
- **Source Verification:** In `autoclip_studio/platform_strategy.py`, `bilibili` has dimensions 1920×1080 (landscape). However, `packaging_render.py` hardcodes `PlayResX: 1080, PlayResY: 1920` for its ASS canvas.
- **The Defect:** When a user selected Bilibili alongside `interview_zh` or `podcast_en`, the portrait ASS coordinate system was applied across a 1920×1080 frame, causing severe vertical stretching and subtitle displacement off-screen.

---

## 3. Files Changed and Purpose of Each Change

| File | Type | Purpose |
|---|---|---|
| `autoshorts/src-tauri/scripts/autoclip_adapter.py` | Python Adapter | Supported `template: "none"` (leaving `draft.packaging = None`), forced `layout = "window"` for portrait `interview_zh`, added guard co-opting portrait packaging to `none` on landscape platforms (`bilibili`), and maintained schema-safe layout coercion (`fit`, `crop`, `blur`, `window`). |
| `autoshorts/src-tauri/scripts/test_autoclip_adapter.py` | Python Tests | Added `TestBuildDraftAndSceneCorrections` test suite (14 new deterministic tests) covering Standalone `draft.packaging is None`, Interview `window` layout, Bilibili landscape guard, custom subtitle/title propagation, and schema validation. Updated existing test assertion to reflect `interview_zh` window layout. |
| `autoshorts/src/main.tsx` | React / TypeScript Frontend | Widened `AutoClipTemplate` type to include `"none"`; updated Setup Modal (Screen C) and Style Studio Drawer (Screen D/E) to expose `Standalone — Custom Title & Subtitles` alongside `Interview` and `Full Screen Podcast`; added visual indicators showing when custom subtitle/title controls are active vs template-managed; added landscape incompatibility notice for Bilibili; updated summary labels. |

---

## 4. Standalone Mode Activation Architecture

When the user selects **Standalone — Custom Title & Subtitles** (`template: "none"`):

1. **Frontend (`main.tsx`):**
   - Sets `template = "none"` (or `styleStudioTemplate = "none"`).
   - The UI displays an active badge: `Custom styling active: Subtitle Look, Title Art Style, and Title Motion below are applied to the output.`
   - Subtitle Look cards (`clean`, `bold`, `box`, `accent`) and Title Art buttons (`comic`, `neon`, `arena`, `editorial`, `pixel`, `frosted`, `plain`) are shown at full opacity with no inactive warning.
   - Tauri IPC sends `{"template": "none", "subtitle_style": "...", "title_style": "...", "title_motion": ...}` inside `presentation_config`.

2. **Adapter (`autoclip_adapter.py`):**
   - Reads `template_name = config.get("template")` (`"none"`).
   - Bypasses the packaging creation block: `packaging_obj = None`.
   - Populates `draft.packaging = None`, `draft.subtitle_style = subtitle_style`, `draft.title_style = title_style`, `draft.title_motion = bool(title_motion)`.

3. **Renderer (`autoclip_studio/render.py`):**
   - `packaged = draft.packaging is not None` evaluates to `False`.
   - `hook = draft.hook` is preserved (not wiped).
   - Executes `else: built = _build_filter(...)` using `draft.subtitle_style`, invoking `publish_export.py` to burn clean/bold/box/accent SRT subtitles via libass.
   - Executes `elif hook and i == 0 and draft.title_style in title_art.STYLES:` to render the PIL high-resolution title card (inputs 1:v / 2:v in FFmpeg) with optional 180ms dynamic sliding motion.

---

## 5. Interview Window Layout Correction Architecture

When the user selects **Interview** (`template: "interview_zh"`):

1. **Configuration Resolution:**
   - In `autoclip_adapter.py`:
     ```python
     if template_name == "interview_zh" and strat.aspect == "portrait":
         layout_val = "window"
     ```
   - For Douyin (`strat.layout = "blur"`), YouTube Shorts (`"crop"`), or TikTok (`"crop"`), `layout_val` is overridden to `"window"`.
2. **Draft Model:**
   - `draft.layout = "window"`.
   - `packaging_obj` is instantiated with `template = "interview_zh"`.
3. **Execution Pipeline:**
   - `auto_frame(video_path, draft, src_w, src_h)` detects faces and positions the 4:3 speaker crop window at `y = 560`.
   - `packaging_render.scene_ass` places top title lines at `y = 150, 300`, progress bar at `y = 1370`, and captions pinned below the speaker window at `y = 1348`.

---

## 6. Landscape Canvas Compatibility Architecture (Bilibili 16:9)

When the user selects **Bilibili** (`platform_strategy: "bilibili"`):

1. **Geometry & Aspect Resolution:**
   - `strat.aspect` is `"landscape"` (1920×1080 canvas, 16:9).
2. **Incompatibility Guard:**
   - In `autoclip_adapter.py`:
     ```python
     if strat.aspect == "landscape" and template_name in ("interview_zh", "podcast_en"):
         logger.warning(
             "[autoclip_adapter] Landscape platform '%s' is incompatible with portrait "
             "packaging template '%s'; falling back to standalone (no packaging).",
             strategy_id,
             template_name,
         )
         template_name = "none"
     ```
   - If a portrait packaging template was selected or defaulted, the adapter logs a diagnostic warning and coerces `template_name` to `"none"`.
   - `draft.packaging` is set to `None`.
   - The video is rendered via the standalone landscape pipeline using AutoClip's landscape subtitle formatting (1920×1080 coordinates) rather than distorted 1080×1920 portrait ASS scripts.
3. **Frontend Communication:**
   - When Bilibili is active and a portrait template is chosen, the UI informs the user:
     `Bilibili is landscape (16:9). Interview and Podcast are portrait-only templates. The renderer will automatically fall back to Standalone mode for this combination.`

---

## 7. Platform Strategy to Presentation Style Mapping

| Presentation Preset | Underlying Template ID | Allowed Canvas Aspects | Resulting Layout | Subtitle Engine | Title Art & Motion |
|---|---|---|---|---|---|
| **Interview** | `interview_zh` | Portrait (9:16) | `window` (4:3 speaker window at y=560) | Packaging ASS (`Caption` style at y=1348) | Pinned top titles (Noto Sans SC Thin at y=150/300) |
| **Full Screen Podcast** | `podcast_en` | Portrait (9:16) | `crop` (Face-tracking 9:16 crop) | Dynamic word pop karaoke (`Words` at y=1400) | Opening hook card at y=250 (first 2.8s) |
| **Standalone — Custom Title & Subtitles** | `none` | Portrait (9:16), Landscape (16:9), Original | Platform default (`blur`, `crop`, `fit`) | libass SRT (`clean`, `bold`, `box`, `accent`) | PIL TitleArt (`comic`, `neon`, `arena`, etc.) + 180ms slide |

---

## 8. Offline Verification Test Results

All tests were executed locally in the offline environment with zero network calls and zero dependency installations.

### 8.1 AutoClip Adapter Test Suite (`test_autoclip_adapter.py`)
- **Command:** `& "d:\College\Autoshorts 11.0\.venv\Scripts\python.exe" -m pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py -v`
- **Result:** **50 passed in 16.52s** (36 original tests + 14 new tests)
  - `TestBuildDraftAndSceneCorrections::test_standalone_template_none_sets_packaging_none`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_interview_zh_sets_packaging`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_podcast_en_sets_packaging`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_interview_zh_forces_window_layout_for_douyin`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_interview_zh_forces_window_layout_for_youtube_shorts`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_podcast_en_preserves_crop_layout_for_tiktok`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_bilibili_interview_zh_coerced_to_standalone`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_bilibili_podcast_en_coerced_to_standalone`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_bilibili_standalone_is_accepted`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_standalone_subtitle_style_reaches_draft`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_standalone_title_style_reaches_draft`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_standalone_title_motion_reaches_draft`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_layout_none_coerced_to_fit_for_draft_validation`: **PASSED**
  - `TestBuildDraftAndSceneCorrections::test_invalid_layout_coerced_to_fit`: **PASSED**

### 8.2 Challenger 2 Python Test Suites (`test_m1_challenger2_suite.py`, `test_m5_challenger2_suite.py`)
- **Command:** `& "d:\College\Autoshorts 11.0\.venv\Scripts\python.exe" -m pytest autoshorts/src-tauri/scripts/test_m1_challenger2_suite.py autoshorts/src-tauri/scripts/test_m5_challenger2_suite.py -v`
- **Result:** **57 passed, 78 subtests passed in 118.22s (0:01:58)**

### 8.3 Rust Library Test Suite
- **Command:** `cargo test -p autoshorts --lib -j 2`
- **Result:** **556 passed, 0 failed, 3 ignored, finished in 14.29s**

### 8.4 Frontend Production Build
- **Command:** `npm run build` (in `autoshorts/`)
- **Result:** **Built in 18.43s, 0 TypeScript errors, 0 Vite errors**
  - `dist/assets/index-C8yHQuS4.js`: 310.13 kB
  - `dist/assets/index-cTVW0sQA.css`: 66.47 kB

---

## 9. Non-Regression and Safety Verifications

### 9.1 Mode 1 Native Presentation Isolation
- **Verification:** Inspected `autoshorts/src-tauri/src/lib.rs` (lines 2343–2420).
  - Mode 1 is dispatched when `project.presentation_mode` is `None` or `"autoshorts"`.
  - Mode 1 continues to invoke `speaker_tracker.py`, `pacing.rs`, Adaptive Framing (two-person midpoint retention), and native kinetic ASS subtitle presets without executing any AutoClip Studio code.
  - Mode 2 (`autoclip`) fails closed: when `media::render_autoclip_clip` returns an error, the clip status is updated to `"error"` with explicit diagnostics, never silently falling back to Mode 1.

### 9.2 Scoring Backend Independence
- **Verification:** Inspected `autoshorts/src-tauri/src/lib.rs` (`generate_candidates_impl`, lines 818–860).
  - Scoring backend authority is resolved strictly through `scoring_mode` (`"legacy"` vs `"autoclip"`).
  - The function does not read or depend upon `presentation_mode`, `template`, or Style Studio configuration.
  - Switching between AutoClip presentation presets does not trigger candidate generation, rescoring, or external API calls.

### 9.3 Tauri Dev Watcher Rebuild Loop Fix Preservation
- **Verification:** Inspected `autoshorts/src-tauri/scripts/autoclip_adapter.py` (`setup_data_directory`, lines 198–214).
  - AutoClip runtime data continues to be routed via `AUTOCLIP_DATA_DIR` env var to `%LOCALAPPDATA%\autoshorts\autoclip_data` (or OS temp directory).
  - No runtime files, SRT subtitles, or project metadata are written inside `src-tauri/scripts/autoclip_studio/data/`.
  - Tested and confirmed via `test_default_data_directory_fallback_outside_src_tauri` which passed.

---

## 10. Unsupported Combinations and Documented Limitations

1. **HTML Packaging Templates (`editorial`, `street`):**
   - Upstream AutoClip features HTML/DOM capture templates using Playwright / headless Chromium. These remain disabled to preserve 100% offline desktop stability without bundling a headless browser runtime.
2. **Multi-Speaker DualFrame in Mode 2:**
   - Multi-speaker stacked framing (DualFrame) is an AutoShorts Mode 1 feature. AutoClip Mode 2 uses single-person optical-flow/face tracking with shot-segment cuts or blurred fitting. Mode 2 does not support DualFrame.
3. **Landscape Template (`template = "landscape"`):**
   - Upstream AutoClip contains references to a `"landscape"` template in `models.py`. However, the sidecar renderer currently handles landscape via standalone ASS subtitle rendering. Standalone mode (`template: "none"`) is the verified, reliable mechanism for landscape output on Bilibili.

---

## 11. Final Git Status

The working tree has been preserved without staging, committing, pushing, or merging:

```
$ git status --short
 M autoshorts/src-tauri/scripts/autoclip_adapter.py
 M autoshorts/src-tauri/scripts/test_autoclip_adapter.py
 M autoshorts/src/main.tsx
?? docs/reports/AUTOCLIP_MODE2_STYLING_CORRECTIONS_2026-10-13.md
```

All 4 fixes (Fix A, Fix B, Fix C, Fix D) are verified, covered by deterministic offline tests, and ready for review.
