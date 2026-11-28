# AutoClip Presentation Mode 2 Caption Styling & Streamlining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Streamline AutoClip Mode 2 by eliminating packaging templates (`Interview` and `Podcast`) and Title Art styles, locking Standalone mode as default so Subtitle Look (`clean`, `bold`, `box`, `accent`) and Platform Strategy work 100% reliably.

**Architecture:** Frontend (`main.tsx`) strips template and title art controls, leaving Platform Strategy and Subtitle Look prominent and active. Backend adapter (`autoclip_adapter.py`) enforces `template: "none"` and `title_style: "plain"` by default with zero packaging models created, routing all renders through standalone FFmpeg subtitle rendering with verified fonts and scaling.

**Tech Stack:** React, TypeScript, Python 3.12, FFmpeg, libass, pytest

## Global Constraints
- Preserve Mode 1 (AutoShorts Native) 100% untouched — zero changes to Mode 1 pipelines or presets.
- Zero billable API calls (no LLM, translation, or transcription calls).
- Keep all existing offline tests passing (`cargo test -p autoshorts --lib -j 2`, `npm run build`, `pytest`).
- Output files must be verified offline.

---

### Task 1: Backend Adapter Standalone Default & Test Updates in `autoclip_adapter.py`

**Files:**
- Modify: `autoshorts/src-tauri/scripts/autoclip_adapter.py`
- Modify: `autoshorts/src-tauri/scripts/test_autoclip_adapter.py`

**Interfaces:**
- Consumes: `presentation_config` payload dictionary from Rust IPC.
- Produces: `Draft` with `packaging = None`, `title_style = "plain"`, `subtitle_style = <chosen_look>`.

- [ ] **Step 1: Write/Update test for standalone default in test_autoclip_adapter.py**
```python
def test_default_template_is_standalone_none():
    payload = _minimal_payload(strategy="douyin")
    draft, scene, strat = build_draft_and_scene(payload, [])
    assert draft.packaging is None, "Default template in Mode 2 must be standalone none"
    assert draft.title_style == "plain"
    assert draft.subtitle_style == "clean"
```

- [ ] **Step 2: Run test to verify behavior**
Run: `& "d:\College\Autoshorts 11.0\.venv\Scripts\python.exe" -m pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py -k test_default_template_is_standalone_none`

- [ ] **Step 3: Update autoclip_adapter.py to enforce standalone none by default**
In `build_draft_and_scene`:
```python
template_name = config.get("template") or "none"
# Only build Packaging if explicitly requested as interview_zh or podcast_en
if template_name in ("interview_zh", "podcast_en"):
    ...
```

- [ ] **Step 4: Run full adapter test suite**
Run: `& "d:\College\Autoshorts 11.0\.venv\Scripts\python.exe" -m pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py`
Expected: 50+ passed.

---

### Task 2: Frontend UI Streamlining in `main.tsx`

**Files:**
- Modify: `autoshorts/src/main.tsx:2550-2720` (Style Studio Drawer Mode 2 section)
- Modify: `autoshorts/src/main.tsx:3110-3260` (Initial Setup Modal Screen C Mode 2 section)

**Interfaces:**
- Consumes: React component state for `platformStrategy`, `subtitleLook`, `styleStudioPlatformStrategy`, `styleStudioSubtitleLook`.
- Produces: Clean UI displaying only Platform Strategy and Subtitle Look, sending `template: "none"`, `title_style: "plain"`, `title_motion: false` in `presentation_config`.

- [ ] **Step 1: Clean up Setup Modal (Screen C) Mode 2 controls**
Remove Title Art Style, Title Motion checkbox, Presentation Style buttons, and "inactive — template-managed" warning text. Display Platform Strategy and Subtitle Look as active and primary. Ensure `presentation_config` payload includes `template: "none"`, `title_style: "plain"`, `title_motion: false`.

- [ ] **Step 2: Clean up Style Studio Drawer (Screen D/E) Mode 2 controls**
Remove Title Art Style chip list, Title Motion, Presentation Style buttons, and "Template-managed" disclaimer notes. Display Platform Strategy and Subtitle Look prominently. Update summary card. Ensure restyle payload includes `template: "none"`, `title_style: "plain"`, `title_motion: false`.

- [ ] **Step 3: Verify TypeScript compilation and Vite build**
Run: `npm run build` in `autoshorts`
Expected: Vite build succeeds with 0 errors.

---

### Task 3: Verification & Local Render Validation

**Files:**
- Test: `autoshorts/src-tauri/scripts/test_autoclip_adapter.py`
- Test: Local render test across subtitle styles (`clean`, `box`, `accent`)

**Interfaces:**
- Consumes: Updated adapter and UI.
- Produces: Verified rendering of custom Subtitle Looks without template shadowing.

- [ ] **Step 1: Run complete Rust and Python test suites**
Run:
- `& "d:\College\Autoshorts 11.0\.venv\Scripts\python.exe" -m pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py`
- `cargo test -p autoshorts --lib -j 2` in `autoshorts/src-tauri`
Expected: All tests pass.

- [ ] **Step 2: Render verification of Subtitle Looks**
Render a test clip using `autoclip_adapter.run_adapter` with `template: "none"` and `subtitle_style: "accent"` and verify the yellow accent subtitle is generated.
