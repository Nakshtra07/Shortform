# AutoClip Presentation Mode 2 Caption Styling & Streamlining Spec

**Date:** 2026-10-16  
**Status:** Approved  
**Topic:** Mode 2 Caption Styling Streamlining & Template Removal  
**Target:** AutoShorts 11.0 (`autoshorts/src/main.tsx`, `autoclip_adapter.py`, `publish_export.py`, `packaging_render.py`)

---

## 1. Objective

Streamline AutoClip Presentation Mode 2 by completely eliminating the complex template packaging feature (`Interview` and `Full Screen Podcast`) and Title Art styles, leaving:
1. **Platform Strategy** (Douyin, TikTok, YouTube Shorts, Bilibili, Xiaohongshu) to control delivery canvas resolution, aspect ratio, and base framing (crop vs. blur vs. fit).
2. **Subtitle Look** (`clean`, `bold`, `box`, `accent`) as the primary styling control.
3. **Standalone Presentation** (`template: "none"`, `packaging: None`, `title_style: "plain"`) as the permanent, reliable default execution path in Mode 2.

This completely resolves the template-shadowing defect where Subtitle Look selections were ignored, and guarantees that every subtitle selection immediately and predictably renders in output videos with the bundled font and proper scaling.

---

## 2. Architectural Design

```
+---------------------------------------------------------------+
|                      AutoShorts Frontend UI                   |
|                  (main.tsx: Modal & Style Studio)             |
+---------------------------------------------------------------+
       |                                           |
       | 1. Platform Strategy                      | 2. Subtitle Look
       |    • TikTok 9:16 (Crop)                   |    • Clean (White, 2px outline)
       |    • YouTube Shorts 9:16 (Crop)           |    • Bold (Large bold white)
       |    • Douyin 9:16 (Blur)                   |    • Box (Dark card box)
       |    • Xiaohongshu 9:16 (Blur)              |    • Accent (Yellow accent)
       |    • Bilibili 16:9 (Fit)                  |
       v                                           v
+---------------------------------------------------------------+
|               JSON presentation_config Payload                |
|  { platform, subtitle_style, template: "none", title_style }  |
+---------------------------------------------------------------+
                               |
                               v
+---------------------------------------------------------------+
|                 autoclip_adapter.py (Backend)                 |
|  • Resolves strategy (aspect, layout: crop/blur/fit)          |
|  • Sets draft.packaging = None (Standalone path)              |
|  • Sets draft.subtitle_style = selected style                 |
|  • Sets draft.title_style = "plain", title_motion = False     |
+---------------------------------------------------------------+
                               |
                               v
+---------------------------------------------------------------+
|           FFmpeg Subtitle Filter (publish_export.py)          |
|  • subtitles='input.srt':fontsdir='...':force_style='...'     |
|  • FontName: Noto Sans SC Thin (bundled OFL font)             |
|  • Proportioned portrait scaling (factor: 0.72)               |
+---------------------------------------------------------------+
```

---

## 3. Detailed Component Changes

### 3.1 Frontend (`autoshorts/src/main.tsx`)

#### A. Initial Setup Modal (`showStyleModal` / Section 2)
1. **Keep Platform Strategy**: Display the 5 platform cards (`douyin`, `tiktok`, `youtube_shorts`, `bilibili`, `xiaohongshu`).
2. **Keep & Elevate Subtitle Look**: Display the 4 Subtitle Look cards (`clean`, `bold`, `box`, `accent`) with full opacity and interactive selection.
3. **Remove**:
   - The Title Art Style selection grid (`comic`, `neon`, `arena`, `editorial`, `pixel`, `frosted`, `plain`).
   - The Title Motion checkbox (`Enable Title Motion`).
   - The Presentation Style template buttons (`Interview`, `Full Screen Podcast`, `Standalone`).
   - The "template-managed: inactive" warning banners.
4. **Project Creation Payload**:
   ```typescript
   presentation_config: JSON.stringify({
     platform: platformStrategy,
     platform_strategy: platformStrategy,
     subtitle_style: subtitleLook,
     subtitleLook: subtitleLook,
     template: "none",
     title_style: "plain",
     title_motion: false,
   })
   ```

#### B. Style Studio Drawer (`styleStudioOpen`)
1. **Keep Platform Strategy**: Display the 5 platform option cards.
2. **Keep & Elevate Subtitle Look**: Display the 4 subtitle cards with full opacity and active selection indicator.
3. **Remove**:
   - Title Art Style chip list.
   - Title Motion checkbox and Presentation Style template chips.
   - "Template-managed" disclaimer notes.
4. **Summary Card**:
   - Shows "Platform" and "Subtitle Look".
   - Removes "Template" row.
5. **Re-render Payload**:
   ```typescript
   presentation_config: JSON.stringify({
     platform: styleStudioPlatformStrategy,
     platform_strategy: styleStudioPlatformStrategy,
     subtitle_style: styleStudioSubtitleLook,
     subtitleLook: styleStudioSubtitleLook,
     template: "none",
     title_style: "plain",
     title_motion: false,
   })
   ```

---

### 3.2 Backend Adapter (`autoclip_adapter.py`)

1. **Default Template**: Change default template resolution from `strat.template` to `"none"`:
   ```python
   template_name = config.get("template") or "none"
   ```
2. **Title Art Default**: Set `title_style = config.get("title_style") or "plain"` and `title_motion = bool(config.get("title_motion", False))`.
3. **Subtitle Style**:
   ```python
   subtitle_style = (
       config.get("subtitle_style")
       or config.get("subtitleLook")
       or "clean"
   )
   ```
4. **Packaging Elimination**: Since `template_name == "none"`, `draft.packaging` remains `None`. No packaging cues or templates are built.

---

### 3.3 Font & Rendering Fixes (Already Applied & Verified)

1. **`packaging_render.py`**:
   `FONT_DIR` points to `Path(__file__).resolve().parent / 'assets' / 'fonts'`.
2. **`publish_export.py`**:
   - `subtitles` filter receives `:fontsdir='...'`.
   - `FontName` set to `Noto Sans SC Thin`.
   - Portrait font scaling factor set to `0.72` for legible mobile caption height (~75–90px).

---

## 4. Verification & Testing

1. **Unit & Integration Tests**:
   - Run `pytest autoshorts/src-tauri/scripts/test_autoclip_adapter.py`.
   - Update tests that previously expected templates as defaults to reflect the new `"none"` / Standalone default.
2. **Frontend Build**:
   - Run `npm run build` in `autoshorts` to confirm zero TypeScript / Vite compilation errors.
3. **Interactive Local Renders**:
   - Render test clips with different subtitle looks (`clean`, `box`, `accent`) and verify that each outputs distinct styling without errors.
