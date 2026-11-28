# YouTube Audio Track Selector Specification

## 1. Overview
When importing YouTube videos that feature YouTube's Multi-Language Audio Tracks (e.g. Hindi original audio + English/Spanish dubs), `yt-dlp` currently defaults to the highest bitrate audio or English default, overwriting the creator's original language.

This feature adds:
1. Automatic detection of original and dubbed audio tracks via `yt-dlp --dump-json`.
2. An interactive Audio Track selector dropdown in the "Import from YouTube" modal, defaulting to the original audio track.
3. Explicit audio format downloading via `--format "bestvideo+<audio_format_id>/bestvideo+bestaudio"`.
4. Cache naming isolation so distinct audio tracks do not overwrite or reuse each other's cache files.

---

## 2. Architecture & Data Model

### Data Structures (`youtube.rs`)
```rust
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioTrackInfo {
    pub format_id: String,
    pub language: Option<String>,
    pub language_name: String,
    pub format_note: Option<String>,
    pub is_original: bool,
    pub bitrate_kbps: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct YoutubeProbeResult {
    pub is_safe: bool,
    pub license: Option<String>,
    pub title: Option<String>,
    pub duration: Option<f64>,
    pub audio_tracks: Vec<AudioTrackInfo>,
    pub default_audio_format_id: Option<String>,
}
```

### Parsing Logic
- Identify audio formats where `vcodec == "none"` and `acodec != "none"` (ignoring storyboard/mhtml).
- Group and deduplicate by language code / track note, retaining the highest quality stream per language.
- Mark `is_original: true` if `format_note` contains `"original"`, if `language_preference >= 0`, or if matching video's native language.
- Sort tracks with original audio first, followed by others alphabetically.

### Download Command (`download_youtube_video`)
- Accept `audio_format_id: Option<String>`.
- In `download_video`:
  - When `audio_format_id` is supplied:
    Format string: `bestvideo+{id}/bestvideo+bestaudio`
  - When `None`:
    Format string: `bestvideo+bestaudio[format_note*=original]/bestvideo+bestaudio`
  - Cache file key incorporates the audio tag/format ID (e.g., `AutoShorts_{vid}_{audio_tag}.mp4`) to avoid stale language cache collisions.

### Tauri Commands (`lib.rs`)
- `probe_youtube_video(url, browser, cookies_path) -> Result<YoutubeProbeResult, String>`
- `download_youtube_video(url, audio_format_id, browser, cookies_path) -> Result<String, String>`

### Frontend UI (`main.tsx`)
- In "Import from YouTube" modal:
  - Step 1: User enters URL and clicks "Check Video".
  - Step 2: Probes video. If multiple audio tracks exist:
    - Display `<select>` with available audio tracks:
      `[ ⭐ Hindi (Original) [Recommended] ▼ ]`
      `  English (Dubbed)`
      `  Spanish (Dubbed)`
    - Pre-selected to `default_audio_format_id` (the original track).
  - Step 3: User clicks "Download Video", which passes the chosen `audio_format_id`.

---

## 3. Test-Driven Development Plan
1. **Unit Tests in `youtube.rs`**:
   - `test_parse_audio_tracks_multi_language`: test parsing formats containing Hindi (original) and English (dubbed). Verify original flag and ordering.
   - `test_parse_audio_tracks_single_track`: test standard video with single audio track.
   - `test_format_selector_with_audio_track`: verify custom format string generation when `audio_format_id` is provided.
2. **IPC Integration**:
   - Verify `probe_youtube_video` and `download_youtube_video` signatures.
3. **Frontend Build**:
   - Confirm TypeScript and Vite build pass with 0 errors.
