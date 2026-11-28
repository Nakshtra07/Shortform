-- ============================================================================
-- MOVIE INTELLIGENCE ENGINE: PRODUCTION SQLITE DDL (4:3 & 3:4 VIEWPORT MODEL)
-- ============================================================================
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = MEMORY;
PRAGMA foreign_keys = ON;

-- 1. Movie Projects & Active Widescreen Canvas Metadata
CREATE TABLE IF NOT EXISTS movie_projects (
    movie_id            TEXT PRIMARY KEY,          -- UUIDv4 or SHA256 file hash
    title               TEXT NOT NULL,
    release_year        INTEGER,
    file_path           TEXT NOT NULL,
    duration_ms         INTEGER NOT NULL,
    fps                 REAL NOT NULL DEFAULT 24.0,
    total_frames        INTEGER NOT NULL,
    container_width     INTEGER NOT NULL,          -- e.g., 3840 (4K) or 1920 (1080p)
    container_height    INTEGER NOT NULL,          -- e.g., 2160 or 1080
    -- Active widescreen image bounds after stripping hardcoded black bars
    active_x1           INTEGER NOT NULL DEFAULT 0,
    active_y1           INTEGER NOT NULL DEFAULT 0,-- e.g., 277 for 2.39:1 inside 3840x2160
    active_x2           INTEGER NOT NULL,          -- e.g., 3840
    active_y2           INTEGER NOT NULL,          -- e.g., 1883 (active height = 1606)
    source_aspect_ratio REAL NOT NULL,             -- e.g., 2.39, 1.85, 1.78
    audio_wav_path      TEXT,                      -- Extracted 16kHz PCM WAV path
    pipeline_stage      INTEGER NOT NULL DEFAULT 0,-- 0=Init, 1=Shots/Tension, 2=Scenes, 3=VLM, 4=Rendered
    created_at          DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 2. Tier 1: Atomic Camera Shots (TransNetV2 Output + Shot Telemetry)
CREATE TABLE IF NOT EXISTS atomic_shots (
    shot_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    movie_id            TEXT NOT NULL REFERENCES movie_projects(movie_id) ON DELETE CASCADE,
    shot_index          INTEGER NOT NULL,          -- 0-based sequential index
    start_frame         INTEGER NOT NULL,
    end_frame           INTEGER NOT NULL,
    start_ms            INTEGER NOT NULL,
    end_ms              INTEGER NOT NULL,
    duration_ms         INTEGER GENERATED ALWAYS AS (end_ms - start_ms) VIRTUAL,
    cut_confidence      REAL NOT NULL DEFAULT 1.0,
    -- Per-shot active vertical bounds (handles variable IMAX aspect ratio switches)
    shot_active_y1      INTEGER NOT NULL,
    shot_active_y2      INTEGER NOT NULL,
    -- Coarse Visual & Acoustic Features
    mean_motion_mag     REAL NOT NULL DEFAULT 0.0, -- Frame-diff / optical flow magnitude
    rms_energy_db       REAL NOT NULL DEFAULT -60.0,
    lfe_subbass_db      REAL NOT NULL DEFAULT -60.0,
    spectral_flux       REAL NOT NULL DEFAULT 0.0,
    vad_speech_ratio    REAL NOT NULL DEFAULT 0.0, -- Fraction of shot containing active speech [0.0-1.0]
    transcript_text     TEXT,
    -- Compact Float32 Little-Endian Embeddings (for scene boundary clustering)
    emb_visual_blob     BLOB,                      -- 768-d SigLIP / CLIP anchor average
    emb_color_hist_blob BLOB,                      -- 64-d LAB color histogram
    emb_audio_blob      BLOB,                      -- 512-d CLAP / audio feature vector
    UNIQUE(movie_id, shot_index)
);

CREATE INDEX IF NOT EXISTS idx_atomic_shots_time ON atomic_shots(movie_id, start_ms, end_ms);

-- 3. Tier 1.5: Continuous 2Hz Multimodal Tension Curve T(t) (500ms intervals)
CREATE TABLE IF NOT EXISTS tension_timeseries (
    movie_id            TEXT NOT NULL REFERENCES movie_projects(movie_id) ON DELETE CASCADE,
    time_ms             INTEGER NOT NULL,          -- 0, 500, 1000, 1500, ...
    rms_db_z            REAL NOT NULL,             -- Normalized broadband loudness
    lfe_bass_z          REAL NOT NULL,             -- Normalized 20-80Hz sub-bass tension
    spectral_flux_z     REAL NOT NULL,             -- Normalized musical crescendo/dissonance
    cut_density_z       REAL NOT NULL,             -- Local Gaussian shot-cut pace density
    visual_motion_z     REAL NOT NULL,             -- Normalized foreground motion
    vad_activity        REAL NOT NULL,             -- Speech presence [0.0 - 1.0]
    tension_score       REAL NOT NULL,             -- Smoothed composite T(t)
    PRIMARY KEY (movie_id, time_ms)
) WITHOUT ROWID;

-- 4. Tier 2: Grouped Narrative Scenes & Mathematical Arc Scores
CREATE TABLE IF NOT EXISTS scene_groupings (
    scene_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    movie_id            TEXT NOT NULL REFERENCES movie_projects(movie_id) ON DELETE CASCADE,
    scene_index         INTEGER NOT NULL,
    start_shot_index    INTEGER NOT NULL,
    end_shot_index      INTEGER NOT NULL,
    raw_start_ms        INTEGER NOT NULL,
    raw_end_ms          INTEGER NOT NULL,
    trimmed_start_ms    INTEGER NOT NULL,          -- Post-hook-trim start timestamp
    trimmed_end_ms      INTEGER NOT NULL,          -- Post-climax VAD-snapped end timestamp
    duration_ms         INTEGER GENERATED ALWAYS AS (trimmed_end_ms - trimmed_start_ms) VIRTUAL,
    -- Mathematical Arc Heuristic Components (0.0 to 100.0)
    hook_score          REAL NOT NULL,             -- Phase 1 [0.00 - 0.15] impulse & onset slope
    escalation_score    REAL NOT NULL,             -- Phase 2 [0.15 - 0.75] regression slope & contrast
    payoff_score        REAL NOT NULL,             -- Phase 3 [0.70 - 0.92] peak & resolution drop
    acoustic_impact     REAL NOT NULL,             -- LFE + crescendo + silence-to-impact dynamics
    tier2_composite     REAL NOT NULL,             -- Combined pre-VLM ranking score
    promoted_to_vlm     INTEGER NOT NULL DEFAULT 0 -- 1 if top-K candidate sent to Gemini 2.5 Flash
);

CREATE INDEX IF NOT EXISTS idx_scene_groupings_rank ON scene_groupings(movie_id, tier2_composite DESC);

-- 5. Tier 3A: Final Candidate Clips & VLM Evaluations
CREATE TABLE IF NOT EXISTS candidate_clips (
    clip_id             TEXT PRIMARY KEY,          -- UUIDv4
    movie_id            TEXT NOT NULL REFERENCES movie_projects(movie_id) ON DELETE CASCADE,
    scene_id            INTEGER NOT NULL REFERENCES scene_groupings(scene_id) ON DELETE CASCADE,
    -- Final VLM + Shot-Snapped Cut Points
    final_start_ms      INTEGER NOT NULL,
    final_end_ms        INTEGER NOT NULL,
    start_shot_index    INTEGER NOT NULL,
    end_shot_index      INTEGER NOT NULL,
    duration_ms         INTEGER GENERATED ALWAYS AS (final_end_ms - final_start_ms) VIRTUAL,
    -- Viewport Framing Configuration inside 1080x1920 Canvas
    viewport_aspect     TEXT NOT NULL DEFAULT '4:3',         -- '4:3' (1080x810) or '3:4' (1080x1440)
    wing_style          TEXT NOT NULL DEFAULT 'BLUR_WINGS',  -- 'BLUR_WINGS' or 'DARK_LETTERBOX'
    -- Final Scoring Matrix (0.0 to 100.0)
    score_hook_H        REAL NOT NULL,
    score_arc_C         REAL NOT NULL,
    score_acoustic_A    REAL NOT NULL,
    score_visual_V      REAL NOT NULL,
    score_cognitive_N   REAL NOT NULL,
    penalty_boundary    REAL NOT NULL DEFAULT 1.0,
    penalty_exposition  REAL NOT NULL DEFAULT 1.0,
    final_virality_score REAL NOT NULL,
    -- Generated Editorial Metadata
    hook_header_text    TEXT NOT NULL,             -- Rendered in top wing above viewport
    social_caption      TEXT NOT NULL,
    vlm_json_payload    TEXT NOT NULL,             -- Full serialized Gemini 2.5 Flash JSON response
    render_output_path  TEXT,
    status              TEXT NOT NULL DEFAULT 'SCORED' -- 'SCORED', 'REFRAMED', 'RENDERED'
);

CREATE INDEX IF NOT EXISTS idx_candidate_clips_score ON candidate_clips(movie_id, final_virality_score DESC);

-- 6. Tier 3B: Per-Shot Damped 4:3 / 3:4 Viewport Trajectories
CREATE TABLE IF NOT EXISTS shot_viewport_trajectories (
    clip_id             TEXT NOT NULL REFERENCES candidate_clips(clip_id) ON DELETE CASCADE,
    shot_id             INTEGER NOT NULL REFERENCES atomic_shots(shot_id) ON DELETE CASCADE,
    shot_index          INTEGER NOT NULL,
    num_frames          INTEGER NOT NULL,
    -- Source crop dimensions inside active widescreen frame (pixels)
    src_crop_w          INTEGER NOT NULL,          -- e.g., 2141 (for 4:3) or 1204 (for 3:4) on 4K 2.39:1
    src_crop_h          INTEGER NOT NULL,          -- e.g., 1606 (full active vertical height)
    src_crop_y          INTEGER NOT NULL,          -- Top-left Y in source container (= shot_active_y1)
    -- Little-Endian Float32 BLOB of top-left X crop coordinates per frame (len = num_frames * 4 bytes)
    src_crop_x_blob     BLOB NOT NULL,
    median_crop_x       INTEGER NOT NULL,          -- Static fallback X coordinate if pan < deadband
    is_static_lock      INTEGER NOT NULL DEFAULT 1,-- 1 if camera is locked across entire shot, 0 if panning
    PRIMARY KEY (clip_id, shot_id)
);
