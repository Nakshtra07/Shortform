-- ============================================================================
-- MOVIE INTELLIGENCE ENGINE: HUMAN-IN-THE-LOOP (HITL) CONTINUOUS LEARNING SCHEMA
-- File: movie_intelligence/hitl_schema.sql
-- ============================================================================

-- 1. Granular User Interaction & Boundary Correction Log
CREATE TABLE IF NOT EXISTS hitl_feedback_events (
    event_id                TEXT PRIMARY KEY,          -- UUIDv4
    movie_id                TEXT NOT NULL,             -- References movie_projects(movie_id)
    clip_id                 TEXT NOT NULL,             -- References candidate_scenes or generated clip id
    action_type             TEXT NOT NULL,             -- 'APPROVED_EXPORT', 'TRIM_ADJUSTED', 'REJECTED_MID_CUT',
                                                       -- 'REJECTED_BORING_HOOK', 'REJECTED_LOW_VIRALITY'
    user_rating             INTEGER,                   -- Optional 1-5 star rating or binary (+1 / -1)
    
    -- Machine Predicted vs. Human Corrected Timestamps & Shot Indices
    pred_start_ms           INTEGER NOT NULL,
    pred_end_ms             INTEGER NOT NULL,
    pred_start_shot_idx     INTEGER NOT NULL,
    pred_end_shot_idx       INTEGER NOT NULL,
    user_start_ms           INTEGER,                   -- Populated on TRIM_ADJUSTED or APPROVED_EXPORT
    user_end_ms             INTEGER,
    user_start_shot_idx     INTEGER,
    user_end_shot_idx       INTEGER,
    
    -- Computed Boundary Delta Offsets (Ground-Truth Supervision Signal)
    delta_start_ms          INTEGER GENERATED ALWAYS AS (COALESCE(user_start_ms, pred_start_ms) - pred_start_ms) VIRTUAL,
    delta_end_ms            INTEGER GENERATED ALWAYS AS (COALESCE(user_end_ms, pred_end_ms) - pred_end_ms) VIRTUAL,
    delta_end_shots         INTEGER GENERATED ALWAYS AS (COALESCE(user_end_shot_idx, pred_end_shot_idx) - pred_end_shot_idx) VIRTUAL,
    
    -- Serialized Context Tensor Snapshot (Window of [-8, +12] shots around pred_end_shot_idx)
    boundary_context_blob   BLOB,                      -- Shape: [21, 1312] float32 tensor
    scene_feature_vec_blob  BLOB,                      -- Shape: [8] macro scene features
    used_for_training       INTEGER NOT NULL DEFAULT 0,
    created_at              DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_hitl_untrained ON hitl_feedback_events(used_for_training, created_at);

-- 2. Model Versioning & Online Policy Checkpoint Registry
CREATE TABLE IF NOT EXISTS learned_policy_checkpoints (
    version_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    model_weights_path      TEXT NOT NULL,             -- Path to `.pt` checkpoint
    bandit_state_json       TEXT NOT NULL,             -- Posterior mean & covariance of BayesianSceneTasteBandit
    total_feedback_samples  INTEGER NOT NULL,
    val_boundary_mae_ms     REAL NOT NULL DEFAULT 0.0, -- Mean Absolute Error on held-out adjustments
    val_preference_accuracy REAL NOT NULL DEFAULT 0.5, -- Pairwise ranking accuracy on accepted vs rejected cuts
    updated_at              DATETIME DEFAULT CURRENT_TIMESTAMP
);
