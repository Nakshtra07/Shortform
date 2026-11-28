import pytest
import sqlite3
import numpy as np
from pathlib import Path

from movie_intelligence.movie_scene_engine import (
    MovieSceneEngine,
    ShotRecord,
    CandidateSceneWindow,
)

SCHEMA_PATH = Path(__file__).parent.parent / "schema.sql"

def test_engine_init_and_db_setup(tmp_path):
    db_file = tmp_path / "test_movie.sqlite"
    engine = MovieSceneEngine(db_path=db_file, schema_sql_path=SCHEMA_PATH, work_dir=tmp_path / "cache")
    assert db_file.exists()
    
    with sqlite3.connect(db_file) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = {row[0] for row in cursor.fetchall()}
        assert "movie_projects" in tables
        assert "atomic_shots" in tables
        assert "tension_timeseries" in tables
        assert "scene_groupings" in tables

def test_compute_2hz_tension_curve():
    engine = MovieSceneEngine(db_path=":memory:")
    duration_ms = 60_000 # 60 seconds = 120 bins @ 500ms
    n_bins = duration_ms // 500
    
    # Synthetic shots
    shots = [
        ShotRecord(shot_index=0, start_frame=0, end_frame=240, start_ms=0, end_ms=10000, cut_confidence=1.0, active_y1=140, active_y2=940, mean_motion=1.2),
        ShotRecord(shot_index=1, start_frame=241, end_frame=720, start_ms=10000, end_ms=30000, cut_confidence=0.9, active_y1=140, active_y2=940, mean_motion=3.5),
        ShotRecord(shot_index=2, start_frame=721, end_frame=1440, start_ms=30000, end_ms=60000, cut_confidence=0.85, active_y1=140, active_y2=940, mean_motion=5.0),
    ]
    
    # Synthetic audio curves
    audio_curves = {
        "rms_db": np.linspace(-40.0, -10.0, n_bins, dtype=np.float32),
        "lfe_db": np.linspace(-45.0, -12.0, n_bins, dtype=np.float32),
        "spectral_flux": np.linspace(0.1, 1.5, n_bins, dtype=np.float32),
        "vad_speech": np.full(n_bins, 0.6, dtype=np.float32),
    }
    
    telemetry = engine.compute_2hz_tension_curve(shots, audio_curves, duration_ms)
    assert len(telemetry["timestamps_ms"]) == n_bins
    assert len(telemetry["tension"]) == n_bins
    assert np.all(np.isfinite(telemetry["tension"]))
    assert np.all(np.isfinite(telemetry["rms_z"]))

def test_candidate_scene_ranking_and_arc_scoring():
    engine = MovieSceneEngine(db_path=":memory:")
    # Build 120 seconds of video (240 bins)
    duration_ms = 120_000
    n_bins = duration_ms // 500
    
    # Shots every 4 seconds = 30 shots
    shots = []
    for i in range(30):
        s_ms = i * 4000
        e_ms = (i + 1) * 4000
        # Color hist 24-d
        hist = np.ones(24, dtype=np.float32) / np.sqrt(24)
        shots.append(
            ShotRecord(
                shot_index=i,
                start_frame=i * 96,
                end_frame=(i + 1) * 96 - 1,
                start_ms=s_ms,
                end_ms=e_ms,
                cut_confidence=0.9,
                active_y1=140,
                active_y2=940,
                color_hist=hist,
                mean_motion=float(i % 5),
                vad_ratio=0.5,
            )
        )
    
    # Create tension curve with clear Hook (spike at start), Escalation (rising middle), Payoff (climax at 80% then drop)
    t_curve = np.zeros(n_bins, dtype=np.float32)
    # Hook: bin 0..10
    t_curve[0:10] = np.linspace(1.5, 0.8, 10)
    # Escalation: bin 10..180
    t_curve[10:180] = np.linspace(0.8, 3.2, 170)
    # Climax & drop: bin 180..240
    t_curve[180:200] = 3.5
    t_curve[200:240] = np.linspace(3.5, 0.5, 40)
    
    telemetry = {
        "timestamps_ms": np.arange(n_bins, dtype=np.int32) * 500,
        "rms_z": t_curve * 0.8,
        "lfe_z": t_curve * 0.7,
        "flux_z": t_curve * 0.9,
        "cut_z": t_curve * 0.5,
        "mot_z": t_curve * 0.6,
        "vad_speech": np.full(n_bins, 0.5, dtype=np.float32),
        "tension": t_curve,
    }
    
    candidates = engine.discover_and_rank_candidate_scenes(
        shots=shots,
        telemetry=telemetry,
        min_duration_ms=30_000,
        max_duration_ms=100_000,
        top_k=5,
    )
    
    assert len(candidates) > 0
    top = candidates[0]
    assert 30_000 <= (top.trimmed_end_ms - top.trimmed_start_ms) <= 100_000
    assert top.hook_score > 0
    assert top.escalation_score > 0
    assert top.payoff_score > 0
    assert top.tier2_composite > 0
