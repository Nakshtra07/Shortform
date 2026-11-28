import sqlite3
import pytest
from pathlib import Path

SCHEMA_PATH = Path(__file__).parent.parent / "schema.sql"

def test_schema_file_exists():
    assert SCHEMA_PATH.exists(), f"schema.sql not found at {SCHEMA_PATH}"

def test_schema_ddl_execution():
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        ddl = f.read()
    conn.executescript(ddl)
    
    # Verify all expected tables exist
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = {row[0] for row in cursor.fetchall()}
    expected_tables = {
        "movie_projects",
        "atomic_shots",
        "tension_timeseries",
        "scene_groupings",
        "candidate_clips",
        "shot_viewport_trajectories"
    }
    assert expected_tables.issubset(tables), f"Missing tables: {expected_tables - tables}"

def test_foreign_key_cascade():
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON;")
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        conn.executescript(f.read())
    
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO movie_projects (
            movie_id, title, file_path, duration_ms, fps, total_frames,
            container_width, container_height, active_x1, active_y1, active_x2, active_y2,
            source_aspect_ratio
        ) VALUES ('m1', 'Test Movie', 'test.mp4', 120000, 24.0, 2880, 1920, 1080, 0, 140, 1920, 940, 2.39);
    """)
    cursor.execute("""
        INSERT INTO atomic_shots (
            movie_id, shot_index, start_frame, end_frame, start_ms, end_ms,
            cut_confidence, shot_active_y1, shot_active_y2
        ) VALUES ('m1', 0, 0, 24, 0, 1000, 0.95, 140, 940);
    """)
    conn.commit()
    
    cursor.execute("SELECT COUNT(*) FROM atomic_shots WHERE movie_id='m1';")
    assert cursor.fetchone()[0] == 1
    
    # Deleting movie_project should cascade delete atomic_shots
    cursor.execute("DELETE FROM movie_projects WHERE movie_id='m1';")
    conn.commit()
    
    cursor.execute("SELECT COUNT(*) FROM atomic_shots WHERE movie_id='m1';")
    assert cursor.fetchone()[0] == 0
