"""
Render Script for Clip #3: Hulk vs. Hulkbuster Downtown Clash (47s)
File: movie_intelligence/render_clip3_hulkbuster.py
"""

import sys
import time
import subprocess
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from movie_intelligence.movie_scene_engine import MovieSceneEngine
from movie_intelligence.viewport_composer import (
    ViewportGeometry,
    DampedViewportCameraSolver,
    generate_ffmpeg_sendcmd_and_filtergraph,
)

def render_hulkbuster():
    movie_path = Path("Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4")
    if not movie_path.exists():
        print(f"Error: Movie file not found at {movie_path}", file=sys.stderr)
        sys.exit(1)

    work_dir = Path("movie_intelligence/.cache")
    out_dir = Path("movie_intelligence/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path("movie_intelligence/movie_intel.sqlite")
    schema_sql_path = Path("movie_intelligence/schema.sql")

    print("[1/5] Initializing MovieSceneEngine and probing canvas...")
    engine = MovieSceneEngine(db_path=db_path, schema_sql_path=schema_sql_path, work_dir=work_dir)
    meta = engine.probe_movie_and_active_canvas(movie_path)
    shots = engine.detect_shots_and_visual_features(movie_path, meta)

    # Downtown Hulk vs Hulkbuster clash:
    # 3345.0s (55m 45s) to 3392.0s (56m 32s) = exactly 47.0s duration
    clip_start_s = 3345.0
    clip_dur_s = 47.0
    fps = meta["fps"]
    output_mp4 = out_dir / "avengers_rank3_4x3_short.mp4"
    sendcmd_file = work_dir / "rank3_hulkbuster_sendcmd.txt"

    print(f"[2/5] Setting up 4:3 viewport geometry and virtual camera solver...")
    geom = ViewportGeometry.compute(
        aspect_mode="4:3",
        src_width=meta["width"],
        src_active_y1=meta["active_y1"],
        src_active_y2=meta["active_y2"],
    )
    solver = DampedViewportCameraSolver(deadband_ratio=0.14)

    target_shots = [s for s in shots if s.end_ms >= int(clip_start_s * 1000) and s.start_ms <= int((clip_start_s + clip_dur_s) * 1000)]
    print(f"  Target shots spanned: {len(target_shots)} shots (from #{target_shots[0].shot_index} to #{target_shots[-1].shot_index})")

    per_shot_crops = []
    for sh in target_shots:
        sh_start_rel_s = max(0.0, (sh.start_ms - int(clip_start_s * 1000)) / 1000.0)
        sh_end_rel_s = min(clip_dur_s, (sh.end_ms - int(clip_start_s * 1000)) / 1000.0)
        start_frame_rel = int(round(sh_start_rel_s * fps))
        end_frame_rel = int(round(sh_end_rel_s * fps))
        num_frames = max(1, end_frame_rel - start_frame_rel)
        focal_cx = np.full(num_frames, meta["width"] / 2.0, dtype=np.float32)
        conf = np.ones(num_frames, dtype=np.float32)
        crop_x, is_static = solver.solve_shot_crop_x(focal_cx, conf, geom, fps=fps)
        per_shot_crops.append((start_frame_rel, end_frame_rel, crop_x))

    print("[3/5] Generating FFmpeg sendcmd script and GPU filtergraph...")
    filter_complex, cmd = generate_ffmpeg_sendcmd_and_filtergraph(
        clip_start_sec=clip_start_s,
        clip_duration_sec=clip_dur_s,
        fps=fps,
        geom=geom,
        per_shot_crop_x=per_shot_crops,
        sendcmd_output_path=sendcmd_file,
        movie_title_header="AVENGERS: AGE OF ULTRON (2015)",
        wing_style="BLUR_WINGS",
    )

    input_idx = cmd.index("INPUT_MOVIE_PATH")
    cmd[input_idx] = str(movie_path)
    output_idx = cmd.index("OUTPUT_CLIP_PATH")
    cmd[output_idx] = str(output_mp4)

    if output_mp4.exists():
        output_mp4.unlink()

    print("[4/5] Executing hardware-accelerated NVENC render...")
    t0 = time.time()
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print(f"Error rendering with NVENC: {res.stderr}", file=sys.stderr)
        cmd_fallback = [c for c in cmd if c not in ("-tune", "hq")]
        res = subprocess.run(cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            print(f"Fallback render error: {res.stderr}", file=sys.stderr)
            sys.exit(1)

    render_dur = time.time() - t0
    file_size_mb = output_mp4.stat().st_size / (1024 * 1024)
    print(f"  Render finished in {render_dur:.2f}s! Output file: {output_mp4} ({file_size_mb:.2f} MB)")

    # Extract verification frames
    print("[5/5] Extracting verification preview frame from rendered clip...")
    preview_path = Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/hulkbuster_clip3_preview.jpg")
    preview_cmd = [
        "ffmpeg", "-y", "-ss", "18.0", "-i", str(output_mp4),
        "-frames:v", "1", "-q:v", "2", str(preview_path)
    ]
    subprocess.run(preview_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    print(f"  Preview frame saved: {preview_path} ({preview_path.exists()})")

    # Update SQLite database scene_groupings table for Rank 3
    import sqlite3, uuid
    movie_id = str(uuid.uuid5(uuid.NAMESPACE_URL, str(movie_path.resolve())))
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            UPDATE scene_groupings
            SET raw_start_ms = ?, raw_end_ms = ?, trimmed_start_ms = ?, trimmed_end_ms = ?,
                start_shot_index = ?, end_shot_index = ?
            WHERE movie_id = ? AND scene_index = 3
            """,
            (
                int(clip_start_s * 1000), int((clip_start_s + clip_dur_s) * 1000),
                int(clip_start_s * 1000), int((clip_start_s + clip_dur_s) * 1000),
                target_shots[0].shot_index, target_shots[-1].shot_index,
                movie_id
            )
        )
        conn.commit()
    print("  SQLite database updated with corrected Hulk vs Hulkbuster boundaries.")

if __name__ == "__main__":
    render_hulkbuster()
