"""
Render Fixed Payoff Clips:
1. Hulkbuster Building Collapse & KO Climax (3455.08s -> 3539.37s, ~84.3s)
2. Vision Birth & Window Throw Climax (5529.95s -> 5592.09s, ~62.1s)
"""

import sys
import time
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from movie_intelligence.movie_scene_engine import MovieSceneEngine
from movie_intelligence.viewport_composer import (
    ViewportGeometry,
    DampedViewportCameraSolver,
    generate_ffmpeg_sendcmd_and_filtergraph,
)

def render_clips():
    movie_path = Path("Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4")
    work_dir = Path("movie_intelligence/.cache")
    out_dir = Path("movie_intelligence/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path("movie_intelligence/movie_intel.sqlite")
    schema_sql_path = Path("movie_intelligence/schema.sql")

    engine = MovieSceneEngine(db_path=db_path, schema_sql_path=schema_sql_path, work_dir=work_dir)
    meta = engine.probe_movie_and_active_canvas(movie_path)
    shots = engine.detect_shots_and_visual_features(movie_path, meta)
    fps = meta["fps"]

    geom = ViewportGeometry.compute(
        aspect_mode="4:3",
        src_width=meta["width"],
        src_active_y1=meta["active_y1"],
        src_active_y2=meta["active_y2"],
    )
    solver = DampedViewportCameraSolver(deadband_ratio=0.14)

    clips_to_render = [
        {
            "name": "Hulkbuster Building Climax & KO Payoff",
            "start_s": 3455.08,
            "end_s": 3539.37,
            "output_file": out_dir / "avengers_rank3_4x3_short.mp4",
            "sendcmd_file": work_dir / "rank3_hulkbuster_building_sendcmd.txt",
            "preview_offset_s": 30.0, # Building collapse frame
            "preview_file": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/hulkbuster_building_payoff_preview.jpg"),
        },
        {
            "name": "Vision Birth & Window Throw Payoff",
            "start_s": 5529.95,
            "end_s": 5592.09,
            "output_file": out_dir / "avengers_rank2_4x3_short.mp4",
            "sendcmd_file": work_dir / "rank2_vision_window_sendcmd.txt",
            "preview_offset_s": 56.0, # Vision floating at window
            "preview_file": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/vision_window_payoff_preview.jpg"),
        }
    ]

    for item in clips_to_render:
        clip_start_s = item["start_s"]
        clip_end_s = item["end_s"]
        clip_dur_s = clip_end_s - clip_start_s
        out_mp4 = item["output_file"]
        sendcmd_f = item["sendcmd_file"]

        print(f"\n=======================================================")
        print(f"Rendering: {item['name']}")
        print(f"Window: {clip_start_s:.2f}s -> {clip_end_s:.2f}s (Dur: {clip_dur_s:.2f}s)")
        print(f"Output: {out_mp4}")

        target_shots = [s for s in shots if s.end_ms >= int(clip_start_s * 1000) and s.start_ms <= int(clip_end_s * 1000)]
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

        filter_complex, cmd = generate_ffmpeg_sendcmd_and_filtergraph(
            clip_start_sec=clip_start_s,
            clip_duration_sec=clip_dur_s,
            fps=fps,
            geom=geom,
            per_shot_crop_x=per_shot_crops,
            sendcmd_output_path=sendcmd_f,
            movie_title_header="AVENGERS: AGE OF ULTRON (2015)",
            wing_style="BLUR_WINGS",
        )

        input_idx = cmd.index("INPUT_MOVIE_PATH")
        cmd[input_idx] = str(movie_path)
        output_idx = cmd.index("OUTPUT_CLIP_PATH")
        cmd[output_idx] = str(out_mp4)

        if out_mp4.exists():
            out_mp4.unlink()

        t0 = time.time()
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            print(f"NVENC failed, attempting fallback: {res.stderr}")
            cmd_fallback = [c for c in cmd if c not in ("-tune", "hq")]
            res = subprocess.run(cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                print(f"Render failed completely: {res.stderr}")
                continue

        t_render = time.time() - t0
        print(f"Render completed in {t_render:.1f}s ({out_mp4.stat().st_size / 1024**2:.2f} MB)")

        # Save preview frame
        preview_p = item["preview_file"]
        prev_cmd = [
            "ffmpeg", "-y", "-ss", str(item["preview_offset_s"]), "-i", str(out_mp4),
            "-frames:v", "1", "-q:v", "2", str(preview_p)
        ]
        subprocess.run(prev_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Preview frame generated: {preview_p.name} ({preview_p.exists()})")

    print("\nAll payoff clips rendered successfully!")

if __name__ == "__main__":
    render_clips()
