"""
Render Fresh Conversational Clips (Phase 1 Conversational Tension Engine Discovery)
File: movie_intelligence/render_fresh_conversational_clips.py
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

def render_conversational_clips():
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

    conv_clips = [
        {
            "rank": 8,
            "filename": "avengers_clip8_mjolnir_party.mp4",
            "title": "Mjolnir Lifting Worthiness Contest: Party Banter to Thor's Panic",
            "start_s": 1826.62,
            "end_s": 1921.76,
            "dur_s": 95.14,
            "start_shot": 492,
            "end_shot": 525,
            "preview_offset": 84.0,  # Cap pulling and Thor's face
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip8_mjolnir_preview.jpg"),
        },
        {
            "rank": 9,
            "filename": "avengers_clip9_tony_steve_woodchop.mp4",
            "title": "Tony vs Steve Farmhouse Clash: 'Win a War Before It Starts'",
            "start_s": 4143.77,
            "end_s": 4192.82,
            "dur_s": 49.05,
            "start_shot": 1146,
            "end_shot": 1159,
            "preview_offset": 30.0,  # Steve ripping wood in half
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip9_woodchop_preview.jpg"),
        },
        {
            "rank": 10,
            "filename": "avengers_clip10_vision_ultron_philosophy.mp4",
            "title": "Vision & Ultron Church Finale: 'A Thing Isn't Beautiful Because It Lasts'",
            "start_s": 7900.78,
            "end_s": 7988.57,
            "dur_s": 87.79,
            "start_shot": 2492,
            "end_shot": 2495,
            "preview_offset": 65.0,  # Vision firing Mind Stone beam
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip10_philosophy_preview.jpg"),
        },
    ]

    print("=================================================================")
    print("   RENDERING FRESH CONVERSATIONAL VIRALITY CLIPS (4:3 NVENC)     ")
    print("=================================================================")

    for c in conv_clips:
        clip_start_s = c["start_s"]
        clip_dur_s = c["dur_s"]
        output_mp4 = out_dir / c["filename"]
        sendcmd_file = work_dir / f"clip{c['rank']}_sendcmd.txt"

        print(f"\n[Clip {c['rank']}/10] {c['title']}")
        print(f"  Window: {clip_start_s:.2f}s -> {c['end_s']:.2f}s ({clip_dur_s:.1f}s)")
        print(f"  Output: {output_mp4.name}")

        if output_mp4.exists() and output_mp4.stat().st_size > 5_000_000:
            print(f"  Already rendered ({output_mp4.stat().st_size / 1024**2:.1f} MB), skipping re-encode.")
        else:
            per_shot_crops = []
            for s_idx in range(c["start_shot"], c["end_shot"] + 1):
                if s_idx >= len(shots):
                    break
                sh = shots[s_idx]
                sh_start_rel_s = max(0.0, (sh.start_ms / 1000.0) - clip_start_s)
                sh_end_rel_s = min(clip_dur_s, (sh.end_ms / 1000.0) - clip_start_s)
                start_frame_rel = int(round(sh_start_rel_s * fps))
                end_frame_rel = int(round(sh_end_rel_s * fps))
                num_frames = max(1, end_frame_rel - start_frame_rel)

                focal_cx = np.full(num_frames, meta["width"] / 2.0, dtype=np.float32)
                conf = np.ones(num_frames, dtype=np.float32)

                crop_x, _ = solver.solve_shot_crop_x(focal_cx, conf, geom, fps=fps)
                per_shot_crops.append((start_frame_rel, end_frame_rel, crop_x))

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

            cmd[cmd.index("INPUT_MOVIE_PATH")] = str(movie_path)
            cmd[cmd.index("OUTPUT_CLIP_PATH")] = str(output_mp4)

            t0 = time.time()
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                print(f"  FFmpeg error:\n{res.stderr}", file=sys.stderr)
                cmd_fallback = [arg for arg in cmd if arg not in ("-tune", "hq")]
                res2 = subprocess.run(cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res2.returncode != 0:
                    print(f"  Fallback error:\n{res2.stderr}", file=sys.stderr)
                    continue

            print(f"  Rendered in {time.time() - t0:.2f}s ({output_mp4.stat().st_size / 1024**2:.1f} MB)")

        # Generate Artifact Preview Image
        if not c["preview_img"].exists() or c["preview_img"].stat().st_size < 1000:
            preview_sec = clip_start_s + c["preview_offset"]
            subprocess.run(
                ["ffmpeg", "-y", "-ss", str(preview_sec), "-i", str(movie_path), "-frames:v", "1", "-q:v", "3", str(c["preview_img"])],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            print(f"  Preview image saved to {c['preview_img'].name}")

if __name__ == "__main__":
    render_conversational_clips()
