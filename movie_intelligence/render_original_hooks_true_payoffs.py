"""
Render clips with Original Hooks + True Movie Payoffs:
1. Hulkbuster: Hook at 3344.76s (55:44.8) -> Payoff at 3539.37s (58:59.4) [Dur: 194.61s]
2. Vision: Hook at 5516.93s (91:56.9) -> Payoff at 5592.09s (93:12.1) [Dur: 75.16s]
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

def render():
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

    clips = [
        {
            "title": "HULK VS HULKBUSTER (ORIGINAL HOOK + TRUE PAYOFF)",
            "start_s": 3344.76, # Original hook: Jackhammer landing & street confrontation
            "end_s": 3539.37,   # True payoff: Building collapse & KO punch before Quinjet
            "out_mp4": out_dir / "avengers_rank3_4x3_short.mp4",
            "sendcmd_file": work_dir / "rank3_originalhook_truepayoff_sendcmd.txt",
            "preview_offset_s": 5.0, # Preview of original hook
            "preview_file": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/hulkbuster_originalhook_preview.jpg"),
        },
        {
            "title": "VISION AWAKENING (ORIGINAL HOOK + TRUE PAYOFF)",
            "start_s": 5516.93, # Original hook: Scene 515 start (Quicksilver & Thor lightning)
            "end_s": 5592.09,   # True payoff: Window throw & floating at glass before Cap cut
            "out_mp4": out_dir / "avengers_rank2_4x3_short.mp4",
            "sendcmd_file": work_dir / "rank2_originalhook_truepayoff_sendcmd.txt",
            "preview_offset_s": 5.0, # Preview of original hook
            "preview_file": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/vision_originalhook_preview.jpg"),
        }
    ]

    for item in clips:
        clip_start_s = item["start_s"]
        clip_end_s = item["end_s"]
        clip_dur_s = clip_end_s - clip_start_s
        out_mp4 = item["out_mp4"]
        sendcmd_f = item["sendcmd_file"]

        print(f"\n=======================================================")
        print(f"Rendering: {item['title']}")
        print(f"Window: {clip_start_s:.2f}s -> {clip_end_s:.2f}s (Dur: {clip_dur_s:.2f}s)")
        print(f"Output: {out_mp4}")

        target_shots = [s for s in shots if s.end_ms >= int(clip_start_s * 1000) and s.start_ms <= int(clip_end_s * 1000)]
        print(f"Shots spanned: {len(target_shots)}")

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
            print(f"NVENC failed, fallback: {res.stderr}")
            cmd_fallback = [c for c in cmd if c not in ("-tune", "hq")]
            res = subprocess.run(cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                print(f"Fallback failed: {res.stderr}")
                continue

        t_render = time.time() - t0
        print(f"Render completed in {t_render:.1f}s ({out_mp4.stat().st_size / 1024**2:.2f} MB)")

        # Save preview frame of the hook
        prev_cmd = [
            "ffmpeg", "-y", "-ss", str(item["preview_offset_s"]), "-i", str(out_mp4),
            "-frames:v", "1", "-q:v", "2", str(item["preview_file"])
        ]
        subprocess.run(prev_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Hook preview saved: {item['preview_file'].name} ({item['preview_file'].exists()})")

    print("\nAll renders complete!")

if __name__ == "__main__":
    render()
