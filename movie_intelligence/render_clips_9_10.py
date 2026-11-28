"""
Render Clips 9 and 10 via NVENC
File: movie_intelligence/render_clips_9_10.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import subprocess
from movie_intelligence.movie_scene_engine import MovieSceneEngine
from movie_intelligence.viewport_composer import (
    ViewportGeometry,
    DampedViewportCameraSolver,
    generate_ffmpeg_sendcmd_and_filtergraph,
)
import numpy as np

def main():
    movie_path = Path("Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4")
    engine = MovieSceneEngine(db_path=":memory:", work_dir=Path("movie_intelligence/.cache"))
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
            "rank": 9,
            "filename": "avengers_clip9_tony_steve_woodchop.mp4",
            "title": "Tony vs Steve Farmhouse Clash: 'Win a War Before It Starts'",
            "start_s": 4143.77,
            "dur_s": 49.05,
            "preview_offset": 28.0,
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip9_woodchop_preview.jpg"),
        },
        {
            "rank": 10,
            "filename": "avengers_clip10_vision_ultron_philosophy.mp4",
            "title": "Vision and Ultron Church Finale: 'A Thing Isn't Beautiful Because It Lasts'",
            "start_s": 7900.78,
            "dur_s": 87.79,
            "preview_offset": 65.0,
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip10_philosophy_preview.jpg"),
        },
    ]

    for c in clips_to_render:
        out_mp4 = Path("movie_intelligence/output") / c["filename"]
        sendcmd_file = Path(f"movie_intelligence/.cache/clip{c['rank']}_sendcmd.txt")
        target_shots = [
            s
            for s in shots
            if s.end_ms >= int(c["start_s"] * 1000)
            and s.start_ms <= int((c["start_s"] + c["dur_s"]) * 1000)
        ]
        per_shot_crops = []
        for sh in target_shots:
            sh_start_rel_s = max(0.0, (sh.start_ms - int(c["start_s"] * 1000)) / 1000.0)
            sh_end_rel_s = min(c["dur_s"], (sh.end_ms - int(c["start_s"] * 1000)) / 1000.0)
            start_frame_rel = int(round(sh_start_rel_s * fps))
            end_frame_rel = int(round(sh_end_rel_s * fps))
            num_frames = max(1, end_frame_rel - start_frame_rel)
            focal_cx = np.full(num_frames, meta["width"] / 2.0, dtype=np.float32)
            conf = np.ones(num_frames, dtype=np.float32)
            crop_x, _ = solver.solve_shot_crop_x(focal_cx, conf, geom, fps=fps)
            per_shot_crops.append((start_frame_rel, end_frame_rel, crop_x))

        fc, cmd = generate_ffmpeg_sendcmd_and_filtergraph(
            clip_start_sec=c["start_s"],
            clip_duration_sec=c["dur_s"],
            fps=fps,
            geom=geom,
            per_shot_crop_x=per_shot_crops,
            sendcmd_output_path=sendcmd_file,
            movie_title_header="AVENGERS: AGE OF ULTRON (2015)",
            wing_style="BLUR_WINGS",
        )
        cmd[cmd.index("INPUT_MOVIE_PATH")] = str(movie_path)
        cmd[cmd.index("OUTPUT_CLIP_PATH")] = str(out_mp4)

        print(f"Rendering Clip {c['rank']} ({out_mp4.name})...")
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        print(f"  Returncode: {res.returncode}, File size: {out_mp4.stat().st_size if out_mp4.exists() else 0} bytes")

        preview_p = c["preview_img"]
        if not preview_p.exists() or preview_p.stat().st_size < 1000:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-ss", str(c["start_s"] + c["preview_offset"]),
                    "-i", str(movie_path), "-frames:v", "1", "-q:v", "3", str(preview_p),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"  Saved preview: {preview_p.name}")

if __name__ == "__main__":
    main()
