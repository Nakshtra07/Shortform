"""
Render Single Clip with Full Verification
File: movie_intelligence/render_single_clip.py
"""

import sys
import time
import subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from movie_intelligence.movie_scene_engine import MovieSceneEngine
from movie_intelligence.viewport_composer import (
    ViewportGeometry,
    DampedViewportCameraSolver,
    generate_ffmpeg_sendcmd_and_filtergraph,
)
import numpy as np

def render_clip(rank: int, filename: str, title: str, start_s: float, dur_s: float, preview_offset: float, preview_img: Path):
    movie_path = Path("Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4")
    out_dir = Path("movie_intelligence/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / filename
    sendcmd_file = Path(f"movie_intelligence/.cache/clip{rank}_sendcmd.txt")

    print(f"\n=======================================================")
    print(f"Rendering Clip {rank}: {title}")
    print(f"Window: {start_s:.2f}s -> {start_s + dur_s:.2f}s ({dur_s:.1f}s)")
    print(f"Output: {out_mp4.name}")
    print(f"=======================================================")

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

    target_shots = [
        s for s in shots
        if s.end_ms >= int(start_s * 1000) and s.start_ms <= int((start_s + dur_s) * 1000)
    ]
    per_shot_crops = []
    for sh in target_shots:
        sh_start_rel_s = max(0.0, (sh.start_ms - int(start_s * 1000)) / 1000.0)
        sh_end_rel_s = min(dur_s, (sh.end_ms - int(start_s * 1000)) / 1000.0)
        start_frame_rel = int(round(sh_start_rel_s * fps))
        end_frame_rel = int(round(sh_end_rel_s * fps))
        num_frames = max(1, end_frame_rel - start_frame_rel)
        focal_cx = np.full(num_frames, meta["width"] / 2.0, dtype=np.float32)
        conf = np.ones(num_frames, dtype=np.float32)
        crop_x, _ = solver.solve_shot_crop_x(focal_cx, conf, geom, fps=fps)
        per_shot_crops.append((start_frame_rel, end_frame_rel, crop_x))

    fc, cmd = generate_ffmpeg_sendcmd_and_filtergraph(
        clip_start_sec=start_s,
        clip_duration_sec=dur_s,
        fps=fps,
        geom=geom,
        per_shot_crop_x=per_shot_crops,
        sendcmd_output_path=sendcmd_file,
        movie_title_header="AVENGERS: AGE OF ULTRON (2015)",
        wing_style="BLUR_WINGS",
    )
    cmd[cmd.index("INPUT_MOVIE_PATH")] = str(movie_path)
    cmd[cmd.index("OUTPUT_CLIP_PATH")] = str(out_mp4)

    t0 = time.time()
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print(f"FFmpeg error:\n{res.stderr[-500:]}", file=sys.stderr)
        return False

    elapsed = time.time() - t0
    size_mb = out_mp4.stat().st_size / 1024**2
    print(f"SUCCESS: Rendered in {elapsed:.1f}s ({size_mb:.1f} MB)")

    # Save preview image
    if not preview_img.exists() or preview_img.stat().st_size < 1000:
        subprocess.run(
            [
                "ffmpeg", "-y", "-ss", str(start_s + preview_offset),
                "-i", str(movie_path), "-frames:v", "1", "-q:v", "3", str(preview_img)
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        print(f"Saved preview image to {preview_img.name}")

    return True

if __name__ == "__main__":
    clip_num = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    if clip_num == 9:
        render_clip(
            rank=9,
            filename="avengers_clip9_tony_steve_woodchop.mp4",
            title="Tony vs Steve Farmhouse Clash: 'Win a War Before It Starts'",
            start_s=4143.77,
            dur_s=49.05,
            preview_offset=28.0,
            preview_img=Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip9_woodchop_preview.jpg"),
        )
    elif clip_num == 8:
        render_clip(
            rank=8,
            filename="avengers_clip8_mjolnir_party.mp4",
            title="Mjolnir Lifting Worthiness Contest: Party Banter to Thor's Panic",
            start_s=1826.62,
            dur_s=95.14,
            preview_offset=84.0,
            preview_img=Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip8_mjolnir_preview.jpg"),
        )
    elif clip_num == 10:
        render_clip(
            rank=10,
            filename="avengers_clip10_vision_ultron_philosophy.mp4",
            title="Vision and Ultron Church Finale: 'A Thing Isn't Beautiful Because It Lasts'",
            start_s=7900.78,
            dur_s=87.79,
            preview_offset=65.0,
            preview_img=Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip10_philosophy_preview.jpg"),
        )
