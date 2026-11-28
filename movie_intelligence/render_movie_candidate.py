#!/usr/bin/env python3
"""
Movie Intelligence — Single Candidate Clip Renderer
File: movie_intelligence/render_movie_candidate.py

Renders a single selected candidate scene into a high-fidelity 9:16 vertical short
with 4:3 active viewport, dynamic blurred wings, and zero burnt-in movie title header.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from movie_intelligence.movie_scene_engine import MovieSceneEngine
from movie_intelligence.viewport_composer import (
    DampedViewportCameraSolver,
    ViewportGeometry,
    generate_ffmpeg_sendcmd_and_filtergraph,
)


def render_movie_short(
    movie_path: Path,
    start_s: float,
    duration_s: float,
    rank: int = 1,
    output_path: Optional[Path] = None,
) -> Path:
    base_dir = Path(__file__).resolve().parent
    work_dir = base_dir / ".cache"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = base_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    if output_path is None:
        safe_stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in movie_path.stem)[:40]
        output_path = out_dir / f"movie_short_rank{rank}_{safe_stem}.mp4"

    sendcmd_file = work_dir / f"sendcmd_rank{rank}_{int(start_s)}.txt"

    print("=================================================================")
    print(f"   [RENDER SHORT] CANDIDATE #{rank}")
    print(f"   Movie: {movie_path.name}")
    print(f"   Window: {start_s:.2f}s -> {start_s + duration_s:.2f}s ({duration_s:.1f}s)")
    print(f"   Output: {output_path.name}")
    print("=================================================================")

    # 1. Probe stream canvas & shots
    engine = MovieSceneEngine(db_path=":memory:", work_dir=work_dir)
    meta = engine.probe_movie_and_active_canvas(movie_path)
    shots = engine.detect_shots_and_visual_features(movie_path, meta)
    fps = meta["fps"]

    # 2. Viewport Geometry & Camera Solver
    geom = ViewportGeometry.compute(
        aspect_mode="4:3",
        src_width=meta["width"],
        src_active_y1=meta["active_y1"],
        src_active_y2=meta["active_y2"],
    )
    solver = DampedViewportCameraSolver(deadband_ratio=0.14)

    # 3. Compute per-shot crops
    start_ms = int(start_s * 1000)
    end_ms = int((start_s + duration_s) * 1000)
    target_shots = [s for s in shots if s.end_ms >= start_ms and s.start_ms <= end_ms]

    per_shot_crops = []
    for sh in target_shots:
        sh_start_rel_s = max(0.0, (sh.start_ms - start_ms) / 1000.0)
        sh_end_rel_s = min(duration_s, (sh.end_ms - start_ms) / 1000.0)
        start_frame_rel = int(round(sh_start_rel_s * fps))
        end_frame_rel = int(round(sh_end_rel_s * fps))
        num_frames = max(1, end_frame_rel - start_frame_rel)
        focal_cx = np.full(num_frames, meta["width"] / 2.0, dtype=np.float32)
        conf = np.ones(num_frames, dtype=np.float32)
        crop_x, _ = solver.solve_shot_crop_x(focal_cx, conf, geom, fps=fps)
        per_shot_crops.append((start_frame_rel, end_frame_rel, crop_x))

    # 4. Generate filtergraph & sendcmd (movie_title_header=None for copyright safety)
    _, cmd = generate_ffmpeg_sendcmd_and_filtergraph(
        clip_start_sec=start_s,
        clip_duration_sec=duration_s,
        fps=fps,
        geom=geom,
        per_shot_crop_x=per_shot_crops,
        sendcmd_output_path=sendcmd_file,
        movie_title_header=None,
        wing_style="BLUR_WINGS",
    )
    cmd[cmd.index("INPUT_MOVIE_PATH")] = str(movie_path)
    cmd[cmd.index("OUTPUT_CLIP_PATH")] = str(output_path)

    # 5. Execute FFmpeg Render
    t0 = time.time()
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        # Fallback to software encoding if NVENC is unavailable
        if "-c:v" in cmd and "h264_nvenc" in cmd:
            nvenc_idx = cmd.index("h264_nvenc")
            cmd[nvenc_idx] = "libx264"
            if "-hwaccel" in cmd:
                hw_idx = cmd.index("-hwaccel")
                del cmd[hw_idx : hw_idx + 2]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if res.returncode != 0:
        print(f"FFmpeg render error:\n{res.stderr[-600:]}", file=sys.stderr)
        raise RuntimeError(f"FFmpeg failed to render clip: {res.stderr[-300:]}")

    elapsed = time.time() - t0
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: Rendered {output_path.name} in {elapsed:.1f}s ({size_mb:.1f} MB)")
    print(f"RENDER_SUCCESS: {output_path.resolve()}")
    sys.stdout.flush()
    return output_path.resolve()


def main():
    parser = argparse.ArgumentParser(description="Render a single movie candidate clip")
    parser.add_argument("--movie", required=True, help="Path to source movie file")
    parser.add_argument("--start", type=float, required=True, help="Start time in seconds")
    parser.add_argument("--duration", type=float, required=True, help="Duration in seconds")
    parser.add_argument("--rank", type=int, default=1, help="Rank index of candidate")
    parser.add_argument("--output", default=None, help="Optional output path")
    args = parser.parse_args()

    movie_p = Path(args.movie).resolve()
    out_p = Path(args.output).resolve() if args.output else None
    render_movie_short(
        movie_path=movie_p,
        start_s=args.start,
        duration_s=args.duration,
        rank=args.rank,
        output_path=out_p,
    )


if __name__ == "__main__":
    main()
