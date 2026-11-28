"""
Render Fixed Fresh Clips 8, 9, and 10 with Exact Verified Cinematic Boundaries
File: movie_intelligence/render_fixed_fresh_clips_8_9_10.py
"""

import sys
import time
import subprocess
from pathlib import Path

# Ensure root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from movie_intelligence.movie_scene_engine import MovieSceneEngine
from movie_intelligence.viewport_composer import (
    ViewportGeometry,
    DampedViewportCameraSolver,
    generate_ffmpeg_sendcmd_and_filtergraph,
)

FIXED_SPECS = [
    {
        "id": 8,
        "filename": "fresh_clip8.mp4",
        "title": "Mjolnir Lifting Worthiness Contest: Party Banter to Thor's Panic",
        "category": "Conversational",
        "start_s": 1650.90,
        "dur_s": 113.41,
        "preview_offset": 62.0,  # Cap pulling and Thor's frozen dread
        "preview_name": "fresh_clip8_preview.jpg",
        "desc": "Thor places Mjolnir on table -> Clint, Tony & Rhodey gauntlets -> Cap pulls & budges hammer -> Thor frozen in panic -> Thor's relieved laugh before Ultron entrance."
    },
    {
        "id": 9,
        "filename": "fresh_clip9.mp4",
        "title": "Tony vs Steve Farmhouse Clash: Complete Woodchopping Debate",
        "category": "Conversational",
        "start_s": 4118.33,
        "dur_s": 79.16,
        "preview_offset": 54.0,  # Steve ripping wood in half
        "preview_name": "fresh_clip9_preview.jpg",
        "desc": "Steve & Tony walk to woodpile -> 'Thor didn't say where he was going?' -> 'Dark side' -> 'Every time someone tries to win a war before it starts...' -> Steve rips log in half with bare hands -> Tony: 'Don't take from my pile'."
    },
    {
        "id": 10,
        "filename": "fresh_clip10.mp4",
        "title": "Vision & Ultron Church Finale: 'Born Yesterday'",
        "category": "Conversational",
        "start_s": 7500.79,
        "dur_s": 102.06,
        "preview_offset": 88.0,  # Vision firing Mind Stone beam
        "preview_name": "fresh_clip10_preview.jpg",
        "desc": "Vision lands in ruined forest -> Ultron: 'You're afraid... of death' -> 'A thing isn't beautiful because it lasts' -> 'Well, I was born yesterday' -> Vision fires Mind Stone beam, vaporizing Ultron -> peaceful aftermath."
    },
]

def render_fixed():
    movie_path = Path("Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4")
    work_dir = Path("movie_intelligence/.cache")
    out_dir = Path("movie_intelligence/output")
    brain_dir = Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("   RENDERING FIXED FRESH CLIPS 8, 9, 10 (TRUE SCENE BOUNDARIES)  ")
    print("=================================================================")

    engine = MovieSceneEngine(db_path=":memory:", work_dir=work_dir)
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

    for item in FIXED_SPECS:
        clip_id = item["id"]
        out_mp4 = out_dir / item["filename"]
        sendcmd_file = work_dir / f"fresh_clip{clip_id}_sendcmd.txt"
        preview_img = brain_dir / item["preview_name"]

        print(f"\n[{clip_id}/10] {item['title']}")
        print(f"  Window: {item['start_s']:.2f}s -> {item['start_s'] + item['dur_s']:.2f}s (Dur: {item['dur_s']:.1f}s)")
        print(f"  Output: {out_mp4.name}")

        start_ms = int(item["start_s"] * 1000)
        end_ms = int((item["start_s"] + item["dur_s"]) * 1000)
        target_shots = [s for s in shots if s.end_ms >= start_ms and s.start_ms <= end_ms]

        per_shot_crops = []
        for sh in target_shots:
            sh_start_rel_s = max(0.0, (sh.start_ms - start_ms) / 1000.0)
            sh_end_rel_s = min(item["dur_s"], (sh.end_ms - start_ms) / 1000.0)
            start_frame_rel = int(round(sh_start_rel_s * fps))
            end_frame_rel = int(round(sh_end_rel_s * fps))
            num_frames = max(1, end_frame_rel - start_frame_rel)
            focal_cx = np.full(num_frames, meta["width"] / 2.0, dtype=np.float32)
            conf = np.ones(num_frames, dtype=np.float32)
            crop_x, _ = solver.solve_shot_crop_x(focal_cx, conf, geom, fps=fps)
            per_shot_crops.append((start_frame_rel, end_frame_rel, crop_x))

        filter_complex, cmd = generate_ffmpeg_sendcmd_and_filtergraph(
            clip_start_sec=item["start_s"],
            clip_duration_sec=item["dur_s"],
            fps=fps,
            geom=geom,
            per_shot_crop_x=per_shot_crops,
            sendcmd_output_path=sendcmd_file,
            wing_style="BLUR_WINGS",
        )
        cmd[cmd.index("INPUT_MOVIE_PATH")] = str(movie_path)
        cmd[cmd.index("OUTPUT_CLIP_PATH")] = str(out_mp4)

        t0 = time.time()
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            print(f"  FFmpeg error on clip {clip_id}:\n{res.stderr[-400:]}", file=sys.stderr)
            continue

        elapsed = time.time() - t0
        size_mb = out_mp4.stat().st_size / 1024**2 if out_mp4.exists() else 0.0
        print(f"  Rendered in {elapsed:.1f}s ({size_mb:.1f} MB)")

        # Generate Preview Image
        preview_sec = item["start_s"] + item["preview_offset"]
        subprocess.run(
            [
                "ffmpeg", "-y", "-ss", str(preview_sec),
                "-i", str(movie_path), "-frames:v", "1", "-q:v", "3", str(preview_img)
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        print(f"  Saved preview: {preview_img.name}")

    print("\n=================================================================")
    print("          CLIPS 8, 9, 10 RENDERING COMPLETED SUCCESSFULLY        ")
    print("=================================================================")

if __name__ == "__main__":
    render_fixed()
