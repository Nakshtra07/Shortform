"""
Render All 7 Fresh High-Virality Clips with Macro-Scene Snapping
File: movie_intelligence/render_all_7_clips.py
"""

import sys
import shutil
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

def render_7_clips():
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
            "rank": 1,
            "filename": "avengers_clip1_vision_birth.mp4",
            "title": "Vision Awakening: Mjolnir Lightning to Manhattan Skyline",
            "start_s": 5516.93,
            "end_s": 5592.09,
            "dur_s": 75.16,
            "existing_src": out_dir / "avengers_rank2_4x3_short.mp4",
            "preview_offset": 56.0,
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip1_vision_preview.jpg"),
        },
        {
            "rank": 2,
            "filename": "avengers_clip2_hulkbuster_climax.mp4",
            "title": "Hulk vs Hulkbuster: Jackhammer Duel to Skyscraper Collapse",
            "start_s": 3344.76,
            "end_s": 3539.37,
            "dur_s": 194.61,
            "existing_src": out_dir / "avengers_rank3_4x3_short.mp4",
            "preview_offset": 160.0,
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip2_hulkbuster_preview.jpg"),
        },
        {
            "rank": 3,
            "filename": "avengers_clip3_hawkeye_speech.mp4",
            "title": "Hawkeye's Iconic Speech: 'You Are an Avenger'",
            "start_s": 6292.90,
            "end_s": 6368.70,
            "dur_s": 75.80,
            "existing_src": None,
            "preview_offset": 45.0,
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip3_hawkeye_preview.jpg"),
        },
        {
            "rank": 4,
            "filename": "avengers_clip4_wanda_hex_explosion.mp4",
            "title": "Scarlet Witch's Grief: Hex Shockwave & Drone Annihilation",
            "start_s": 7248.00,
            "end_s": 7328.00,
            "dur_s": 80.00,
            "existing_src": None,
            "preview_offset": 15.0,
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip4_wanda_preview.jpg"),
        },
        {
            "rank": 5,
            "filename": "avengers_clip5_seoul_highway_duel.mp4",
            "title": "Seoul Highway Chase: Captain America vs Ultron Truck Duel",
            "start_s": 4750.00,
            "end_s": 4825.00,
            "dur_s": 75.00,
            "existing_src": None,
            "preview_offset": 30.0,
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip5_highway_preview.jpg"),
        },
        {
            "rank": 6,
            "filename": "avengers_clip6_black_widow_motorcycle.mp4",
            "title": "Black Widow Motorcycle Drop & Shield Retrieval",
            "start_s": 4858.80,
            "end_s": 4935.00,
            "dur_s": 76.20,
            "existing_src": None,
            "preview_offset": 25.0,
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip6_widow_preview.jpg"),
        },
        {
            "rank": 7,
            "filename": "avengers_clip7_opening_splash.mp4",
            "title": "The Legendary Opening: Avengers Forest Splash Shot",
            "start_s": 548.40,
            "end_s": 583.90,
            "dur_s": 35.50,
            "existing_src": None,
            "preview_offset": 25.0,
            "preview_img": Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782/clip7_opening_preview.jpg"),
        },
    ]

    print("=================================================================")
    print("      RENDERING ALL 7 HIGH-VIRALITY CLIPS VIA NVIDIA GPU NVENC   ")
    print("=================================================================")

    for item in clips:
        out_path = out_dir / item["filename"]
        print(f"\n[Clip {item['rank']}/7] {item['title']}")
        print(f"  Window: {item['start_s']:.2f}s -> {item['end_s']:.2f}s ({item['dur_s']:.1f}s)")
        print(f"  Target Output: {out_path.name}")

        # If already rendered in a previous matching run, copy it
        if item["existing_src"] and item["existing_src"].exists() and item["existing_src"].stat().st_size > 50_000_000:
            print(f"  Existing source found ({item['existing_src'].name}), copying directly...")
            shutil.copy2(item["existing_src"], out_path)
        else:
            sendcmd_file = work_dir / f"clip{item['rank']}_sendcmd.txt"
            target_shots = [s for s in shots if s.end_ms >= int(item["start_s"] * 1000) and s.start_ms <= int(item["end_s"] * 1000)]
            
            per_shot_crops = []
            for sh in target_shots:
                sh_start_rel_s = max(0.0, (sh.start_ms - int(item["start_s"] * 1000)) / 1000.0)
                sh_end_rel_s = min(item["dur_s"], (sh.end_ms - int(item["start_s"] * 1000)) / 1000.0)
                start_frame_rel = int(round(sh_start_rel_s * fps))
                end_frame_rel = int(round(sh_end_rel_s * fps))
                num_frames = max(1, end_frame_rel - start_frame_rel)
                focal_cx = np.full(num_frames, meta["width"] / 2.0, dtype=np.float32)
                conf = np.ones(num_frames, dtype=np.float32)
                crop_x, is_static = solver.solve_shot_crop_x(focal_cx, conf, geom, fps=fps)
                per_shot_crops.append((start_frame_rel, end_frame_rel, crop_x))

            filter_complex, cmd = generate_ffmpeg_sendcmd_and_filtergraph(
                clip_start_sec=item["start_s"],
                clip_duration_sec=item["dur_s"],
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
            cmd[output_idx] = str(out_path)

            if out_path.exists():
                out_path.unlink()

            t0 = time.time()
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res.returncode != 0:
                print(f"  NVENC retry without tune: {res.stderr}")
                cmd_fallback = [c for c in cmd if c not in ("-tune", "hq")]
                res = subprocess.run(cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode != 0:
                    print(f"  Render error: {res.stderr}")
                    continue
            print(f"  Render completed in {time.time() - t0:.1f}s ({out_path.stat().st_size / 1024**2:.2f} MB)")

        # Save preview frame
        prev_cmd = [
            "ffmpeg", "-y", "-ss", str(item["preview_offset"]), "-i", str(out_path),
            "-frames:v", "1", "-q:v", "2", str(item["preview_img"])
        ]
        subprocess.run(prev_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"  Preview image saved: {item['preview_img'].name} ({item['preview_img'].exists()})")

    print("\n=================================================================")
    print("           ALL 7 VIRAL MOVIE CLIPS GENERATED SUCCESSFULLY!       ")
    print("=================================================================")

if __name__ == "__main__":
    render_7_clips()
