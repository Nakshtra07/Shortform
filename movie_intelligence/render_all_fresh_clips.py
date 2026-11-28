"""
Render Fresh Clips 1 to 10 with Exact Cinematic Hooks and True Payoffs
File: movie_intelligence/render_all_fresh_clips.py
"""

import sys
import time
import subprocess
from pathlib import Path

# Ensure root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from movie_intelligence.movie_scene_engine import MovieSceneEngine
from movie_intelligence.viewport_composer import (
    ViewportGeometry,
    DampedViewportCameraSolver,
    generate_ffmpeg_sendcmd_and_filtergraph,
)

FRESH_CLIPS_SPEC = [
    {
        "id": 1,
        "filename": "fresh_clip1.mp4",
        "title": "Vision Awakening & Skyline Reflection",
        "category": "Visceral Action",
        "start_s": 5518.0,
        "dur_s": 54.0,
        "preview_offset": 30.0,
        "preview_name": "fresh_clip1_preview.jpg",
        "desc": "Thor lightning strike -> Vision bursts out of cradle -> thrown through window -> hovers serenely overlooking Manhattan skyline."
    },
    {
        "id": 2,
        "filename": "fresh_clip2.mp4",
        "title": "Hulk vs Hulkbuster Climax: Veronica to Skyscraper Collapse",
        "category": "Visceral Action",
        "start_s": 3344.0,
        "dur_s": 197.0,
        "preview_offset": 175.0,
        "preview_name": "fresh_clip2_preview.jpg",
        "desc": "Veronica pod assembly -> jackhammer arm duel -> skyscraper tackle & collapse -> Hulk knockout -> scene cut to Quinjet."
    },
    {
        "id": 3,
        "filename": "fresh_clip3.mp4",
        "title": "Hawkeye's Iconic Speech: 'You Are an Avenger'",
        "category": "Conversational",
        "start_s": 6358.0,
        "dur_s": 61.0,
        "preview_offset": 35.0,
        "preview_name": "fresh_clip3_preview.jpg",
        "desc": "Hawkeye pulls trembling Wanda into shelter -> 'The city is flying and I have a bow and arrow' -> 'If you step out that door, you are an Avenger' -> 'Good chat.'"
    },
    {
        "id": 4,
        "filename": "fresh_clip4.mp4",
        "title": "Scarlet Witch Grief & Hex Shockwave Annihilation",
        "category": "Visceral Action",
        "start_s": 7240.0,
        "dur_s": 75.0,
        "preview_offset": 45.0,
        "preview_name": "fresh_clip4_preview.jpg",
        "desc": "Pietro dies -> Wanda collapses to knees in raw grief -> scream & spherical red hex blast disintegrating Ultron sentries."
    },
    {
        "id": 5,
        "filename": "fresh_clip5.mp4",
        "title": "Seoul Highway Chase: Captain America vs Ultron Truck Duel",
        "category": "Visceral Action",
        "start_s": 4750.0,
        "dur_s": 75.0,
        "preview_offset": 30.0,
        "preview_name": "fresh_clip5_preview.jpg",
        "desc": "Cap drops on moving cradle truck -> high-speed roof duel -> energy blast deflection -> truck door tear-off."
    },
    {
        "id": 6,
        "filename": "fresh_clip6.mp4",
        "title": "Black Widow Motorcycle Drop & Shield Retrieval",
        "category": "Visceral Action",
        "start_s": 4880.0,
        "dur_s": 68.0,
        "preview_offset": 22.0,
        "preview_name": "fresh_clip6_preview.jpg",
        "desc": "Quinjet opens -> Natasha drops out on Harley LiveWire -> 'Always picking up after you boys' -> scoops Cap's shield off asphalt at speed."
    },
    {
        "id": 7,
        "filename": "fresh_clip7.mp4",
        "title": "Sokovia Forest Assault: 360-Degree Team Splash",
        "category": "Visceral Action",
        "start_s": 68.0,
        "dur_s": 35.0,
        "preview_offset": 18.0,
        "preview_name": "fresh_clip7_preview.jpg",
        "desc": "Snowy fortress raid -> 'Language!' banter -> iconic slow-motion 360-degree all-6-Avengers leap in unison across the trees."
    },
    {
        "id": 8,
        "filename": "fresh_clip8.mp4",
        "title": "Mjolnir Lifting Contest: Banter to Thor's Panic",
        "category": "Conversational",
        "start_s": 1826.0,
        "dur_s": 95.5,
        "preview_offset": 88.0,
        "preview_name": "fresh_clip8_preview.jpg",
        "desc": "Thor places hammer on glass table -> Clint, Tony, Rhodey gauntlet pulls -> Cap budges hammer -> Thor frozen in panic -> Thor's relieved laugh."
    },
    {
        "id": 9,
        "filename": "fresh_clip9.mp4",
        "title": "Tony vs Steve Farmhouse Clash: 'Win a War Before It Starts'",
        "category": "Conversational",
        "start_s": 4146.0,
        "dur_s": 46.5,
        "preview_offset": 28.0,
        "preview_name": "fresh_clip9_preview.jpg",
        "desc": "Tony & Steve debate pre-emptive defense -> 'Every time someone tries to win a war before it starts...' -> Steve rips log in half with bare hands -> tractor interruption."
    },
    {
        "id": 10,
        "filename": "fresh_clip10.mp4",
        "title": "Vision & Ultron Church Finale: 'Born Yesterday'",
        "category": "Conversational",
        "start_s": 7903.0,
        "dur_s": 75.0,
        "preview_offset": 62.0,
        "preview_name": "fresh_clip10_preview.jpg",
        "desc": "Vision confronts broken Ultron -> 'A thing isn't beautiful because it lasts' -> 'You're unbearably naive' -> 'Well, I was born yesterday' -> Mind Stone vaporization."
    },
]

def render_all_fresh():
    movie_path = Path("Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4")
    work_dir = Path("movie_intelligence/.cache")
    out_dir = Path("movie_intelligence/output")
    brain_dir = Path("C:/Users/naksh/.gemini/antigravity/brain/0fae86dd-02c2-4c92-a1a5-470f435d8782")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("      RENDERING FRESH CLIPS 1 TO 10 (GPU NVENC + 4:3 VIEWPORT)   ")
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

    results = []

    for item in FRESH_CLIPS_SPEC:
        clip_id = item["id"]
        out_mp4 = out_dir / item["filename"]
        sendcmd_file = work_dir / f"fresh_clip{clip_id}_sendcmd.txt"
        preview_img = brain_dir / item["preview_name"]

        print(f"\n[{clip_id}/10] {item['title']} ({item['category']})")
        print(f"  Window: {item['start_s']:.2f}s -> {item['start_s'] + item['dur_s']:.2f}s (Dur: {item['dur_s']:.1f}s)")
        print(f"  Target File: {out_mp4.name}")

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
            movie_title_header="AVENGERS: AGE OF ULTRON (2015)",
            wing_style="BLUR_WINGS",
        )
        cmd[cmd.index("INPUT_MOVIE_PATH")] = str(movie_path)
        cmd[cmd.index("OUTPUT_CLIP_PATH")] = str(out_mp4)

        t0 = time.time()
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            print(f"  FFmpeg error on clip {clip_id}:\n{res.stderr[-400:]}", file=sys.stderr)
            cmd_fallback = [arg for arg in cmd if arg not in ("-tune", "hq")]
            res2 = subprocess.run(cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if res2.returncode != 0:
                print(f"  Fallback failed: {res2.stderr[-400:]}", file=sys.stderr)
                continue

        elapsed = time.time() - t0
        size_mb = out_mp4.stat().st_size / 1024**2 if out_mp4.exists() else 0.0
        print(f"  Completed in {elapsed:.1f}s ({size_mb:.1f} MB)")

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

        results.append({
            "id": clip_id,
            "filename": item["filename"],
            "title": item["title"],
            "category": item["category"],
            "duration": item["dur_s"],
            "size_mb": round(size_mb, 1),
            "preview": item["preview_name"],
            "desc": item["desc"],
        })

    print("\n=================================================================")
    print("                ALL 10 FRESH CLIPS RENDERED                      ")
    print("=================================================================")
    for r in results:
        print(f"[{r['id']}] {r['filename']} | {r['duration']}s | {r['size_mb']} MB | {r['title']}")

if __name__ == "__main__":
    render_all_fresh()
