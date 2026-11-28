"""
Inspector for all 10 Scenes: Frames, Shots, and Audio Details
File: movie_intelligence/inspect_scene_details.py
"""

import json
from pathlib import Path

def main():
    shots = json.loads(Path("movie_intelligence/.cache/Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY_shots.json").read_text())

    def inspect_range(label, t0, t1):
        print(f"\n=======================================================")
        print(f"SCENE: {label} [{t0:.1f}s -> {t1:.1f}s]")
        print(f"=======================================================")
        matched = [s for s in shots if s["end_ms"] >= t0 * 1000 and s["start_ms"] <= t1 * 1000]
        for s in matched:
            dur = (s["end_ms"] - s["start_ms"]) / 1000.0
            print(f"  Shot {s['shot_index']}: {s['start_ms']/1000:7.2f}s -> {s['end_ms']/1000:7.2f}s | dur={dur:5.2f}s | motion={s['mean_motion']:5.2f}")

    inspect_range("1. Vision Awakening", 5510.0, 5600.0)
    inspect_range("2. Hulk vs Hulkbuster", 3340.0, 3550.0)
    inspect_range("3. Hawkeye Speech", 6290.0, 6380.0)
    inspect_range("4. Wanda Hex Shockwave", 7240.0, 7330.0)
    inspect_range("5. Seoul Highway Chase", 4740.0, 4830.0)
    inspect_range("6. Black Widow Motorcycle", 4880.0, 4970.0)
    inspect_range("7. Opening Forest Splash", 50.0, 110.0)
    inspect_range("8. Mjolnir Party Contest", 1825.0, 1925.0)
    inspect_range("9. Tony vs Steve Woodchop", 4140.0, 4200.0)
    inspect_range("10. Vision & Ultron Church", 7900.0, 7990.0)

if __name__ == "__main__":
    main()
