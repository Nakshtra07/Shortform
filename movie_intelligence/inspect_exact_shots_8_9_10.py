"""
Get Exact Shots for Clips 8, 9, 10
File: movie_intelligence/inspect_exact_shots_8_9_10.py
"""

import json
from pathlib import Path

shots = json.loads(Path("movie_intelligence/.cache/Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY_shots.json").read_text())

def print_shots(t0, t1, label):
    print(f"\n=== {label} [{t0:.1f}s -> {t1:.1f}s] ===")
    matched = [s for s in shots if s["end_ms"] >= t0 * 1000 and s["start_ms"] <= t1 * 1000]
    for s in matched:
        dur = (s["end_ms"] - s["start_ms"]) / 1000.0
        print(f"  Shot {s['shot_index']}: {s['start_ms']/1000:7.2f}s -> {s['end_ms']/1000:7.2f}s | dur={dur:5.2f}s | motion={s['mean_motion']:5.2f}")

print_shots(1650.0, 1770.0, "ACTUAL MJOLNIR PARTY CONTEST")
print_shots(4115.0, 4195.0, "ACTUAL WOODCHOPPING FULL SCENE")
print_shots(7618.0, 7715.0, "ACTUAL VISION & ULTRON CHURCH FINALE")
