"""
Find Exact Shot Boundaries and Causal Closures for Fresh Clips
File: movie_intelligence/find_fresh_clips.py
"""

import json
from pathlib import Path

def main():
    shots_path = Path("movie_intelligence/.cache/Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY_shots.json")
    shots = json.loads(shots_path.read_text())

    def analyze_range(t0_s, t1_s, name):
        print(f"\n==========================================")
        print(f"Candidate: {name} (Target ~{t0_s}s - {t1_s}s)")
        print(f"==========================================")
        in_range = [s for s in shots if s["start_ms"] >= (t0_s - 5) * 1000 and s["end_ms"] <= (t1_s + 10) * 1000]
        for s in in_range:
            dur = (s["end_ms"] - s["start_ms"]) / 1000.0
            print(f"  Shot {s['shot_index']}: {s['start_ms']/1000:.2f}s -> {s['end_ms']/1000:.2f}s (dur={dur:.2f}s, mot={s['mean_motion']:.2f})")

    analyze_range(1825.0, 1918.0, "Mjolnir Party Contest")
    analyze_range(4140.0, 4195.0, "Steve vs Tony Wood Chopping")
    analyze_range(7900.0, 7978.0, "Vision and Ultron Church Philosophical Finale")

if __name__ == "__main__":
    main()

def print_church():
    shots_path = Path("movie_intelligence/.cache/Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY_shots.json")
    shots = json.loads(shots_path.read_text())
    print("=== Church Finale Shots (Shot 2488 to 2498) ===")
    for s in shots[2488:]:
        dur = (s["end_ms"] - s["start_ms"]) / 1000.0
        print(f"  Shot {s['shot_index']}: {s['start_ms']/1000:.2f}s -> {s['end_ms']/1000:.2f}s (dur={dur:.2f}s, mot={s['mean_motion']:.2f})")

if __name__ == "__main__":
    print_church()
