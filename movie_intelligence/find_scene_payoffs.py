"""
Probe timestamps for Hulkbuster fight climax and Vision scene climax.
"""
import subprocess
from pathlib import Path

movie_path = "Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4"
scratch_dir = Path("movie_intelligence/.cache/probes")
scratch_dir.mkdir(parents=True, exist_ok=True)

# Probe Hulkbuster battle climax: 58m to 61m
for t in [3450, 3500, 3540, 3560, 3580, 3600, 3610, 3620, 3630, 3640, 3650]:
    out_img = scratch_dir / f"hb_{t}s.jpg"
    cmd = ["ffmpeg", "-y", "-ss", str(t), "-i", movie_path, "-frames:v", "1", "-q:v", "3", str(out_img)]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

print("Hulkbuster frames extracted.")
