"""
Verify All 10 Scenes: Dialogue, Frames, and Exact Boundaries
File: movie_intelligence/verify_all_10_scenes.py
"""

import subprocess
import soundfile as sf
from pathlib import Path
from faster_whisper import WhisperModel

movie_path = "Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY.mp4"
wav_path = "movie_intelligence/.cache/Avengers.Age.of.Ultron.2015.1080p.BluRay.x264.YIFY_vocal_16k.wav"
model = WhisperModel("base.en", device="cpu", compute_type="int8")

def probe(t0, dur, label):
    tmp = f"probe_{label}.wav"
    subprocess.run(["ffmpeg", "-y", "-ss", str(t0), "-t", str(dur), "-i", wav_path, "-ac", "1", "-ar", "16000", tmp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    data, sr = sf.read(tmp, dtype="float32")
    segs, _ = model.transcribe(data)
    print(f"\n=== PROBE: {label} [{t0:.1f}s -> {t0+dur:.1f}s] ===")
    for s in segs:
        print(f"  [{t0+s.start:.1f}s -> {t0+s.end:.1f}s]: {s.text}")

def main():
    # 1. Vision Awakening: check 5510 to 5590
    probe(5515, 80, "clip1_vision")
    # 2. Hulkbuster: check 3340 to 3540
    probe(3340, 50, "clip2_hulkbuster_start")
    probe(3500, 45, "clip2_hulkbuster_end")
    # 3. Hawkeye Speech: check 6355 to 6420
    probe(6355, 65, "clip3_hawkeye_speech")
    # 4. Wanda Grief & Hex: check 7220 to 7320
    probe(7220, 90, "clip4_wanda_hex")
    # 5. Seoul Highway: check 4750 to 4830
    probe(4750, 60, "clip5_highway")
    # 6. Black Widow Motorcycle: check 4880 to 4960
    probe(4880, 60, "clip6_widow")
    # 7. Opening splash: check 60 to 110
    probe(60, 50, "clip7_opening")
    # 8. Mjolnir Party: check 1825 to 1925
    probe(1825, 95, "clip8_mjolnir")
    # 9. Woodchop: check 4140 to 4200
    probe(4140, 60, "clip9_woodchop")
    # 10. Church finale: check 7900 to 7980
    probe(7900, 80, "clip10_church")

if __name__ == "__main__":
    main()
