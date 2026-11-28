import subprocess
import json
import glob
import os

files = sorted(glob.glob('movie_intelligence/output/fresh_clip*.mp4'), key=lambda x: int(''.join(filter(str.isdigit, os.path.basename(x)))))
print("=" * 65)
print(f"{'Filename':<18} | {'Duration (s)':<12} | {'Size (MB)':<10} | {'Status':<10}")
print("=" * 65)
for f in files:
    cmd = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration,size', '-of', 'json', f]
    out = subprocess.check_output(cmd)
    d = json.loads(out)
    dur = float(d['format']['duration'])
    sz = os.path.getsize(f) / (1024 * 1024)
    print(f"{os.path.basename(f):<18} | {dur:<12.2f} | {sz:<10.2f} | OK")
print("=" * 65)
