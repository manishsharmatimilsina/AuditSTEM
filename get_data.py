"""Download the 107 WSe2 images and annotations (about 90 MB) from EMSeek, at the exact version we used.

  python get_data.py

Every file is checked against the SHA-256 of the copy used in the study. Safe to re-run: finished files are skipped.
"""
import hashlib, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT/"data-quality-audit/physics-evidence/wse2-full"
BASE = "https://huggingface.co/datasets/gary23ai/EMSeek/resolve/8f4a987c78af743098459e5d467f2c1b5f5c11b3/atomic_defects/WSe2/"
WANTED = json.loads((ROOT/"accuracy/dataset-sha256.json").read_text())

def fetch(item):
    name, digest = item; path = TARGET/name
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest: return
    for attempt in range(5):
        try:
            with urllib.request.urlopen(BASE+name, timeout=60) as r: data = r.read()
            break
        except OSError:
            if attempt == 4: raise
            time.sleep(2**attempt*2)
    if hashlib.sha256(data).hexdigest() != digest: raise SystemExit(f"{name} does not match the version used in the study.")
    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)

if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(fetch, WANTED.items()), 1):
            if i % 40 == 0 or i == len(WANTED): print(f"{i}/{len(WANTED)} files ready", flush=True)
    print("Dataset ready in", TARGET)
