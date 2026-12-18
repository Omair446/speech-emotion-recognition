#!/usr/bin/env python3
"""
Download CREMA-D and RAVDESS from the Hugging Face Hub and build one training set.

    python scripts/prepare_data.py data

Result: data/wav/*.wav (16 kHz mono, silence trimmed) and data/manifest.csv with a
speaker-independent split: 14 CREMA-D + 4 RAVDESS actors for test, 9 + 2 for validation,
everyone else for training. 6 emotions: angry, disgust, fear, happy, neutral, sad
(RAVDESS "calm" and "surprised" are left out).
"""
import csv
import io
import random
import sys
import tarfile
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

base = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
raw = base / "_raw"
raw.mkdir(parents=True, exist_ok=True)
FILES = {
    "crema_d.tar.gz": "https://huggingface.co/datasets/myleslinder/crema-d/resolve/main/data/crema_d.tar.gz",
    "rav0.parquet": "https://huggingface.co/datasets/xbgoose/ravdess/resolve/main/data/train-00000-of-00002-94d632c9f1f51bbe.parquet",
    "rav1.parquet": "https://huggingface.co/datasets/xbgoose/ravdess/resolve/main/data/train-00001-of-00002-bcaf733d4b46d6b2.parquet",
}
for name, url in FILES.items():
    if not (raw / name).exists():
        print("downloading", name, "...")
        urllib.request.urlretrieve(url, raw / name)
if not (raw / "crema").exists():
    with tarfile.open(raw / "crema_d.tar.gz") as t:
        t.extractall(raw / "crema")

RAW, OUT = raw, base
(OUT / "wav").mkdir(parents=True, exist_ok=True)
CREMA = {"ANG": "angry", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
RAV = {"angry": "angry", "disgust": "disgust", "fearful": "fear", "happy": "happy", "neutral": "neutral", "sad": "sad"}

def clean(y, sr):
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
    yt, idx = librosa.effects.trim(y, top_db=35)
    s, e = max(0, idx[0] - 1600), min(len(y), idx[1] + 1600)   # keep 0.1 s of air on each side
    return y[s:e].astype(np.float32)

rows = []
for f in sorted((RAW / "crema/data/AudioWAV").glob("*.wav")):
    actor, _, emo, _ = f.stem.split("_")
    y, sr = sf.read(f)
    name = f"crema_{f.stem}.wav"
    sf.write(OUT / "wav" / name, clean(y, sr), 16000)
    rows.append({"file": name, "dataset": "crema", "speaker": f"crema_{actor}", "label": CREMA[emo]})
for p in ("rav0.parquet", "rav1.parquet"):
    for r in pq.read_table(RAW / p, columns=["audio", "emotion", "actor", "vocal_channel"]).to_pylist():
        if r["emotion"] not in RAV or r["vocal_channel"] != "speech":
            continue
        y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
        name = "ravdess_" + Path(r["audio"]["path"]).stem + ".wav"
        sf.write(OUT / "wav" / name, clean(y, sr), 16000)
        rows.append({"file": name, "dataset": "ravdess", "speaker": f"ravdess_{r['actor']:02d}", "label": RAV[r["emotion"]]})

# unseen speakers for val/test: 9+14 CREMA actors, 2+4 RAVDESS actors
rng = random.Random(0)
crema = sorted({r["speaker"] for r in rows if r["dataset"] == "crema"}); rng.shuffle(crema)
rav = sorted({r["speaker"] for r in rows if r["dataset"] == "ravdess"}); rng.shuffle(rav)
test = set(crema[:14] + rav[:4]); val = set(crema[14:23] + rav[4:6])
for r in rows:
    r["split"] = "test" if r["speaker"] in test else "val" if r["speaker"] in val else "train"
with open(OUT / "manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file", "dataset", "speaker", "label", "split"]); w.writeheader(); w.writerows(rows)
from collections import Counter
print(len(rows), Counter(r["split"] for r in rows), Counter(r["label"] for r in rows))
print("test speakers", sorted(test))
