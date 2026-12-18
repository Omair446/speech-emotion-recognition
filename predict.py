#!/usr/bin/env python3
"""
Recognise the emotion in speech.

    python predict.py --audio hello.wav
    python predict.py --audio recordings/          # every audio file in a folder (+ CSV report)
    python predict.py --audio interview.mp3        # long audio: timeline of 3-second windows
    python predict.py --mic 4                      # record 4 seconds from the microphone (needs sounddevice)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from speechemotion import EmotionRecognizer

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".webm", ".mp4", ".wma"}


def bar(p: float, width: int = 24) -> str:
    return "█" * round(p * width) + "·" * (width - round(p * width))


def show(name: str, res) -> None:
    print(f"\n{name}  ({res.duration:.1f}s)  ->  {res.emotion.upper()}  {res.confidence:.0%}")
    for emo, p in res.scores.items():
        print(f"   {emo:<8} {bar(p)} {p:6.1%}")
    if res.segments:
        print("   timeline:")
        for s in res.segments:
            print(f"     {s.start:6.1f}-{s.end:5.1f}s  {s.emotion:<8} {s.confidence:.0%}")


def main() -> None:
    p = argparse.ArgumentParser(description="Speech emotion recognition")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--audio", help="audio file or folder")
    g.add_argument("--mic", type=float, metavar="SECONDS", help="record from the microphone")
    p.add_argument("--weights", default=None, help="model file (default: newest in weights/)")
    p.add_argument("--json", default=None, help="also save results to this JSON file")
    a = p.parse_args()

    rec = EmotionRecognizer(a.weights)
    results = {}
    if a.mic:
        try:
            import sounddevice as sd
        except ImportError:
            sys.exit("Recording needs: pip install sounddevice")
        print(f"Recording {a.mic:.0f} s... speak now")
        audio = sd.rec(int(a.mic * 16000), samplerate=16000, channels=1, dtype="float32")
        sd.wait()
        res = rec.predict(audio[:, 0])
        show("microphone", res)
        results["microphone"] = res.to_dict()
    else:
        src = Path(a.audio)
        files = sorted(f for f in src.rglob("*") if f.suffix.lower() in AUDIO_EXTS) if src.is_dir() else [src]
        if not files:
            sys.exit(f"No audio found at {src}")
        for f in files:
            try:
                res = rec.predict(f)
            except Exception as e:
                print(f"\n{f.name}: skipped ({e})")
                continue
            show(f.name, res)
            results[str(f)] = res.to_dict()
        if src.is_dir():
            out = src / "emotions.csv"
            with open(out, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["file", "emotion", "confidence", *rec.labels])
                for f, r in results.items():
                    w.writerow([f, r["emotion"], r["confidence"], *[r["scores"][lb] for lb in rec.labels]])
            print(f"\nReport: {out}")
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
