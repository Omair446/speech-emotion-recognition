#!/usr/bin/env python3
"""
Train the speech emotion classifier.

Step 1 runs the frozen pretrained encoder once over every clip and keeps one vector per clip (mean
and std of every layer). Step 2 trains a small MLP on those vectors, which takes seconds. So the
whole thing runs on a laptop CPU; a GPU only makes step 1 faster.

    python scripts/train.py --data data                                         # DistilHuBERT
    python scripts/train.py --data data --backbone microsoft/wavlm-base-plus    # bigger, more accurate

Speakers in val and test never appear in training (prepare_data.py), so the scores show how the
model does on voices it has never heard.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from speechemotion.model import EMOTIONS, EmotionClassifier  # noqa: E402

MAX_SAMPLES = 16000 * 6


def parse_args():
    p = argparse.ArgumentParser(description="Train the speech emotion classifier")
    p.add_argument("--data", default="data", help="folder with manifest.csv and wav/ (from prepare_data.py)")
    p.add_argument("--backbone", default="ntu-spml/distilhubert")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=str(ROOT / "weights" / "emotion_model.pt"))
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_clip(path: Path) -> np.ndarray:
    y, _ = sf.read(path, dtype="float32")
    if len(y) > MAX_SAMPLES:                     # the middle 6 s is plenty for one emotion
        s = (len(y) - MAX_SAMPLES) // 2
        y = y[s:s + MAX_SAMPLES]
    return np.pad(y, (0, max(0, 8000 - len(y))))


@torch.inference_mode()
def extract(model, rows, data: Path, device) -> dict[str, np.ndarray]:
    cache = data / f"features_{model.backbone_name.replace('/', '_')}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    print(f"Running the encoder over {len(rows)} clips (once, then cached)...")
    out, t0 = {}, time.time()
    for i, r in enumerate(rows):
        wav = torch.from_numpy(load_clip(data / "wav" / r["file"]))[None].to(device)
        out[r["file"]] = model.utterance_features(wav)[0].float().cpu().numpy()
        if i % 1000 == 0:
            print(f"  {i}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    np.savez(cache, **out)
    return out


def metrics(y_true, y_pred, labels) -> dict:
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    recall = cm.diagonal() / cm.sum(1).clip(min=1)
    precision = cm.diagonal() / cm.sum(0).clip(min=1)
    f1 = 2 * precision * recall / (precision + recall).clip(min=1e-9)
    return {"accuracy": round(float(cm.diagonal().sum() / cm.sum()), 4), "macro_f1": round(float(f1.mean()), 4),
            "per_class": {lb: {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f), 4)}
                          for lb, p, r, f in zip(labels, precision, recall, f1)},
            "confusion_matrix": cm.tolist(), "labels": labels}


def main():
    a = parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    data = Path(a.data)
    rows = list(csv.DictReader(open(data / "manifest.csv")))
    model = EmotionClassifier(a.backbone, EMOTIONS).to(a.device)
    feats = extract(model, rows, data, a.device)

    def tensors(split):
        rs = [r for r in rows if r["split"] == split]
        x = torch.tensor(np.stack([feats[r["file"]] for r in rs]), dtype=torch.float32)
        y = torch.tensor([EMOTIONS.index(r["label"]) for r in rs])
        return x.to(a.device), y.to(a.device), rs

    xtr, ytr, _ = tensors("train")
    xva, yva, _ = tensors("val")
    xte, yte, rte = tensors("test")
    model.feat_mean.copy_(xtr.mean(0))
    model.feat_std.copy_(xtr.std(0).clamp(min=1e-5))
    print({"train": len(xtr), "val": len(xva), "test": len(xte)})

    # standardise once; the head trains on standardised vectors (classify() does the same at inference)
    ztr = (xtr - model.feat_mean) / model.feat_std
    zva = (xva - model.feat_mean) / model.feat_std
    head = model.head
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, best_state, history = -1.0, None, []
    for ep in range(1, a.epochs + 1):
        head.train()
        perm = torch.randperm(len(ztr), device=a.device)
        total = 0.0
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            x = ztr[idx] + 0.05 * torch.randn_like(ztr[idx])       # light feature noise
            loss = F.cross_entropy(head(x), ytr[idx], label_smoothing=0.1)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        sched.step()
        head.eval()
        with torch.no_grad():
            val = metrics(yva.tolist(), head(zva).argmax(-1).tolist(), EMOTIONS)
        history.append({"epoch": ep, "loss": round(total / len(xtr), 4), "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        if val["macro_f1"] > best:
            best, best_state = val["macro_f1"], {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0:
            print(f"epoch {ep:3d}  loss {total / len(xtr):.3f}  val acc {val['accuracy']:.3f}  val F1 {val['macro_f1']:.3f}")

    model.load_state_dict(best_state)
    model.eval()
    model.encoder.eval()
    with torch.no_grad():
        test = metrics(yte.tolist(), model.classify(xte).argmax(-1).tolist(), EMOTIONS)
        val = metrics(yva.tolist(), model.classify(xva).argmax(-1).tolist(), EMOTIONS)
    best_epoch = max(history, key=lambda h: h["val_macro_f1"])["epoch"]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out, {"best_epoch": best_epoch, "val": {k: val[k] for k in ("accuracy", "macro_f1")},
                     "test": {k: test[k] for k in ("accuracy", "macro_f1")}})
    report = {"backbone": a.backbone, "best_epoch": best_epoch, "val": val, "test": test, "history": history,
              "test_speakers": sorted({r["speaker"] for r in rte})}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(f"\nTest on unseen speakers: accuracy {test['accuracy']:.3f}  macro F1 {test['macro_f1']:.3f}")
    for lb, v in test["per_class"].items():
        print(f"  {lb:<8} recall {v['recall']:.3f}  precision {v['precision']:.3f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
