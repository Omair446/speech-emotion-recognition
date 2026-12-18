#!/usr/bin/env python3
"""
Export the model to ONNX: raw 16 kHz audio in, emotion probabilities out (any length).

    python scripts/export_onnx.py --weights weights/emotion_distilhubert.pt            # fp32
    python scripts/export_onnx.py --weights weights/emotion_distilhubert.pt --int8     # ~4x smaller, for browsers/phones
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from speechemotion.model import EmotionClassifier  # noqa: E402


class WithSoftmax(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, audio):
        return torch.softmax(self.m(audio), dim=-1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--int8", action="store_true", help="also write a dynamically quantised int8 copy")
    a = p.parse_args()

    model = WithSoftmax(EmotionClassifier.load(a.weights)).eval()
    out = Path(a.out) if a.out else Path(a.weights).with_suffix(".onnx")
    dummy = torch.randn(1, 48000)
    torch.onnx.export(model, (dummy,), str(out), input_names=["audio"], output_names=["probs"],
                      dynamic_axes={"audio": {1: "samples"}}, opset_version=17, dynamo=False)
    meta = {"labels": model.m.labels, "sample_rate": 16000, "backbone": model.m.backbone_name}
    out.with_name(out.name + ".json").write_text(json.dumps(meta, indent=2))
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")

    import onnxruntime as ort

    x = np.random.randn(1, 40000).astype(np.float32) * 0.1
    ref = model(torch.from_numpy(x)).detach().numpy()
    got = ort.InferenceSession(str(out)).run(None, {"audio": x})[0]
    print("max difference vs PyTorch:", float(np.abs(ref - got).max()))
    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q = out.with_name(out.stem + "_int8.onnx")
        quantize_dynamic(str(out), str(q), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm", "Conv"])
        got_q = ort.InferenceSession(str(q)).run(None, {"audio": x})[0]
        print("wrote", q, f"{q.stat().st_size / 1e6:.1f} MB", "| max difference:", float(np.abs(ref - got_q).max()))


if __name__ == "__main__":
    main()
