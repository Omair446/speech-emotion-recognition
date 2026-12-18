#!/usr/bin/env python3
"""
Web app: record your voice or upload a clip and see the emotion.

    python app.py              # http://127.0.0.1:7860
    python app.py --share      # public link (Colab / Kaggle / phone)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import numpy as np

from speechemotion import EmotionRecognizer

ROOT = Path(__file__).resolve().parent
COLORS = {"angry": "#d7263d", "disgust": "#6a8d3a", "fear": "#7b4fa0", "happy": "#f2a900",
          "neutral": "#7d8791", "sad": "#2f6fb0"}
CSS = """.verdict{border-radius:10px;padding:14px 18px;color:#fff;font-size:1.3rem;font-weight:700}
.verdict small{display:block;font-weight:400;font-size:.9rem;opacity:.92;margin-top:4px}"""


def verdict(res) -> str:
    c = COLORS.get(res.emotion, "#555")
    second = list(res.scores.items())[1]
    return (f'<div class="verdict" style="background:{c}">{res.emotion.capitalize()} · {res.confidence:.0%}'
            f'<small>next: {second[0]} {second[1]:.0%} · {res.duration:.1f} s of audio</small></div>')


def build(rec: EmotionRecognizer) -> gr.Blocks:
    def run(audio):
        if audio is None:
            return '<div class="verdict" style="background:#5b6470">Record or upload a clip first</div>', None, []
        sr, y = audio
        y = y.astype(np.float32)
        if np.issubdtype(audio[1].dtype, np.integer):
            y /= np.iinfo(audio[1].dtype).max
        try:
            res = rec.predict(y, sr)
        except ValueError as e:
            return f'<div class="verdict" style="background:#5b6470">{e}</div>', None, []
        scores = {k: v for k, v in res.scores.items()}
        rows = [[f"{s.start:.1f}-{s.end:.1f}s", s.emotion, round(s.confidence, 3)] for s in res.segments]
        return verdict(res), scores, rows

    with gr.Blocks(title="Speech Emotion Recognition") as demo:
        gr.Markdown("# Speech Emotion Recognition\n"
                    f"Model `{rec.weights.name}` · emotions: {', '.join(rec.labels)}. "
                    "Speak a sentence in an angry, happy, sad... voice. The words don't matter, the tone does.")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Your voice")
                btn = gr.Button("Recognise emotion", variant="primary")
                samples = sorted(str(p) for p in (ROOT / "samples").glob("*.wav"))
                if samples:
                    gr.Examples(samples, inputs=audio, label="Test clips from speakers the model never heard")
            with gr.Column():
                out = gr.HTML('<div class="verdict" style="background:#5b6470">Waiting for audio</div>')
                label = gr.Label(num_top_classes=6, label="All emotions")
                timeline = gr.Dataframe(headers=["time", "emotion", "confidence"],
                                        label="Timeline (recordings longer than 6 s)", interactive=False)
        btn.click(run, audio, [out, label, timeline])
    return demo


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=None)
    p.add_argument("--share", action="store_true")
    p.add_argument("--host", default=None)
    p.add_argument("--port", type=int, default=None)
    a = p.parse_args()
    build(EmotionRecognizer(a.weights)).queue().launch(share=a.share, server_name=a.host, server_port=a.port,
                                                       theme=gr.themes.Soft(), css=CSS)


if __name__ == "__main__":
    main()
