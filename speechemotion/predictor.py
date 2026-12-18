"""High-level API: emotion of a clip, or a timeline of emotions for a long recording."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .audio import SR, is_silent, load_audio, trim_silence
from .model import EmotionClassifier

ROOT = Path(__file__).resolve().parents[1]


def default_weights() -> Path:
    found = sorted((ROOT / "weights").glob("*.pt"), key=lambda p: -p.stat().st_mtime)
    if not found:
        raise FileNotFoundError("No model in weights/. Train one with scripts/train.py")
    return found[0]


@dataclass
class Segment:
    start: float
    end: float
    emotion: str
    confidence: float
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class Result:
    emotion: str
    confidence: float
    scores: dict[str, float]           # every emotion's probability, highest first
    duration: float
    segments: list[Segment] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {"emotion": self.emotion, "confidence": round(self.confidence, 4),
             "scores": {k: round(v, 4) for k, v in self.scores.items()}, "duration_s": round(self.duration, 2)}
        if self.segments:
            d["segments"] = [{"start": round(s.start, 2), "end": round(s.end, 2), "emotion": s.emotion,
                              "confidence": round(s.confidence, 4)} for s in self.segments]
        return d


class EmotionRecognizer:
    """
    rec = EmotionRecognizer()                   # newest model in weights/
    rec.predict("hello.wav").emotion            # 'happy'
    rec.predict("call_recording.mp3")           # long audio: also .segments, a 3-second timeline
    """

    def __init__(self, weights: str | Path | None = None, device: str | None = None,
                 window: float = 3.0, hop: float = 1.5):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.weights = Path(weights) if weights else default_weights()
        self.model = EmotionClassifier.load(self.weights, self.device).to(self.device)
        self.labels = self.model.labels
        self.window, self.hop = window, hop

    @torch.inference_mode()
    def _scores(self, y: np.ndarray) -> np.ndarray:
        y = np.pad(y, (0, max(0, SR // 2 - len(y))))
        logits = self.model(torch.from_numpy(y)[None].to(self.device))
        return torch.softmax(logits, -1)[0].cpu().numpy()

    def predict(self, audio: str | Path | np.ndarray, sr: int = SR) -> Result:
        if isinstance(audio, (str, Path)):
            y = load_audio(audio)
        else:
            from .audio import resample

            y = resample(np.asarray(audio, dtype=np.float32).reshape(-1) if np.ndim(audio) == 1
                         else np.asarray(audio, dtype=np.float32).mean(axis=1), sr)
        duration = len(y) / SR
        y = trim_silence(y)
        if is_silent(y):
            raise ValueError("The audio is silent or too quiet to analyse")

        segments = []
        if len(y) <= 6 * SR:          # one utterance: score it whole, like the training clips
            probs = self._scores(y)
        else:                         # long recording: 3 s windows, overall = average of voiced windows
            win, hop = int(self.window * SR), int(self.hop * SR)
            all_probs = []
            for s in range(0, len(y) - win // 2, hop):
                chunk = y[s:s + win]
                if len(chunk) < SR or is_silent(chunk):
                    continue
                p = self._scores(chunk)
                all_probs.append(p)
                k = int(p.argmax())
                segments.append(Segment(s / SR, min(len(y), s + win) / SR, self.labels[k], float(p[k]),
                                        dict(zip(self.labels, map(float, p)))))
            if not all_probs:
                raise ValueError("No speech found in the audio")
            probs = np.mean(all_probs, axis=0)
        order = np.argsort(-probs)
        scores = {self.labels[i]: float(probs[i]) for i in order}
        top = self.labels[int(order[0])]
        return Result(top, float(probs[order[0]]), scores, duration, segments)
