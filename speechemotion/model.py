"""
Speech emotion model.

A pretrained self-supervised speech encoder (DistilHuBERT by default) turns raw 16 kHz audio into
frame features. Emotion lives in how something is said, and different layers capture different parts
of it (pitch and energy low down, more abstract cues higher up), so the classifier sees the mean and
standard deviation over time of every layer.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad"]


class EmotionClassifier(nn.Module):
    """
    Raw audio -> pretrained speech encoder -> mean and standard deviation of every layer over time
    -> small MLP. With `freeze_encoder=True` only the MLP learns (fast, works on a CPU); with False
    the transformer layers are fine-tuned too (better, needs a GPU).
    """

    def __init__(self, backbone: str = "ntu-spml/distilhubert", labels: list[str] | None = None,
                 pretrained: bool = True, freeze_encoder: bool = True):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        self.backbone_name = backbone
        self.labels = labels or EMOTIONS
        base = AutoModel.from_pretrained(backbone) if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(backbone))
        self.encoder = base
        if freeze_encoder:
            for p in base.parameters():
                p.requires_grad = False
        self.freeze_encoder = freeze_encoder
        n_states = base.config.num_hidden_layers + 1
        self.feat_dim = 2 * base.config.hidden_size * n_states
        self.register_buffer("feat_mean", torch.zeros(self.feat_dim))   # set from the training data
        self.register_buffer("feat_std", torch.ones(self.feat_dim))
        self.head = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(self.feat_dim, 512), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(512, len(self.labels)),
        )

    def utterance_features(self, wav: torch.Tensor) -> torch.Tensor:
        """(B, samples) at 16 kHz -> one vector per clip: mean and std over time of every layer."""
        states = self.encoder(wav, output_hidden_states=True).hidden_states
        return torch.cat([torch.cat([h.mean(1), h.std(1)], dim=-1) for h in states], dim=-1)

    def classify(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head((feats - self.feat_mean) / self.feat_std)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Raw 16 kHz audio (B, samples) -> logits (B, n_emotions)."""
        return self.classify(self.utterance_features(wav))

    # ---------------------------------------------------------------- saving
    def save(self, path: str | Path, extra: dict | None = None) -> None:
        """Saves only what we trained (classifier + feature statistics, ~10 MB). The frozen encoder is the
        public pretrained one and is downloaded from the Hugging Face Hub when the model is loaded."""
        state = {k: v for k, v in self.state_dict().items()
                 if not (self.freeze_encoder and k.startswith("encoder."))}
        torch.save({"state_dict": state, "backbone": self.backbone_name, "labels": self.labels,
                    "freeze_encoder": self.freeze_encoder, "extra": extra or {}}, Path(path))

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "EmotionClassifier":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        frozen = ckpt.get("freeze_encoder", True)
        model = cls(ckpt["backbone"], ckpt["labels"], pretrained=frozen, freeze_encoder=frozen)
        model.load_state_dict(ckpt["state_dict"], strict=not frozen)
        model.extra = ckpt.get("extra", {})
        return model.eval()


def probabilities(logits: torch.Tensor, labels: list[str]) -> dict[str, float]:
    p = F.softmax(logits, dim=-1).flatten().tolist()
    return dict(sorted(zip(labels, p), key=lambda kv: -kv[1]))


def describe(path: str | Path) -> str:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return json.dumps({"backbone": ckpt["backbone"], "labels": ckpt["labels"], **ckpt.get("extra", {})}, indent=2)
