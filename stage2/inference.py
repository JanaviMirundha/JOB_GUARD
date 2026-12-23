"""Load a trained Stage 2 model for local prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from stage2.train import MAX_LENGTH, predict_scores


class DistilBERTClassifier:
    def __init__(self, model_dir: Path, device_name: str | None = None):
        metadata_path = model_dir / "jobguard_metadata.json"
        if not (model_dir / "config.json").is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"No trained JobGuard DistilBERT model found at {model_dir}."
            )
        self.metadata: dict[str, Any] = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )
        self.threshold = float(self.metadata["threshold"])
        if not 0 <= self.threshold <= 1:
            raise ValueError("Saved model threshold must be between 0 and 1.")
        self.device = torch.device(
            device_name or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, trust_remote_code=False
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, trust_remote_code=False, use_safetensors=True
        ).to(self.device)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 2), dtype=np.float32)
        fake_scores, _ = predict_scores(
            self.model,
            self.tokenizer,
            texts,
            self.device,
            max_length=int(self.metadata.get("max_length", MAX_LENGTH)),
        )
        return np.column_stack((1 - fake_scores, fake_scores))

    def predict(self, text: str) -> dict[str, float | str]:
        probability = float(self.predict_proba([text])[0, 1])
        return {
            "risk_score": probability,
            "threshold": self.threshold,
            "assessment": (
                "review" if probability >= self.threshold else "no_strong_signal"
            ),
        }
