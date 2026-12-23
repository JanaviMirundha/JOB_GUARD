"""Fine-tune DistilBERT using the existing Stage 1 data splits."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "processed"
DEFAULT_OUTPUT_DIR = ROOT / "models" / "stage2"
REPORT_PATH = ROOT / "reports" / "stage2_metrics.json"
DEFAULT_MODEL = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 256
SEED = 42


class PostingDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray | None = None):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> tuple[str, int | None]:
        label = int(self.labels[index]) if self.labels is not None else None
        return self.texts[index], label


def load_split(path: Path) -> tuple[list[str], np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing split {path}. Run `python stage1.py` before Stage 2."
        )
    frame = pd.read_csv(path, usecols=["combined_text", "fraudulent"])
    labels = pd.to_numeric(frame["fraudulent"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"{path} contains invalid fraudulent labels.")
    texts = frame["combined_text"].fillna("").astype(str).tolist()
    if not texts or not any(text.strip() for text in texts):
        raise ValueError(f"{path} contains no usable posting text.")
    return texts, labels.to_numpy(dtype=np.int64)


def make_collate_fn(tokenizer: Any, max_length: int):
    def collate(
        rows: list[tuple[str, int | None]],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        texts, labels = zip(*rows)
        encoded = tokenizer(
            list(texts),
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        encoded.pop("token_type_ids", None)
        label_tensor = (
            torch.tensor(labels, dtype=torch.long)
            if labels[0] is not None
            else None
        )
        return dict(encoded), label_tensor

    return collate


def predict_scores(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    batch_size: int = 16,
    max_length: int = MAX_LENGTH,
) -> tuple[np.ndarray, float]:
    if not texts:
        return np.empty(0, dtype=np.float32), 0.0
    dataset = PostingDataset(texts)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate_fn(tokenizer, max_length),
    )
    model.eval()
    predictions: list[np.ndarray] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        for inputs, _ in loader:
            inputs = {key: value.to(device) for key, value in inputs.items()}
            logits = model(**inputs).logits
            predictions.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return np.concatenate(predictions), elapsed / max(len(texts), 1)


def choose_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if not len(thresholds):
        raise ValueError("Validation split must contain both label classes.")
    f1 = (2 * precision[:-1] * recall[:-1]) / (
        precision[:-1] + recall[:-1] + np.finfo(float).eps
    )
    return float(thresholds[int(np.argmax(f1))])


def evaluate(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (scores >= threshold).astype(np.int64)
    return {
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(labels, scores)),
        "confusion_matrix_labels_0_1": confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).tolist(),
    }


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(
    split_dir: Path = SPLIT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_name: str = DEFAULT_MODEL,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = MAX_LENGTH,
    device_name: str | None = None,
) -> dict[str, Any]:
    if epochs < 1 or batch_size < 1 or not 1 <= max_length <= 512:
        raise ValueError("epochs, batch_size, or max_length is outside its valid range.")

    train_texts, train_labels = load_split(split_dir / "train.csv.gz")
    validation_texts, validation_labels = load_split(split_dir / "validation.csv.gz")
    test_texts, test_labels = load_split(split_dir / "test.csv.gz")
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA-enabled PyTorch device is available.")
    _set_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        trust_remote_code=False,
        use_safetensors=True,
    ).to(device)

    counts = np.bincount(train_labels, minlength=2)
    if np.any(counts == 0):
        raise ValueError("Training split must contain examples from both classes.")
    weights = len(train_labels) / (2 * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    training_loader = DataLoader(
        PostingDataset(train_texts, train_labels),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        collate_fn=make_collate_fn(tokenizer, max_length),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    best_validation_pr_auc = -1.0
    best_epoch = 0
    training_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        cumulative_loss = 0.0
        for inputs, labels in training_loader:
            if labels is None:
                raise RuntimeError("Training labels unexpectedly missing.")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs).logits
            loss = loss_function(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            cumulative_loss += float(loss.detach().item())

        validation_scores, _ = predict_scores(
            model, tokenizer, validation_texts, device, batch_size, max_length
        )
        validation_pr_auc = float(
            average_precision_score(validation_labels, validation_scores)
        )
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "mean_training_loss": cumulative_loss / max(len(training_loader), 1),
                    "validation_pr_auc_average_precision": validation_pr_auc,
                }
            )
        )
        if validation_pr_auc > best_validation_pr_auc:
            best_validation_pr_auc = validation_pr_auc
            best_epoch = epoch
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - training_start

    tokenizer = AutoTokenizer.from_pretrained(output_dir, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        output_dir, trust_remote_code=False, use_safetensors=True
    ).to(device)
    validation_scores, _ = predict_scores(
        model, tokenizer, validation_texts, device, batch_size, max_length
    )
    threshold = choose_threshold(validation_labels, validation_scores)
    test_scores, inference_seconds_per_example = predict_scores(
        model, tokenizer, test_texts, device, batch_size, max_length
    )

    metrics: dict[str, Any] = {
        "model": model_name,
        "device": str(device),
        "training_split": str(split_dir / "train.csv.gz"),
        "validation_split": str(split_dir / "validation.csv.gz"),
        "test_split": str(split_dir / "test.csv.gz"),
        "test_used_for_threshold_selection": False,
        "class_weighted_cross_entropy": weights.tolist(),
        "epochs_requested": epochs,
        "max_length": max_length,
        "best_epoch_by_validation_pr_auc": best_epoch,
        "threshold_selection": "max fake-class F1 on validation split",
        "threshold": threshold,
        "validation_metrics": evaluate(validation_labels, validation_scores, threshold),
        "test_metrics": evaluate(test_labels, test_scores, threshold),
        "training_seconds": training_seconds,
        "inference_seconds_per_test_example": inference_seconds_per_example,
        "model_size_bytes": sum(
            path.stat().st_size for path in output_dir.rglob("*") if path.is_file()
        ),
    }
    (output_dir / "jobguard_metadata.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            train(
                split_dir=args.split_dir,
                output_dir=args.output_dir,
                model_name=args.model_name,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                max_length=args.max_length,
                device_name=args.device,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
