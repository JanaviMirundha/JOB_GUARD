"""Train and evaluate the JobGuard TF-IDF/logistic-regression baseline."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "fake_job_postings.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "stage1.joblib"
REPORT_PATH = ROOT / "reports" / "stage1_metrics.json"
TARGET = "fraudulent"
RANDOM_STATE = 42


def clean_dataframe(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Validate labels, remove exact duplicate rows, and build model text."""
    if TARGET not in frame.columns:
        raise ValueError(f"Dataset must contain a '{TARGET}' column.")

    cleaned = frame.copy()
    labels = pd.to_numeric(cleaned[TARGET], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(f"'{TARGET}' must contain only non-missing 0/1 labels.")
    cleaned[TARGET] = labels.astype("int8")

    before_deduplication = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicate_count = before_deduplication - len(cleaned)
    text_columns = [
        column for column in cleaned.columns if column not in {"job_id", TARGET}
    ]
    if not text_columns:
        raise ValueError("Dataset must contain at least one job-posting feature.")

    normalized_fields = cleaned[text_columns].fillna("").astype(str)
    cleaned["combined_text"] = normalized_fields.apply(
        lambda row: re.sub(r"\s+", " ", " ".join(row)).strip(), axis=1
    )
    return cleaned, duplicate_count


def split_dataset(
    cleaned: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create reproducible stratified 70/15/15 train/validation/test splits."""
    positions = np.arange(len(cleaned))
    labels = cleaned[TARGET].to_numpy()
    train_and_validation, test = train_test_split(
        positions,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    validation_size = int(round(0.15 * len(cleaned)))
    train, validation = train_test_split(
        train_and_validation,
        test_size=validation_size,
        random_state=RANDOM_STATE,
        stratify=labels[train_and_validation],
    )
    return (
        cleaned.iloc[train].reset_index(drop=True),
        cleaned.iloc[validation].reset_index(drop=True),
        cleaned.iloc[test].reset_index(drop=True),
    )


def choose_threshold(validation_labels: np.ndarray, validation_scores: np.ndarray) -> float:
    """Select the probability threshold that maximizes fake-class F1."""
    precision, recall, thresholds = precision_recall_curve(
        validation_labels, validation_scores
    )
    if len(thresholds) == 0:
        raise ValueError("Validation data must contain both label classes.")
    f1_values = (2 * precision[:-1] * recall[:-1]) / (
        precision[:-1] + recall[:-1] + np.finfo(float).eps
    )
    return float(thresholds[int(np.argmax(f1_values))])


def classification_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float]:
    predictions = (scores >= threshold).astype("int8")
    return {
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(labels, scores)),
    }


def save_split(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(PROCESSED_DIR / f"{name}.csv.gz", index=False, compression="gzip")


def train(data_path: Path = DEFAULT_DATA) -> dict[str, Any]:
    """Run cleaning, splitting, threshold selection, evaluation, and persistence."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    original = pd.read_csv(data_path, low_memory=False)
    cleaned, duplicate_count = clean_dataframe(original)
    train_data, validation_data, test_data = split_dataset(cleaned)

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=200_000,
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1_000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipeline.fit(train_data["combined_text"], train_data[TARGET])

    validation_scores = pipeline.predict_proba(validation_data["combined_text"])[:, 1]
    threshold = choose_threshold(validation_data[TARGET].to_numpy(), validation_scores)
    validation_metrics = classification_metrics(
        validation_data[TARGET].to_numpy(), validation_scores, threshold
    )

    test_scores = pipeline.predict_proba(test_data["combined_text"])[:, 1]
    test_metrics = classification_metrics(
        test_data[TARGET].to_numpy(), test_scores, threshold
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(
        PROCESSED_DIR / "fake_job_postings_clean.csv.gz",
        index=False,
        compression="gzip",
    )
    save_split(train_data, "train")
    save_split(validation_data, "validation")
    save_split(test_data, "test")
    joblib.dump({"pipeline": pipeline, "threshold": threshold}, MODEL_PATH)

    report: dict[str, Any] = {
        "data_file": str(data_path.relative_to(ROOT)),
        "rows_before_cleaning": int(len(original)),
        "duplicate_rows_removed": duplicate_count,
        "rows_after_cleaning": int(len(cleaned)),
        "class_counts": {
            str(label): int(count)
            for label, count in cleaned[TARGET].value_counts().sort_index().items()
        },
        "split_sizes": {
            "train": int(len(train_data)),
            "validation": int(len(validation_data)),
            "test": int(len(test_data)),
        },
        "split_class_counts": {
            name: {
                str(label): int(count)
                for label, count in frame[TARGET].value_counts().sort_index().items()
            }
            for name, frame in (
                ("train", train_data),
                ("validation", validation_data),
                ("test", test_data),
            )
        },
        "random_state": RANDOM_STATE,
        "threshold_selection": "max fake-class F1 on validation split",
        "threshold": threshold,
        "validation_metrics_at_selected_threshold": validation_metrics,
        "test_metrics_at_selected_threshold": test_metrics,
        "pr_auc_definition": "average precision from fake-class probability scores",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    result = train()
    print(json.dumps(result, indent=2))
