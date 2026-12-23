"""Write an honest Stage 1/Stage 2 comparison from saved test reports."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "stage1.joblib"
STAGE1_REPORT = ROOT / "reports" / "stage1_metrics.json"
STAGE2_REPORT = ROOT / "reports" / "stage2_metrics.json"
TEST_SPLIT = ROOT / "data" / "processed" / "test.csv.gz"
OUTPUT = ROOT / "reports" / "model_comparison.json"


def build_comparison(repeats: int = 3) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("At least one timing repeat is required.")
    if not MODEL_PATH.is_file() or not STAGE1_REPORT.is_file() or not TEST_SPLIT.is_file():
        raise FileNotFoundError("Run Stage 1 before comparing model artifacts.")

    report = json.loads(STAGE1_REPORT.read_text(encoding="utf-8"))
    test = pd.read_csv(TEST_SPLIT, usecols=["combined_text"])
    bundle = joblib.load(MODEL_PATH)
    sample = test["combined_text"].fillna("").astype(str).tolist()
    timings: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        bundle["pipeline"].predict_proba(sample)
        timings.append(time.perf_counter() - started)

    stage2: dict[str, Any]
    if STAGE2_REPORT.is_file():
        stage2_data = json.loads(STAGE2_REPORT.read_text(encoding="utf-8"))
        stage2 = {
            "status": "measured",
            "test_metrics": stage2_data.get("test_metrics"),
            "training_seconds": stage2_data.get("training_seconds"),
            "inference_seconds_per_test_example": stage2_data.get(
                "inference_seconds_per_test_example"
            ),
            "model_size_bytes": stage2_data.get("model_size_bytes"),
            "device": stage2_data.get("device"),
        }
    else:
        stage2 = {
            "status": "not_trained",
            "test_metrics": None,
            "training_seconds": None,
            "inference_seconds_per_test_example": None,
            "model_size_bytes": None,
            "note": "Train Stage 2 before reporting a model-to-model result.",
        }

    comparison = {
        "test_set": {
            "rows": len(test),
            "split": "existing held-out test split",
            "threshold_selected_on": "validation split only",
        },
        "stage1": {
            "status": "measured",
            "test_metrics": report["test_metrics_at_selected_threshold"],
            "threshold": report["threshold"],
            "training_seconds": None,
            "training_seconds_note": "Not recorded during the original Stage 1 run.",
            "inference_seconds_per_test_example_mean": float(
                np.mean(timings) / max(len(sample), 1)
            ),
            "inference_timing_repeats": repeats,
            "inference_timing_total_seconds": timings,
            "model_size_bytes": MODEL_PATH.stat().st_size,
        },
        "stage2": stage2,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    return comparison


if __name__ == "__main__":
    print(json.dumps(build_comparison(), indent=2))
