"""Analyze Stage 1 validation false positives and false negatives only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports" / "stage1_validation_error_analysis.json"


def analyze_validation(
    split_path: Path = ROOT / "data" / "processed" / "validation.csv.gz",
    model_path: Path = ROOT / "models" / "stage1.joblib",
) -> dict[str, Any]:
    if not split_path.is_file():
        raise FileNotFoundError(f"Validation split not found: {split_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Stage 1 model not found: {model_path}")

    frame = pd.read_csv(split_path)
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    threshold = float(bundle["threshold"])
    labels = frame["fraudulent"].to_numpy(dtype=np.int64)
    scores = pipeline.predict_proba(frame["combined_text"].fillna("").astype(str))[:, 1]
    predictions = (scores >= threshold).astype(np.int64)

    false_positive = np.flatnonzero((predictions == 1) & (labels == 0))
    false_negative = np.flatnonzero((predictions == 0) & (labels == 1))

    def examples(indexes: np.ndarray, limit: int = 20) -> list[dict[str, Any]]:
        ordered = indexes[np.argsort(scores[indexes])[::-1] if len(indexes) else []]
        rows: list[dict[str, Any]] = []
        for index in ordered[:limit]:
            rows.append(
                {
                    "row_index": int(index),
                    "risk_score": round(float(scores[index]), 6),
                    "text": str(frame.iloc[index]["combined_text"])[:1_000],
                }
            )
        return rows

    fp_examples = examples(false_positive)
    fn_examples = false_negative[
        np.argsort(scores[false_negative]) if len(false_negative) else []
    ]
    fn_rows = [
        {
            "row_index": int(index),
            "risk_score": round(float(scores[index]), 6),
            "text": str(frame.iloc[index]["combined_text"])[:1_000],
        }
        for index in fn_examples[:20]
    ]

    return {
        "data_split": "validation",
        "test_set_used": False,
        "threshold": threshold,
        "threshold_selected_on": "validation",
        "validation_rows": int(len(frame)),
        "false_positive_count": int(len(false_positive)),
        "false_negative_count": int(len(false_negative)),
        "false_positive_examples": fp_examples,
        "false_negative_examples": fn_rows,
        "analysis_method": (
            "Predictions use the validation-selected threshold. False positives "
            "are real negatives predicted as fake; false negatives are real "
            "fake postings predicted as legitimate."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = analyze_validation()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
