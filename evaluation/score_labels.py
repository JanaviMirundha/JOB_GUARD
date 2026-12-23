"""Score a manually labeled RAG sheet without modifying or filling it."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from rag.retriever import GuidelineRetriever


DEFAULT_SHEET = ROOT / "evaluation" / "manual_labeling_sheet.csv"
DEFAULT_OUTPUT = ROOT / "reports" / "manual_label_scores.json"


def _parse_yes_no(value: str) -> bool | None:
    normalized = str(value).strip().lower()
    if normalized in {"yes", "true", "1"}:
        return True
    if normalized in {"no", "false", "0"}:
        return False
    return None


def score_labels(sheet_path: Path = DEFAULT_SHEET) -> dict[str, Any]:
    if not sheet_path.is_file():
        raise FileNotFoundError(f"Labeling sheet not found: {sheet_path}")

    frame = pd.read_csv(sheet_path, keep_default_na=False)
    required = {
        "case_id",
        "message",
        "relevant_source_ids",
        "explanation_supported",
        "citations_correct",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Labeling sheet missing columns: {sorted(missing)}")
    if len(frame) != 30:
        raise ValueError("Labeling sheet must contain exactly 30 examples.")

    retriever = GuidelineRetriever(use_semantic_model=False)
    precision_scores: list[float] = []
    recall_scores: list[float] = []
    explanation_labels: list[bool] = []
    citation_labels: list[bool] = []

    for row in frame.to_dict(orient="records"):
        relevant_raw = str(row["relevant_source_ids"]).strip()
        if relevant_raw:
            gold = {
                item.strip()
                for item in relevant_raw.split(";")
                if item.strip()
            }
            returned = {
                item["source_id"]
                for item in retriever.search(str(row["message"]), limit=3)
            }
            precision_scores.append(len(gold & returned) / max(len(returned), 1))
            recall_scores.append(len(gold & returned) / len(gold))

        explanation = _parse_yes_no(str(row["explanation_supported"]))
        if explanation is not None:
            explanation_labels.append(explanation)
        citation = _parse_yes_no(str(row["citations_correct"]))
        if citation is not None:
            citation_labels.append(citation)

    return {
        "sheet": str(sheet_path),
        "sheet_modified": False,
        "example_count": len(frame),
        "retrieval": {
            "status": (
                "manually_labeled"
                if precision_scores
                else "awaiting_manual_relevant_source_labels"
            ),
            "n": len(precision_scores),
            "precision_at_k": (
                float(np.mean(precision_scores)) if precision_scores else None
            ),
            "recall_at_k": (
                float(np.mean(recall_scores)) if recall_scores else None
            ),
        },
        "explanation_support": {
            "status": (
                "manually_labeled" if explanation_labels else "awaiting_manual_labels"
            ),
            "n": len(explanation_labels),
            "yes_rate": (
                float(np.mean(explanation_labels)) if explanation_labels else None
            ),
        },
        "citation_correctness": {
            "status": "manually_labeled" if citation_labels else "awaiting_manual_labels",
            "n": len(citation_labels),
            "yes_rate": float(np.mean(citation_labels)) if citation_labels else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    before = args.sheet.read_bytes()
    report = score_labels(args.sheet)
    after = args.sheet.read_bytes()
    if before != after:
        raise RuntimeError("Label scoring unexpectedly modified the labeling sheet.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
