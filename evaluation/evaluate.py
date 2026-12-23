"""Measure local RAG/no-RAG behavior; leave human judgments blank until labeled."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app import MAX_MESSAGE_LENGTH, ROOT as APP_ROOT, STAGE2_MODEL_PATH, analyze_posting
from rag.retriever import GuidelineRetriever


DEFAULT_EXAMPLES = APP_ROOT / "evaluation" / "manual_examples.csv"
DEFAULT_OUTPUT = APP_ROOT / "reports" / "evaluation_results.json"


def _manual_binary_labels(frame: pd.DataFrame) -> np.ndarray | None:
    labels = frame["manual_label"].astype(str).str.strip()
    if not labels.isin({"0", "1"}).all():
        return None
    return labels.astype("int64").to_numpy()


def _human_binary_rate(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    labels = frame[column].astype(str).str.strip().str.lower()
    valid = labels.isin({"yes", "no", "true", "false", "1", "0"})
    total = int(valid.sum())
    if not total:
        return {"status": "awaiting_manual_labels", "n": 0, "rate": None}
    positive = int(labels[valid].isin({"yes", "true", "1"}).sum())
    return {"status": "manually_labeled", "n": total, "rate": positive / total}


def _retrieval_quality(
    examples: pd.DataFrame, retrieved_ids: list[list[str]]
) -> dict[str, Any]:
    precisions: list[float] = []
    recalls: list[float] = []
    for index, raw in enumerate(examples["manual_relevant_source_ids"].fillna("")):
        gold = {item.strip() for item in str(raw).split(";") if item.strip()}
        if not gold:
            continue
        returned = set(retrieved_ids[index])
        precisions.append(len(returned & gold) / max(len(returned), 1))
        recalls.append(len(returned & gold) / len(gold))
    if not precisions:
        return {"status": "awaiting_manual_relevant_sources", "n": 0, "precision_at_k": None, "recall_at_k": None}
    return {
        "status": "manually_labeled",
        "n": len(precisions),
        "precision_at_k": float(np.mean(precisions)),
        "recall_at_k": float(np.mean(recalls)),
    }


def _classifier_metrics(labels: np.ndarray, scores: list[float], threshold: float) -> dict[str, Any]:
    predicted = (np.asarray(scores) >= threshold).astype("int64")
    return {
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "pr_auc_average_precision": (
            float(average_precision_score(labels, scores))
            if len(np.unique(labels)) == 2
            else None
        ),
        "confusion_matrix_labels_0_1": confusion_matrix(
            labels, predicted, labels=[0, 1]
        ).tolist(),
    }


def run_evaluation(
    examples_path: Path = DEFAULT_EXAMPLES,
    output_path: Path = DEFAULT_OUTPUT,
    model_name: str = "stage1",
    use_llm: bool = False,
) -> dict[str, Any]:
    if model_name not in {"stage1", "distilbert"}:
        raise ValueError("model_name must be 'stage1' or 'distilbert'.")
    if not examples_path.is_file():
        raise FileNotFoundError(f"Manual evaluation file not found: {examples_path}")
    frame = pd.read_csv(examples_path, keep_default_na=False)
    required = {
        "case_id",
        "message",
        "manual_label",
        "manual_relevant_source_ids",
        "manual_explanation_supported",
        "manual_citations_correct",
    }
    if not required.issubset(frame.columns) or len(frame) < 30:
        raise ValueError("Evaluation file must contain at least 30 complete-schema examples.")
    if frame["message"].astype(str).str.len().gt(MAX_MESSAGE_LENGTH).any():
        raise ValueError("Evaluation examples must not exceed the application input limit.")

    model_bundle = joblib.load(ROOT / "models" / "stage1.joblib")
    stage2 = None
    if model_name == "distilbert" and (STAGE2_MODEL_PATH / "config.json").is_file():
        from stage2.inference import DistilBERTClassifier

        stage2 = DistilBERTClassifier(STAGE2_MODEL_PATH)
    if model_name == "distilbert" and stage2 is None:
        raise FileNotFoundError("Train Stage 2 before evaluating DistilBERT.")
    retriever = GuidelineRetriever()
    results: list[dict[str, Any]] = []
    without_latencies: list[float] = []
    with_latencies: list[float] = []
    rag_llm_latencies: list[float] = []
    with_rag_source_ids: list[list[str]] = []
    with_rag_scores: list[float] = []
    threshold = (
        float(stage2.threshold)
        if stage2 is not None
        else float(model_bundle["threshold"])
    )

    for row in frame.to_dict(orient="records"):
        message = str(row["message"])
        baseline = analyze_posting(
            message, model_name, False, model_bundle, stage2, retriever, use_llm=False
        )
        rag_local = analyze_posting(
            message, model_name, True, model_bundle, stage2, retriever, use_llm=False
        )
        rag_llm = analyze_posting(
            message, model_name, True, model_bundle, stage2, retriever, use_llm=use_llm
        )
        without_latencies.append(float(baseline["latency_ms"]))
        with_latencies.append(float(rag_local["latency_ms"]))
        rag_llm_latencies.append(float(rag_llm["latency_ms"]))
        sources = rag_local["sources"]
        source_ids = [str(source["source_id"]) for source in sources]
        with_rag_source_ids.append(source_ids)
        with_rag_scores.append(float(rag_local["risk_score"]))
        warnings = rag_local["explanation"]["warning_signals"]
        registered_ids = set(retriever.sources)
        citation_integrity = all(
            source_id in registered_ids for source_id in source_ids
        ) and all(
            set(item["source_ids"]).issubset(set(source_ids))
            for item in warnings
        )
        results.append(
            {
                "case_id": str(row["case_id"]),
                "without_rag": {
                    "risk_score": float(baseline["risk_score"]),
                    "assessment": baseline["assessment"],
                    "latency_ms": baseline["latency_ms"],
                },
                "with_rag": {
                    "risk_score": float(rag_local["risk_score"]),
                    "assessment": rag_local["assessment"],
                    "latency_ms": rag_local["latency_ms"],
                    "retrieved_source_ids": source_ids,
                    "citation_integrity_check": citation_integrity,
                    "llm_status": rag_local["explanation"]["llm_status"],
                    "token_usage": rag_local["explanation"]["token_usage"],
                    "estimated_cost_usd": rag_local["explanation"]["estimated_cost_usd"],
                },
                "rag_llm": {
                    "risk_score": float(rag_llm["risk_score"]),
                    "assessment": rag_llm["assessment"],
                    "latency_ms": rag_llm["latency_ms"],
                    "llm_status": rag_llm["explanation"]["llm_status"],
                    "external_provider_used": rag_llm["explanation"]["external_provider_used"],
                    "token_usage": rag_llm["explanation"]["token_usage"],
                    "estimated_cost_usd": rag_llm["explanation"]["estimated_cost_usd"],
                },
            }
        )

    labels = _manual_binary_labels(frame)
    if labels is not None:
        measured_classifier_metrics = _classifier_metrics(
            labels, with_rag_scores, threshold
        )
        classifier_performance = {
            "status": "manually_labeled",
            "n": len(frame),
            "without_rag": measured_classifier_metrics,
            "with_rag": measured_classifier_metrics,
        }
    else:
        awaiting_labels = {
            "status": "awaiting_manual_labels",
            "n": 0,
            "precision": None,
            "recall": None,
            "f1": None,
            "pr_auc_average_precision": None,
            "confusion_matrix_labels_0_1": None,
        }
        classifier_performance = {
            "status": "awaiting_manual_labels",
            "n": 0,
            "without_rag": awaiting_labels,
            "with_rag": awaiting_labels,
        }
    valid_costs = [
        item["rag_llm"]["estimated_cost_usd"]
        for item in results
        if item["rag_llm"]["estimated_cost_usd"] is not None
    ]
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    for item in results:
        usage = item["rag_llm"]["token_usage"]
        if isinstance(usage, dict):
            if isinstance(usage.get("prompt_tokens"), int):
                prompt_tokens.append(usage["prompt_tokens"])
            if isinstance(usage.get("completion_tokens"), int):
                completion_tokens.append(usage["completion_tokens"])

    report = {
        "examples_file": str(examples_path),
        "example_count": len(frame),
        "synthetic_examples_are_ground_truth": False,
        "model": model_name,
        "rag_embedding_backend": retriever.backend,
        "llm_enabled_by_flag": use_llm,
        "test_message_text_saved": False,
        "classifier_metrics": classifier_performance,
        "retrieval_relevance": _retrieval_quality(frame, with_rag_source_ids),
        "explanation_support": _human_binary_rate(
            frame, "manual_explanation_supported"
        ),
        "citation_correctness": _human_binary_rate(
            frame, "manual_citations_correct"
        ),
        "automatic_citation_allowlist_integrity": {
            "checked_examples": len(results),
            "passed_examples": sum(
                item["with_rag"]["citation_integrity_check"] for item in results
            ),
        },
        "latency": {
            "without_rag_mean_ms": float(np.mean(without_latencies)),
            "without_rag_p95_ms": float(np.percentile(without_latencies, 95)),
            "with_rag_mean_ms": float(np.mean(with_latencies)),
            "with_rag_p95_ms": float(np.percentile(with_latencies, 95)),
            "rag_llm_mean_ms": (
                float(np.mean(rag_llm_latencies))
                if rag_llm_latencies
                else None
            ),
            "rag_llm_p95_ms": (
                float(np.percentile(rag_llm_latencies, 95))
                if rag_llm_latencies
                else None
            ),
        },
        "llm_usage": {
            "total_prompt_tokens": sum(prompt_tokens) if prompt_tokens else None,
            "total_completion_tokens": (
                sum(completion_tokens) if completion_tokens else None
            ),
            "estimated_total_cost_usd": float(sum(valid_costs)) if valid_costs else None,
            "status": (
                "provider_usage_recorded"
                if any(item["with_rag"]["token_usage"] for item in results)
                else "no_llm_usage"
            ),
        },
        "case_results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=DEFAULT_EXAMPLES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", choices=("stage1", "distilbert"), default="stage1")
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Send evaluation messages to the configured external LLM provider; charges may apply.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run_evaluation(args.examples, args.output, args.model, args.use_llm),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
