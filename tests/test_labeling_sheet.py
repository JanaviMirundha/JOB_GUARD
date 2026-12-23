import csv
from pathlib import Path

from evaluation.score_labels import score_labels


ROOT = Path(__file__).resolve().parents[1]


def test_manual_labeling_sheet_is_blank_and_model_output_free():
    sheet = ROOT / "evaluation" / "manual_labeling_sheet.csv"

    with sheet.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 30
    assert set(rows[0]) == {
        "case_id",
        "category",
        "scenario",
        "message",
        "relevant_source_ids",
        "explanation_supported",
        "citations_correct",
        "notes",
    }
    assert all(row["relevant_source_ids"] == "" for row in rows)
    assert all(row["explanation_supported"] == "" for row in rows)
    assert all(row["citations_correct"] == "" for row in rows)
    assert all(
        "risk_score" not in row
        and "retrieved_source_ids" not in row
        and "model_output" not in row
        for row in rows
    )


def test_label_scoring_reports_awaiting_labels_without_filling_sheet():
    sheet = ROOT / "evaluation" / "manual_labeling_sheet.csv"
    before = sheet.read_bytes()

    report = score_labels(sheet)

    assert sheet.read_bytes() == before
    assert report["retrieval"]["status"] == "awaiting_manual_relevant_source_labels"
    assert report["explanation_support"]["status"] == "awaiting_manual_labels"
    assert report["citation_correctness"]["status"] == "awaiting_manual_labels"
