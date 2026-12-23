import json
from pathlib import Path

from evaluation.error_analysis import analyze_validation


def test_validation_error_analysis_does_not_use_test_split():
    report = analyze_validation()

    assert report["data_split"] == "validation"
    assert report["test_set_used"] is False
    assert report["threshold_selected_on"] == "validation"
    assert report["false_positive_count"] >= 0
    assert report["false_negative_count"] >= 0
