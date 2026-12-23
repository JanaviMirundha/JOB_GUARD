import json
from pathlib import Path


def test_colab_notebook_preserves_validation_only_tuning():
    path = (
        Path(__file__).resolve().parents[1]
        / "stage2"
        / "JobGuard_DistilBERT_Colab.ipynb"
    )
    notebook = json.loads(path.read_text(encoding="utf-8"))
    text = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
    )

    assert "test split" in text.lower()
    assert "validation" in text.lower()
    assert "not used for tuning" in text.lower()
