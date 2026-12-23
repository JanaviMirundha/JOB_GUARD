import json
import io
from types import SimpleNamespace

import pytest
import urllib.request

from rag.explainer import _fallback_explanation, _validated_llm_warnings, explain
from rag.privacy import redact_text
from rag.retriever import GuidelineRetriever, split_text
from rag.signals import find_warning_signals


def test_redaction_covers_indian_and_common_identifiers():
    message = (
        "Name: Rahul Sharma, email rahul@example.com, phone +91-9876543210, "
        "Aadhaar 1234 5678 9012, PAN ABCDE1234F, "
        "SSN 123-45-6789, card 4111 1111 1111 1111."
    )

    redacted = redact_text(message)

    assert "Rahul Sharma" not in redacted
    assert "rahul@example.com" not in redacted
    assert "+91-9876543210" not in redacted
    assert "1234 5678 9012" not in redacted
    assert "ABCDE1234F" not in redacted
    assert "123-45-6789" not in redacted
    assert "4111 1111 1111 1111" not in redacted
    assert "ordinary names are not guaranteed to be removed" not in redacted


def test_indian_phone_formats_are_redacted():
    message = "Phones: 9876543210, +91 98765 43210, +91-9876543210."

    redacted = redact_text(message)

    assert "9876543210" not in redacted
    assert "98765 43210" not in redacted
    assert redacted.count("[REDACTED_PHONE]") == 3


def test_llm_outgoing_request_contains_only_redacted_message(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    message = (
        "Name: Rahul Sharma; email rahul@example.com; "
        "Aadhaar 1234 5678 9012; PAN ABCDE1234F; "
        "please pay the fee before the interview."
    )
    captured: dict[str, bytes] = {}

    def mock_urlopen(request, timeout):
        captured["body"] = request.data
        completion = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "warning_signals": [
                                        {
                                            "quote": "pay the fee",
                                            "why_it_matters": (
                                                "The retrieved guidance warns about "
                                                "paying recruitment fees."
                                            ),
                                            "source_ids": ["CAFC-JOB"],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                },
            }
        ).encode("utf-8")
        return io.BytesIO(completion)

    monkeypatch.setattr(
        "rag.explainer.urllib.request.urlopen",
        mock_urlopen,
    )

    retriever = GuidelineRetriever(use_semantic_model=False)
    signals = find_warning_signals(message)
    result = explain(message, signals, retriever.search(message), use_llm=True)

    assert result["mode"] == "llm_grounded"
    assert captured
    outgoing = captured["body"].decode("utf-8")
    assert "Rahul Sharma" not in outgoing
    assert "rahul@example.com" not in outgoing
    assert "1234 5678 9012" not in outgoing
    assert "ABCDE1234F" not in outgoing
    assert "test-key" not in outgoing


def test_split_text_preserves_content_and_rejects_bad_overlap():
    text = "This is a short trusted passage. " * 60

    chunks = split_text(text, chunk_size=200, overlap=30)

    assert len(chunks) > 1
    assert all(chunks)
    assert "trusted passage" in " ".join(chunks)
    with pytest.raises(ValueError):
        split_text(text, chunk_size=20, overlap=20)


def test_retrieval_returns_matching_registered_source():
    retriever = GuidelineRetriever(use_semantic_model=False)

    results = retriever.search("upfront deposits and job application fees", limit=3)

    assert results
    assert results[0]["source_id"] == "CAFC-JOB"
    assert results[0]["url"] == (
        "https://antifraudcentre-centreantifraude.ca/scams-fraudes/job-emploi-eng.htm"
    )
    assert results[0]["excerpt"]


def test_guideline_manifest_rejects_document_path_traversal(tmp_path):
    (tmp_path / "sources.json").write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "id": "BAD",
                        "title": "Bad source",
                        "publisher": "test",
                        "url": "https://example.gov/",
                        "jurisdiction": "test",
                        "document": "..\\outside.md",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="escapes"):
        GuidelineRetriever(guidelines_dir=tmp_path, use_semantic_model=False)


def test_signals_quote_exact_user_text_and_cap_results():
    message = "Pay an equipment fee today and send your passport."

    signals = find_warning_signals(message)

    assert signals
    assert all(signal["quote"] in message for signal in signals)
    assert any(signal["signal_id"] == "upfront_payment" for signal in signals)
    assert any(signal["signal_id"] == "sensitive_information" for signal in signals)


def test_local_explanations_only_cite_directly_supporting_guidance():
    message = "Earn $5,000 per week, and act now."
    signals = find_warning_signals(message)
    passages = [
        {"source_id": "CAFC-JOB"},
        {"source_id": "USAGOV-SCAM-REPORTING"},
    ]

    warnings = _fallback_explanation(signals, passages)["warning_signals"]
    cited = next(item for item in warnings if item["signal_id"] == "unusually_high_pay")
    uncited = next(item for item in warnings if item["signal_id"] == "urgency_pressure")

    assert cited["source_ids"] == ["CAFC-JOB"]
    assert uncited["source_ids"] == []
    assert "no retrieved guideline passage" in uncited["why_it_matters"]


def test_llm_citations_must_be_exact_quotes_and_retrieved_source_ids():
    message = "Please pay the $90 application fee today."
    passages = [{"source_id": "CAFC-JOB"}]
    valid = json.dumps(
        {
            "warning_signals": [
                {
                    "quote": "$90 application fee",
                    "why_it_matters": "The official guidance warns about job fees.",
                    "source_ids": ["CAFC-JOB"],
                }
            ]
        }
    )
    invalid = json.dumps(
        {
            "warning_signals": [
                {
                    "quote": "The company is definitely fraudulent.",
                    "why_it_matters": "Unsupported",
                    "source_ids": ["MADE-UP"],
                }
            ]
        }
    )

    accepted = _validated_llm_warnings(valid, message, passages)

    assert accepted is not None
    assert accepted[0]["quote"] in message
    assert accepted[0]["source_ids"] == ["CAFC-JOB"]
    assert _validated_llm_warnings(invalid, message, passages) == []


def test_llm_can_leave_unsupported_signal_uncited():
    message = "Act now."
    response = json.dumps(
        {
            "warning_signals": [
                {
                    "quote": "Act now",
                    "why_it_matters": "No direct guideline support was retrieved.",
                    "source_ids": [],
                }
            ]
        }
    )

    warnings = _validated_llm_warnings(response, message, [])

    assert warnings == [
        {
            "quote": "Act now",
            "why_it_matters": "No direct guideline support was retrieved.",
            "source_ids": [],
        }
    ]


def test_missing_api_key_uses_explicit_local_fallback(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    message = "Pay a training deposit."
    signals = find_warning_signals(message)
    retriever = GuidelineRetriever(use_semantic_model=False)

    result = explain(message, signals, retriever.search(message), use_llm=True)

    assert result["mode"] == "local_fallback"
    assert result["llm_status"] == "missing_api_key"
    assert result["external_provider_used"] is False
    assert result["warning_signals"]
    assert result["token_usage"] is None
    assert result["estimated_cost_usd"] is None
