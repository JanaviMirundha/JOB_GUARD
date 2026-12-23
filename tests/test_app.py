import asyncio
import os

import httpx
from fastapi.testclient import TestClient

from app import MAX_BODY_BYTES, RATE_LIMIT_REQUESTS, create_app


class FakePipeline:
    def predict_proba(self, messages):
        assert len(messages) == 1
        assert isinstance(messages[0], str)
        return [[0.2, 0.8]]


class FakeStage2:
    threshold = 0.6

    def predict(self, message):
        return {"risk_score": 0.9, "threshold": self.threshold}


class FakeRetriever:
    backend = "test-vector-index"
    sources = {"CAFC-JOB": {}}

    def search(self, query, limit=3):
        return [
            {
                "source_id": "CAFC-JOB",
                "title": "Job",
                "publisher": "Canadian Anti-Fraud Centre",
                "url": "https://antifraudcentre-centreantifraude.ca/scams-fraudes/job-emploi-eng.htm",
                "jurisdiction": "Canada",
                "excerpt": "Do not pay deposits or fees for a job.",
                "relevance_score": 0.8,
            }
        ][:limit]

    def available_sources(self):
        return [
            {
                "source_id": "CAFC-JOB",
                "title": "Job",
                "publisher": "Canadian Anti-Fraud Centre",
                "url": "https://antifraudcentre-centreantifraude.ca/scams-fraudes/job-emploi-eng.htm",
                "jurisdiction": "Canada",
            }
        ]


def make_client(stage2=True):
    bundle = {"pipeline": FakePipeline(), "threshold": 0.53}
    return TestClient(
        create_app(
            bundle,
            retriever=FakeRetriever(),
            stage2_classifier=FakeStage2() if stage2 else None,
        )
    )


def test_analysis_includes_classifier_signal_citations_and_local_fallback(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = make_client()

    response = client.post(
        "/api/analyze",
        json={"message": "Pay an equipment fee before an interview."},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["risk_score"] == 0.8
    assert result["assessment"] == "review"
    assert result["model"] == "stage1"
    assert result["warning_signals"][0]["quote"] == "equipment fee"
    assert result["sources"][0]["source_id"] == "CAFC-JOB"
    assert result["explanation"]["mode"] == "local_fallback"
    assert result["explanation"]["llm_status"] == "disabled"
    assert result["explanation"]["warning_signals"][0]["source_ids"] == ["CAFC-JOB"]
    assert result["privacy_notice"].endswith("this analysis ran locally.")
    assert "message" not in result
    assert response.headers["cache-control"] == "no-store"


def test_external_llm_requires_explicit_opt_in_and_missing_key_falls_back(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    response = make_client().post(
        "/api/analyze",
        json={
            "message": "The employer asks me to pay an equipment fee.",
            "use_llm": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["explanation"]["llm_status"] == "missing_api_key"
    assert response.json()["explanation"]["external_provider_used"] is False


def test_distilbert_selection_and_status():
    client = make_client()

    response = client.post(
        "/api/analyze",
        json={"message": "Review this message.", "model": "distilbert", "include_rag": False},
    )
    status = client.get("/api/status").json()

    assert response.status_code == 200
    assert response.json()["risk_score"] == 0.9
    assert response.json()["model"] == "distilbert"
    assert status["models"]["distilbert"]["available"] is True
    assert "OPENAI_API_KEY" not in str(status)


def test_untrained_distilbert_returns_useful_error():
    response = make_client(stage2=False).post(
        "/api/analyze",
        json={"message": "Review this message.", "model": "distilbert"},
    )

    assert response.status_code == 503
    assert "not trained" in response.json()["detail"]


def test_invalid_and_oversized_inputs_are_rejected():
    client = make_client()

    assert client.post("/api/analyze", json={"message": "  "}).status_code == 422
    assert client.post("/api/analyze", json={"message": "x" * 10_001}).status_code == 422
    assert client.post(
        "/api/analyze", json={"message": "ok", "extra": "not accepted"}
    ).status_code == 422
    assert client.post(
        "/api/agent", json={"message": "check", "url": "x" * 2_049}
    ).status_code == 422
    response = client.post(
        "/api/analyze",
        content='{"message":"' + ("x" * 66_000) + '"}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413


def test_chunked_request_body_limit_without_content_length():
    client = make_client()

    async def oversized_body():
        yield b'{"message":"x","padding":"'
        yield b"a" * MAX_BODY_BYTES
        yield b'"}'

    async def send_request():
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as async_client:
            return await async_client.post(
                "/api/analyze",
                content=oversized_body(),
                headers={"content-type": "application/json"},
            )

    response = asyncio.run(send_request())

    assert response.status_code == 413
    assert response.json()["detail"] == "Request is too large."


def test_agent_api_runs_bounded_tools_and_url_structure_only():
    response = make_client().post(
        "/api/agent",
        json={
            "message": "Pay a fee, then visit https://recruit.example/job.",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["steps_used"] == 3
    assert result["max_steps"] == 3
    assert result["url_structure"]["host"] == "recruit.example"
    assert result["url_structure"]["network_accessed"] is False
    assert result["guidelines"][0]["source_id"] == "CAFC-JOB"


def test_guideline_source_endpoint_contains_allowlisted_https_sources():
    sources = make_client().get("/api/guidelines").json()["sources"]

    assert sources
    assert all(source["url"].startswith("https://") for source in sources)


def test_analysis_is_rate_limited():
    client = make_client()

    for _ in range(RATE_LIMIT_REQUESTS):
        assert client.post("/api/analyze", json={"message": "test"}).status_code == 200

    response = client.post("/api/analyze", json={"message": "test"})

    assert response.status_code == 429
