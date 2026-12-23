"""JobGuard API and production static-file server."""

from __future__ import annotations

import asyncio
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Literal

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from dotenv import load_dotenv

from agent.bounded_agent import BoundedAgent
from rag.explainer import explain
from rag.retriever import GuidelineRetriever
from rag.signals import find_warning_signals


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", override=False)
MODEL_PATH = ROOT / "models" / "stage1.joblib"
STAGE2_MODEL_PATH = ROOT / "models" / "stage2"
FRONTEND_DIST = ROOT / "frontend" / "dist"
MAX_BODY_BYTES = 65_536
MAX_MESSAGE_LENGTH = 10_000
MAX_URL_LENGTH = 2_048
RATE_LIMIT_REQUESTS = 20
RATE_LIMIT_WINDOW_SECONDS = 60


class RequestBodyLimitMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") not in {
            "/api/analyze",
            "/api/agent",
        }:
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length:
            try:
                if int(content_length) > self.max_body_bytes:
                    await self._reject(send, 413, "Request is too large.")
                    return
            except ValueError:
                await self._reject(send, 400, "Invalid content length.")
                return

        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            total_bytes += len(chunk)
            if total_bytes > self.max_body_bytes:
                await self._reject(send, 413, "Request is too large.")
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break

        body = b"".join(chunks)
        replayed = False

        async def replay_receive() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)

    @staticmethod
    async def _reject(send: Send, status_code: int, detail: str) -> None:
        body = ('{"detail":"' + detail + '"}').encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)
    model: Literal["stage1", "distilbert"] = "stage1"
    include_rag: bool = True
    use_llm: bool = False


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)
    model: Literal["stage1", "distilbert"] = "stage1"
    url: str | None = Field(default=None, max_length=MAX_URL_LENGTH)


def _load_stage1(bundle: dict[str, Any] | None) -> dict[str, Any]:
    if bundle is not None:
        return bundle
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python stage1.py` first."
        )
    loaded = joblib.load(MODEL_PATH)
    if not isinstance(loaded, dict) or "pipeline" not in loaded or "threshold" not in loaded:
        raise ValueError(f"Stage 1 model artifact has an invalid format: {MODEL_PATH}")
    return loaded


def _load_stage2(classifier: Any | None) -> Any | None:
    if classifier is not None:
        return classifier
    if not (STAGE2_MODEL_PATH / "config.json").is_file():
        return None
    from stage2.inference import DistilBERTClassifier

    return DistilBERTClassifier(STAGE2_MODEL_PATH)


def _classify(
    message: str,
    model_name: str,
    stage1_bundle: dict[str, Any],
    stage2_classifier: Any | None,
) -> dict[str, Any]:
    if model_name == "stage1":
        pipeline = stage1_bundle["pipeline"]
        probability = float(pipeline.predict_proba([message])[0][1])
        threshold = float(stage1_bundle["threshold"])
    elif model_name == "distilbert":
        if stage2_classifier is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "DistilBERT is not trained in this installation. Follow the "
                    "Stage 2 training instructions in README.md, then restart JobGuard."
                ),
            )
        prediction = stage2_classifier.predict(message)
        probability = float(prediction["risk_score"])
        threshold = float(prediction["threshold"])
    else:
        raise HTTPException(status_code=422, detail="Unsupported model selection.")

    if not 0 <= probability <= 1 or not 0 <= threshold <= 1:
        raise RuntimeError("The selected classifier returned an invalid score.")
    return {
        "risk_score": probability,
        "threshold": threshold,
        "assessment": "review" if probability >= threshold else "no_strong_signal",
    }


def analyze_posting(
    message: str,
    model_name: str,
    include_rag: bool,
    stage1_bundle: dict[str, Any],
    stage2_classifier: Any | None,
    retriever: GuidelineRetriever,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Run the classifier, optional local retrieval, and evidence-aware explanation."""
    started = time.perf_counter()
    text = message.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Enter a job message to check.")

    classification = _classify(text, model_name, stage1_bundle, stage2_classifier)
    warning_signals = find_warning_signals(text)
    passages = retriever.search(text, limit=3) if include_rag else []
    explanation = (
        explain(text, warning_signals, passages, use_llm=use_llm)
        if include_rag
        else None
    )
    result = {
        **classification,
        "model": model_name,
        "warning_signals": warning_signals,
        "explanation": explanation,
        "sources": passages,
        "recommended_steps": (
            explanation["recommended_steps"]
            if explanation is not None
            else [
                "Verify the employer and job opening through contact details found independently on its official website.",
                "Do not pay recruitment, equipment, training, or access fees, or forward money, based only on a job message.",
                "Do not send identity or financial documents until you have independently verified the employer and the request.",
            ]
        ),
        "privacy_notice": (
            "JobGuard does not store submitted messages. When an external LLM is "
            "configured and used, only a best-effort PII-redacted message, "
            "warning signals, and retrieved guidance are sent to that provider."
            if explanation is not None and explanation["external_provider_used"]
            else "JobGuard does not store submitted messages; this analysis ran locally."
        ),
        "latency_ms": round((time.perf_counter() - started) * 1_000, 2),
    }
    return result


def create_app(
    model_bundle: dict[str, Any] | None = None,
    retriever: GuidelineRetriever | None = None,
    stage2_classifier: Any | None = None,
) -> FastAPI:
    stage1_bundle = _load_stage1(model_bundle)
    guideline_retriever = retriever or GuidelineRetriever()
    loaded_stage2 = _load_stage2(stage2_classifier)
    app = FastAPI(title="JobGuard", version="2.0.0")
    app.add_middleware(RequestBodyLimitMiddleware, max_body_bytes=MAX_BODY_BYTES)
    request_times: dict[str, deque[float]] = defaultdict(deque)
    rate_limit_lock = asyncio.Lock()

    @app.middleware("http")
    async def enforce_limits(request: Request, call_next):
        if request.url.path in {"/api/analyze", "/api/agent"}:
            now = time.monotonic()
            client_ip = request.client.host if request.client else "unknown"
            async with rate_limit_lock:
                bucket = request_times[client_ip]
                while bucket and now - bucket[0] >= RATE_LIMIT_WINDOW_SECONDS:
                    bucket.popleft()
                if len(bucket) >= RATE_LIMIT_REQUESTS:
                    return JSONResponse(
                        status_code=429,
                        content={
                            "detail": "Too many checks. Please wait a minute and try again."
                        },
                    )
                bucket.append(now)
                stale_ips = [
                    ip
                    for ip, timestamps in request_times.items()
                    if not timestamps
                    or now - timestamps[-1] >= RATE_LIMIT_WINDOW_SECONDS
                ]
                for ip in stale_ips:
                    request_times.pop(ip, None)

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    async def health():
        return {"status": "ok"}

    @app.get("/api/status")
    async def status():
        return {
            "default_model": "stage1",
            "models": {
                "stage1": {"available": True, "name": "TF-IDF + Logistic Regression"},
                "distilbert": {
                    "available": loaded_stage2 is not None,
                    "name": "DistilBERT",
                },
            },
            "rag": {
                "available": True,
                "embedding_backend": guideline_retriever.backend,
            },
            "llm": {"configured": bool(os.getenv("OPENAI_API_KEY", "").strip())},
            "max_message_characters": MAX_MESSAGE_LENGTH,
            "max_url_characters": MAX_URL_LENGTH,
            "max_agent_steps": 3,
        }

    @app.get("/api/guidelines")
    async def guidelines():
        return {"sources": guideline_retriever.available_sources()}

    @app.post("/api/analyze")
    async def analyze(payload: AnalysisRequest):
        return await run_in_threadpool(
            analyze_posting,
            payload.message,
            payload.model,
            payload.include_rag,
            stage1_bundle,
            loaded_stage2,
            guideline_retriever,
            payload.use_llm,
        )

    @app.post("/api/agent")
    async def agent_run(payload: AgentRequest):
        def classify_for_agent(message: str, model_name: str) -> dict[str, Any]:
            return _classify(message, model_name, stage1_bundle, loaded_stage2)

        agent = BoundedAgent(
            classifier=classify_for_agent,
            guideline_search=guideline_retriever.search,
        )
        try:
            return await run_in_threadpool(
                agent.run, payload.message, payload.model, payload.url
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    if FRONTEND_DIST.is_dir():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                StaticFiles(directory=assets_dir),
                name="assets",
            )

        @app.get("/", include_in_schema=False)
        async def index():
            return FileResponse(FRONTEND_DIST / "index.html")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def frontend_fallback(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            requested_file = (FRONTEND_DIST / full_path).resolve()
            if (
                requested_file.is_relative_to(FRONTEND_DIST.resolve())
                and requested_file.is_file()
            ):
                return FileResponse(requested_file)
            return FileResponse(FRONTEND_DIST / "index.html")

    return app


app = create_app()
