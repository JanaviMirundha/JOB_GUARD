"""Load trusted-source records and retrieve passages with a FAISS vector index."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GUIDELINES_DIR = ROOT / "data" / "guidelines"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 780
CHUNK_OVERLAP = 100


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunks.append(normalized[start:end].strip())
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


class GuidelineRetriever:
    def __init__(
        self,
        guidelines_dir: Path = DEFAULT_GUIDELINES_DIR,
        embedding_model: str | None = None,
        encoder: Any | None = None,
        use_semantic_model: bool = True,
    ):
        self.guidelines_dir = guidelines_dir.resolve()
        embedding_model = embedding_model or os.getenv(
            "RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        )
        manifest_path = self.guidelines_dir / "sources.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Guideline source manifest not found: {manifest_path}")
        source_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = source_data.get("sources")
        if not isinstance(records, list) or not records:
            raise ValueError("Guideline source manifest must contain at least one source.")

        self.chunks: list[dict[str, Any]] = []
        self.sources: dict[str, dict[str, Any]] = {}
        for source in records:
            source_id = source.get("id")
            document_name = source.get("document")
            parsed_url = urlparse(source.get("url", ""))
            if (
                not isinstance(source_id, str)
                or not source_id
                or source_id in self.sources
                or not isinstance(document_name, str)
                or parsed_url.scheme != "https"
                or not parsed_url.netloc
            ):
                raise ValueError("Every guideline source needs a unique ID, HTTPS URL, and document.")
            document_path = (self.guidelines_dir / document_name).resolve()
            if not document_path.is_relative_to(self.guidelines_dir):
                raise ValueError(f"Guideline path escapes its folder: {document_name}")
            if not document_path.is_file():
                raise FileNotFoundError(f"Guideline document not found: {document_path}")
            if not source.get("title") or not source.get("publisher"):
                raise ValueError(f"Guideline source {source_id} is missing title or publisher.")
            self.sources[source_id] = {
                key: value for key, value in source.items() if key != "document"
            }
            document_text = document_path.read_text(encoding="utf-8")
            for passage in split_text(document_text):
                self.chunks.append(
                    {
                        "source_id": source_id,
                        "text": passage,
                    }
                )
        if not self.chunks:
            raise ValueError("Guideline documents contain no retrievable text.")

        self.encoder = encoder
        self.backend = "sentence-transformers"
        if self.encoder is None and use_semantic_model:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                self.backend = "tfidf-fallback"
            else:
                try:
                    self.encoder = SentenceTransformer(
                        embedding_model, local_files_only=True
                    )
                except OSError:
                    self.backend = "tfidf-fallback"
        if self.encoder is not None:
            vectors = self.encoder.encode(
                [chunk["text"] for chunk in self.chunks],
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        else:
            self.backend = "tfidf-fallback"
            self.vectorizer = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=20_000,
                strip_accents="unicode",
                norm="l2",
            )
            vectors = self.vectorizer.fit_transform(
                [chunk["text"] for chunk in self.chunks]
            ).toarray()
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return []
        if len(query) > 10_000:
            raise ValueError("Guideline search queries are limited to 10,000 characters.")
        if not 1 <= limit <= 10:
            raise ValueError("Guideline search limit must be between 1 and 10.")

        if self.encoder is not None:
            query_vector = self.encoder.encode(
                [query], convert_to_numpy=True, normalize_embeddings=True
            )
            vector = np.ascontiguousarray(query_vector, dtype=np.float32)
        else:
            vector = np.ascontiguousarray(
                self.vectorizer.transform([query]).toarray(), dtype=np.float32
            )
        scores, indexes = self.index.search(vector, min(limit, len(self.chunks)))
        results: list[dict[str, Any]] = []
        for score, index in zip(scores[0], indexes[0]):
            if index < 0 or float(score) <= 0.05:
                continue
            chunk = self.chunks[int(index)]
            source = self.sources[chunk["source_id"]]
            results.append(
                {
                    "source_id": chunk["source_id"],
                    "title": source["title"],
                    "publisher": source["publisher"],
                    "url": source["url"],
                    "jurisdiction": source["jurisdiction"],
                    "excerpt": chunk["text"],
                    "relevance_score": round(float(score), 4),
                }
            )
        return results

    def available_sources(self) -> list[dict[str, str]]:
        return [
            {
                "source_id": source_id,
                "title": str(source["title"]),
                "publisher": str(source["publisher"]),
                "url": str(source["url"]),
                "jurisdiction": str(source["jurisdiction"]),
            }
            for source_id, source in self.sources.items()
        ]
