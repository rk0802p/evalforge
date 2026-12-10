"""Vector store interface and FAISS implementation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Protocol

import faiss
import httpx
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from app.llm import OPENAI_COMPATIBLE_PROVIDERS, load_dotenv_if_present


class DocumentChunk(BaseModel):
    """A single indexed chunk of source documentation."""

    chunk_id: str
    text: str
    source: str
    section_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A retrieved chunk paired with its similarity score."""

    chunk: DocumentChunk
    score: float


class Embedder(Protocol):
    """Interface for turning text batches into L2-normalized float32 embeddings."""

    @property
    def dim(self) -> int:
        """Embedding vector dimensionality."""
        ...

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        """Return an array of shape (len(texts), dim) with dtype float32."""
        ...


class HashEmbedder:
    """Deterministic local token-hash embedder for offline tests and baselines."""

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9_]+", text.lower())
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest, "little") % self._dim
                vectors[row_idx, bucket] += 1.0
            norm = float(np.linalg.norm(vectors[row_idx]))
            if norm > 0.0:
                vectors[row_idx] /= norm
        return vectors


class OpenAICompatibleEmbedder:
    """OpenAI-compatible /embeddings client with disk caching and L2 normalization."""

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        base_url: str | None = None,
        api_key_env: str | None = None,
        cache_dir: Path | None = Path(".cache/embeddings"),
        batch_size: int = 64,
        timeout: float = 60.0,
        max_retries: int = 8,
        backoff_base: float = 5.0,
    ) -> None:
        load_dotenv_if_present()
        if provider not in OPENAI_COMPATIBLE_PROVIDERS:
            raise ValueError(f"Unsupported embedding provider: {provider!r}")
        default_url, default_env = OPENAI_COMPATIBLE_PROVIDERS[provider]
        self.provider = provider
        self.model = model
        self.base_url = (base_url or default_url).rstrip("/")
        self.api_key_env = api_key_env or default_env
        self.api_key = os.environ.get(self.api_key_env, "")
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self._client = httpx.Client(timeout=timeout)
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{provider}_{model}").strip("_")
        self._cache_path = (cache_dir / f"{slug}.json") if cache_dir is not None else None
        self._cache: dict[str, Any] = self._load_cache()
        self._dim: int | None = (
            int(self._cache["__dim__"]) if "__dim__" in self._cache else None
        )

    def _load_cache(self) -> dict[str, Any]:
        if self._cache_path is None or not self._cache_path.exists():
            return {}
        data = json.loads(self._cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    def _save_cache(self) -> None:
        if self._cache_path is None:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache_path.write_text(
            json.dumps(self._cache),
            encoding="utf-8",
            newline="\n",
        )

    @staticmethod
    def _text_key(model: str, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{model}::{digest}"

    def _fetch_batch(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise ValueError(f"{self.api_key_env} is required for {self.provider}")
        url = f"{self.base_url}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        body = {"model": self.model, "input": texts}
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(url, headers=headers, json=body)
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt < self.max_retries:
                    time.sleep(min(60.0, self.backoff_base * (2**attempt)))
                    continue
                raise
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.replace(".", "", 1).isdigit()
                    else min(65.0, self.backoff_base * (2**attempt))
                )
                time.sleep(delay)
                continue
            resp.raise_for_status()
            payload = resp.json()
            items = sorted(payload["data"], key=lambda x: int(x.get("index", 0)))
            return [list(map(float, item["embedding"])) for item in items]
        raise RuntimeError(f"Exhausted retries calling {url}")

    @property
    def dim(self) -> int:
        if self._dim is None:
            self.embed(["dimension probe"])
        assert self._dim is not None
        return self._dim

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        keys = [self._text_key(self.model, t) for t in texts]
        missing_pairs = [
            (k, t) for k, t in zip(keys, texts, strict=True) if k not in self._cache
        ]
        # Deduplicate missing texts within this call
        unique_missing: dict[str, str] = {}
        for k, t in missing_pairs:
            unique_missing.setdefault(k, t)

        missing_items = list(unique_missing.items())
        for i in range(0, len(missing_items), self.batch_size):
            if i > 0:
                time.sleep(1.5)
            batch = missing_items[i : i + self.batch_size]
            vecs = self._fetch_batch([t for _, t in batch])
            for (k, _), vec in zip(batch, vecs, strict=True):
                self._cache[k] = vec
                if self._dim is None:
                    self._dim = len(vec)
                    self._cache["__dim__"] = self._dim
            self._save_cache()

        rows = [self._cache[k] for k in keys]
        if self._dim is None and rows:
            self._dim = len(rows[0])
            self._cache["__dim__"] = self._dim
        arr = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        normalized: NDArray[np.float32] = (arr / norms).astype(np.float32)
        return normalized


def create_embedder(
    provider: str = "hash",
    model: str = "hash-256",
    *,
    dim: int = 256,
    cache_dir: Path | None = Path(".cache/embeddings"),
) -> Embedder:
    """Create an Embedder from provider/model configuration."""
    if provider == "hash":
        return HashEmbedder(dim=dim)
    return OpenAICompatibleEmbedder(provider=provider, model=model, cache_dir=cache_dir)


class VectorStore(Protocol):
    """Interface for adding and querying document chunks."""

    def add(self, chunks: list[DocumentChunk]) -> None:
        """Index a list of document chunks."""
        ...

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        """Return the top-k most similar chunks for a query."""
        ...


class FAISSVectorStore:
    """In-memory FAISS inner-product vector store over normalized embeddings."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self._embedder: Embedder = embedder or HashEmbedder()
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(self._embedder.dim)
        self._chunks: list[DocumentChunk] = []

    def add(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        embeddings = self._embedder.embed(
            [c.metadata.get("embed_text", c.text) for c in chunks]
        )
        self._index.add(embeddings)
        self._chunks.extend(chunks)

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        if not self._chunks or k <= 0:
            return []
        top_k = min(k, len(self._chunks))
        query_vec = self._embedder.embed([query])
        scores, indices = self._index.search(query_vec, top_k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            results.append(RetrievedChunk(chunk=self._chunks[int(idx)], score=float(score)))
        return results
