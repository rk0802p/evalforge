"""Vector store interface and FAISS implementation."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import faiss
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field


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
        embeddings = self._embedder.embed([c.text for c in chunks])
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
