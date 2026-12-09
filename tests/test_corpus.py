from pathlib import Path

import httpx
import numpy as np
import pytest

from app.corpus import FENCE_OPEN_RE, chunk_corpus, load_corpus_sections
from app.vector_store import HashEmbedder, OpenAICompatibleEmbedder


def test_every_corpus_chunk_maps_to_valid_section_id() -> None:
    sections = load_corpus_sections()
    chunks = chunk_corpus(chunk_size=400, chunk_overlap=50)
    assert len(chunks) > 50
    for chunk in chunks:
        assert len(chunk.section_ids) >= 1, f"Chunk {chunk.chunk_id} has no section_ids"
        for sid in chunk.section_ids:
            assert sid in sections, f"Unknown section_id {sid} in {chunk.chunk_id}"


def test_hash_embedder_outputs_are_l2_normalized() -> None:
    embedder = HashEmbedder(dim=256)
    vecs = embedder.embed([
        "FastAPI path parameters and Pydantic validation",
        "BackgroundTasks runs after returning a response",
        "",
    ])
    norms = np.linalg.norm(vecs, axis=1)
    assert np.isclose(norms[0], 1.0, atol=1e-6)
    assert np.isclose(norms[1], 1.0, atol=1e-6)
    assert np.isclose(norms[2], 0.0, atol=1e-6)


def test_semantic_chunker_respects_headings_and_never_splits_fences() -> None:
    sections = load_corpus_sections()
    chunks = chunk_corpus(chunk_size=800, strategy="semantic")
    assert len(chunks) >= len(sections)
    by_section: dict[str, list[str]] = {}
    for chunk in chunks:
        assert len(chunk.section_ids) == 1, f"{chunk.chunk_id} crossed heading: {chunk.section_ids}"
        sid = chunk.section_ids[0]
        assert sid in sections
        by_section.setdefault(sid, []).append(chunk.text)
        assert "breadcrumb" in chunk.metadata
        assert chunk.metadata.get("embed_text", "").startswith(chunk.metadata["breadcrumb"] + "\n")
        in_fence = False
        fence_char = ""
        fence_len = 0
        for line in chunk.text.splitlines():
            if not in_fence:
                m = FENCE_OPEN_RE.match(line)
                if m:
                    in_fence = True
                    fence_char = m.group("fence")[0]
                    fence_len = len(m.group("fence"))
            else:
                stripped = line.strip()
                if len(stripped) >= fence_len and set(stripped) == {fence_char}:
                    in_fence = False
        assert not in_fence, f"Split code fence in {chunk.chunk_id}:\n{chunk.text}"

    # Any section with >1 chunk must have merged <150-char chunks into a neighbor
    for sid, texts in by_section.items():
        if len(texts) > 1:
            assert all(len(t) >= 150 for t in texts), f"Unmerged small chunk in {sid}"


def test_openai_compatible_embedder_caches_and_l2_normalizes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-embed-key")
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        import json

        body = json.loads(request.content.decode("utf-8"))
        texts = body["input"]
        data = [{"index": i, "embedding": [3.0, 4.0, 0.0]} for i, _ in enumerate(texts)]
        return httpx.Response(200, json={"data": data})

    embedder = OpenAICompatibleEmbedder(
        provider="gemini",
        model="models/gemini-embedding-001",
        cache_dir=tmp_path,
    )
    embedder._client = httpx.Client(transport=httpx.MockTransport(handler))

    v1 = embedder.embed(["alpha", "beta"])
    assert calls == 1
    assert v1.shape == (2, 3)
    assert np.allclose(np.linalg.norm(v1, axis=1), 1.0, atol=1e-6)

    # Cached rerun + new instance must not hit HTTP again for cached texts
    embedder2 = OpenAICompatibleEmbedder(
        provider="gemini",
        model="models/gemini-embedding-001",
        cache_dir=tmp_path,
    )
    embedder2._client = httpx.Client(transport=httpx.MockTransport(handler))
    v2 = embedder2.embed(["alpha", "beta"])
    assert calls == 1
    assert np.allclose(v1, v2, atol=1e-6)

    # Batching: 5 new texts with batch_size=2 + 1 cached text -> 3 HTTP calls (not 6)
    embedder3 = OpenAICompatibleEmbedder(
        provider="gemini",
        model="models/gemini-embedding-001",
        cache_dir=tmp_path,
        batch_size=2,
    )
    embedder3._client = httpx.Client(transport=httpx.MockTransport(handler))
    v3 = embedder3.embed(["alpha", "t1", "t2", "t3", "t4", "t5"])
    assert calls == 4  # 1 prior + ceil(5 / 2) = 4
    assert v3.shape == (6, 3)
