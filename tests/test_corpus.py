import numpy as np

from app.corpus import chunk_corpus, load_corpus_sections
from app.vector_store import HashEmbedder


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
