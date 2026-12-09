"""Text chunking utilities for document ingestion."""

from __future__ import annotations

from app.vector_store import DocumentChunk


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    section_ids: list[str] | None = None,
) -> list[DocumentChunk]:
    """Split text into overlapping character-bounded chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[DocumentChunk] = []
    step = chunk_size - chunk_overlap
    start = 0
    idx = 0
    while start < len(cleaned):
        segment = cleaned[start : start + chunk_size].strip()
        if segment:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}::chunk_{idx}",
                    text=segment,
                    source=source,
                    section_ids=list(section_ids) if section_ids else [],
                )
            )
            idx += 1
        if start + chunk_size >= len(cleaned):
            break
        start += step
    return chunks
