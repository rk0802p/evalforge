"""Corpus loader and section_id indexer for pinned markdown documentation."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

from app.vector_store import DocumentChunk

DEFAULT_DOCS_DIR = Path(__file__).parent / "data" / "fastapi_docs"
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
ANCHOR_RE = re.compile(r"\s*\{\s*#([a-zA-Z0-9_-]+)\s*\}\s*$")


class CorpusSection(BaseModel):
    """A single heading-delimited section in the documentation corpus."""

    section_id: str
    path: str
    heading: str
    text: str
    heading_path: str = ""


def slugify_heading(heading: str) -> str:
    """Convert a markdown heading into a stable URL-style slug."""
    cleaned = ANCHOR_RE.sub("", heading)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = cleaned.lower().strip()
    cleaned = re.sub(r"[^a-z0-9\s-]", "", cleaned)
    cleaned = re.sub(r"[\s-]+", "-", cleaned).strip("-")
    return cleaned or "section"


def _extract_heading_and_slug(raw_heading: str) -> tuple[str, str]:
    anchor_match = ANCHOR_RE.search(raw_heading)
    clean_heading = ANCHOR_RE.sub("", raw_heading).strip()
    if anchor_match:
        return clean_heading, anchor_match.group(1)
    return clean_heading, slugify_heading(clean_heading)


def parse_markdown_sections(text: str, rel_path: str) -> list[CorpusSection]:
    """Split a markdown document into heading-anchored CorpusSection objects."""
    lines = text.splitlines(keepends=True)
    in_fence = False
    headings: list[tuple[int, int, str]] = []
    offset = 0

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
        elif not in_fence:
            match = HEADING_RE.match(line.rstrip("\r\n"))
            if match:
                headings.append((offset, len(match.group(1)), match.group(2).strip()))
        offset += len(line)

    if not headings:
        return [
            CorpusSection(
                section_id=f"{rel_path}#document",
                path=rel_path,
                heading=rel_path,
                text=text.strip(),
                heading_path=rel_path,
            )
        ]

    sections: list[CorpusSection] = []
    seen_slugs: dict[str, int] = {}
    heading_stack: list[tuple[int, str]] = []
    for idx, (start_pos, level, raw_heading) in enumerate(headings):
        end_pos = headings[idx + 1][0] if idx + 1 < len(headings) else len(text)
        heading_text, base_slug = _extract_heading_and_slug(raw_heading)
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, heading_text))
        count = seen_slugs.get(base_slug, 0)
        seen_slugs[base_slug] = count + 1
        slug = base_slug if count == 0 else f"{base_slug}-{count}"
        section_id = f"{rel_path}#{slug}"
        sections.append(
            CorpusSection(
                section_id=section_id,
                path=rel_path,
                heading=heading_text,
                text=text[start_pos:end_pos].strip(),
                heading_path=" > ".join(h for _, h in heading_stack),
            )
        )
    return sections


def load_corpus_sections(docs_dir: Path = DEFAULT_DOCS_DIR) -> dict[str, CorpusSection]:
    """Load all markdown files in docs_dir and index them by section_id."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {docs_dir}")
    index: dict[str, CorpusSection] = {}
    for md_path in sorted(docs_dir.rglob("*.md")):
        rel_path = md_path.relative_to(docs_dir).as_posix()
        content = md_path.read_text(encoding="utf-8")
        for section in parse_markdown_sections(content, rel_path):
            index[section.section_id] = section
    return index


FENCE_OPEN_RE = re.compile(r"^\s*(?P<fence>`{3,}|~{3,})")


def _split_section_into_blocks(text: str) -> list[str]:
    """Split markdown section text into atomic blocks without ever splitting a code fence."""
    blocks: list[str] = []
    prose_lines: list[str] = []
    fence_lines: list[str] = []
    fence_char: str | None = None
    fence_len = 0

    for line in text.splitlines():
        if fence_char is None:
            m = FENCE_OPEN_RE.match(line)
            if m:
                if prose_lines:
                    para = "\n".join(prose_lines).strip()
                    if para:
                        blocks.append(para)
                    prose_lines = []
                fence_char = m.group("fence")[0]
                fence_len = len(m.group("fence"))
                fence_lines = [line]
            elif not line.strip():
                if prose_lines:
                    para = "\n".join(prose_lines).strip()
                    if para:
                        blocks.append(para)
                    prose_lines = []
            else:
                prose_lines.append(line)
        else:
            fence_lines.append(line)
            stripped = line.strip()
            if (
                len(stripped) >= fence_len
                and set(stripped) == {fence_char}
            ):
                blocks.append("\n".join(fence_lines))
                fence_lines = []
                fence_char = None
                fence_len = 0

    if fence_lines:
        blocks.append("\n".join(fence_lines))
    if prose_lines:
        para = "\n".join(prose_lines).strip()
        if para:
            blocks.append(para)
    return blocks


def _split_oversized_prose(block: str, max_chars: int) -> list[str]:
    """Split a non-fenced prose block at whitespace boundaries if > max_chars."""
    if len(block) <= max_chars or FENCE_OPEN_RE.match(block):
        return [block]
    parts: list[str] = []
    words = block.split()
    current: list[str] = []
    cur_len = 0
    for word in words:
        added = len(word) + (1 if current else 0)
        if current and cur_len + added > max_chars:
            parts.append(" ".join(current))
            current = [word]
            cur_len = len(word)
        else:
            current.append(word)
            cur_len += added
    if current:
        parts.append(" ".join(current))
    return parts


def _merge_small_section_chunks(texts: list[str], min_chars: int) -> list[str]:
    """Merge chunks smaller than min_chars into a neighbor within the same section."""
    if min_chars <= 0 or len(texts) <= 1:
        return texts
    merged = list(texts)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i, text in enumerate(merged):
            if len(text) < min_chars:
                if i == 0:
                    merged[1] = f"{text}\n\n{merged[1]}"
                    merged.pop(0)
                elif i == len(merged) - 1:
                    merged[i - 1] = f"{merged[i - 1]}\n\n{text}"
                    merged.pop(i)
                else:
                    if len(merged[i - 1]) <= len(merged[i + 1]):
                        merged[i - 1] = f"{merged[i - 1]}\n\n{text}"
                        merged.pop(i)
                    else:
                        merged[i + 1] = f"{text}\n\n{merged[i + 1]}"
                        merged.pop(i)
                changed = True
                break
    return merged


def chunk_corpus_semantic(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    chunk_size: int = 800,
    min_chunk_size: int = 150,
) -> list[DocumentChunk]:
    """Chunk corpus documents respecting headings, code fences, min size, and breadcrumbs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not docs_dir.exists():
        raise FileNotFoundError(f"Corpus directory not found: {docs_dir}")

    chunks: list[DocumentChunk] = []
    for md_path in sorted(docs_dir.rglob("*.md")):
        rel_path = md_path.relative_to(docs_dir).as_posix()
        raw = md_path.read_text(encoding="utf-8")
        sections = parse_markdown_sections(raw, rel_path)
        chunk_idx = 0

        for sec in sections:
            if not sec.text.strip():
                continue
            atomic_blocks: list[str] = []
            for blk in _split_section_into_blocks(sec.text):
                atomic_blocks.extend(_split_oversized_prose(blk, chunk_size))

            sec_texts: list[str] = []
            current_blocks: list[str] = []
            current_len = 0
            for blk in atomic_blocks:
                sep = 2 if current_blocks else 0
                if current_blocks and current_len + sep + len(blk) > chunk_size:
                    sec_texts.append("\n\n".join(current_blocks))
                    current_blocks = [blk]
                    current_len = len(blk)
                else:
                    current_blocks.append(blk)
                    current_len += sep + len(blk)
            if current_blocks:
                sec_texts.append("\n\n".join(current_blocks))

            sec_texts = _merge_small_section_chunks(sec_texts, min_chunk_size)
            breadcrumb = sec.heading_path or sec.heading
            for text_body in sec_texts:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{rel_path}::sem_{chunk_idx}",
                        text=text_body,
                        source=rel_path,
                        section_ids=[sec.section_id],
                        metadata={
                            "breadcrumb": breadcrumb,
                            "embed_text": f"{breadcrumb}\n{text_body}",
                        },
                    )
                )
                chunk_idx += 1
    return chunks


def chunk_corpus(
    docs_dir: Path = DEFAULT_DOCS_DIR,
    chunk_size: int = 400,
    chunk_overlap: int = 50,
    strategy: str = "fixed",
) -> list[DocumentChunk]:
    """Chunk all corpus documents while preserving section_id provenance."""
    if strategy == "semantic":
        return chunk_corpus_semantic(docs_dir=docs_dir, chunk_size=chunk_size)
    if strategy != "fixed":
        raise ValueError(f"Unknown chunking strategy: {strategy!r}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    chunks: list[DocumentChunk] = []
    step = chunk_size - chunk_overlap

    for md_path in sorted(docs_dir.rglob("*.md")):
        rel_path = md_path.relative_to(docs_dir).as_posix()
        raw = md_path.read_text(encoding="utf-8")
        sections = parse_markdown_sections(raw, rel_path)

        # Build contiguous text and character spans for each section
        spans: list[tuple[int, int, str]] = []
        parts: list[str] = []
        cursor = 0
        for sec in sections:
            if not sec.text:
                continue
            part = sec.text + "\n\n"
            spans.append((cursor, cursor + len(part), sec.section_id))
            parts.append(part)
            cursor += len(part)

        full_text = "".join(parts).strip()
        if not full_text:
            continue

        start = 0
        idx = 0
        while start < len(full_text):
            end = min(start + chunk_size, len(full_text))
            segment = full_text[start:end].strip()
            if segment:
                overlapping_ids = [
                    sid
                    for s_start, s_end, sid in spans
                    if s_start < end and s_end > start
                ]
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{rel_path}::chunk_{idx}",
                        text=segment,
                        source=rel_path,
                        section_ids=overlapping_ids,
                    )
                )
                idx += 1
            if end >= len(full_text):
                break
            start += step
    return chunks
