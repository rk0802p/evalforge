"""Dataset validation, grounding, and quality report CLI (`python -m evals.validate`)."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from app.corpus import DEFAULT_DOCS_DIR, CorpusSection, load_corpus_sections
from evals.datasets import load_dataset_with_errors
from evals.schema import EvalExample, validate_section_ids

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "on",
        "of",
        "for",
        "to",
        "is",
        "are",
        "how",
        "what",
        "do",
        "does",
        "you",
        "if",
        "can",
        "with",
        "and",
        "or",
        "by",
        "from",
        "fastapi",
    }
)


def tokenize(text: str) -> set[str]:
    """Lowercase alphanumeric tokens minus common stopwords."""
    tokens = set(re.findall(r"[a-z0-9_]+", text.lower()))
    return tokens - STOPWORDS


def jaccard_similarity(a: str, b: str) -> float:
    """Compute token Jaccard similarity between two strings."""
    ta, tb = tokenize(a), tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def heading_lexical_overlap(question: str, heading: str) -> float:
    """Fraction of heading content tokens appearing in the question (0.0 if < 3 tokens)."""
    q_tokens = tokenize(question)
    h_tokens = tokenize(heading)
    if len(h_tokens) < 3:
        return 0.0
    return len(q_tokens & h_tokens) / len(h_tokens)


def check_grounding(
    examples: list[EvalExample],
    sections: dict[str, CorpusSection],
) -> list[str]:
    """Verify every required_fact appears case-insensitively in >= 1 gold section."""
    violations: list[str] = []
    for ex in examples:
        if ex.must_refuse:
            continue
        combined_gold = "\n".join(
            sections[sid].text.lower() for sid in ex.gold_section_ids if sid in sections
        )
        for fs in ex.fact_specs():
            if fs.canonical.lower() not in combined_gold:
                violations.append(
                    f"[{ex.id}] required_fact {fs.canonical!r} not found in gold_section_ids"
                )
    return violations


def grep_refusal_terms(
    examples: list[EvalExample],
    sections: dict[str, CorpusSection],
    max_hits_per_example: int = 5,
) -> dict[str, list[tuple[str, list[str]]]]:
    """For each must_refuse example, find corpus sections matching question key terms."""
    hits_by_id: dict[str, list[tuple[str, list[str]]]] = {}
    section_lower = {sid: sec.text.lower() for sid, sec in sections.items()}
    for ex in examples:
        if not ex.must_refuse:
            continue
        terms = sorted(t for t in tokenize(ex.question) if len(t) >= 3)
        matches: list[tuple[str, list[str]]] = []
        for sid, text_low in section_lower.items():
            matched = [t for t in terms if re.search(rf"\b{re.escape(t)}\b", text_low)]
            if matched:
                matches.append((sid, matched))
        matches.sort(key=lambda item: len(item[1]), reverse=True)
        hits_by_id[ex.id] = matches[:max_hits_per_example]
    return hits_by_id


class ValidationReport(BaseModel):
    """Structured output of dataset validation checks."""

    total_examples: int
    category_counts: dict[str, int]
    difficulty_counts: dict[str, int]
    split_counts: dict[str, int]
    must_refuse_share: float
    schema_errors: list[str]
    section_errors: list[str]
    grounding_violations: list[str]
    refusal_grep_hits: dict[str, list[tuple[str, list[str]]]]
    near_duplicates: list[tuple[str, str, float]]
    high_heading_overlap: list[tuple[str, str, float]]


def validate_datasets(
    dataset_paths: list[Path],
    docs_dir: Path = DEFAULT_DOCS_DIR,
    jaccard_threshold: float = 0.55,
    overlap_threshold: float = 0.6,
) -> ValidationReport:
    """Validate dataset files against schema, corpus sections, grounding, and duplicates."""
    all_examples: list[EvalExample] = []
    schema_errors: list[str] = []
    seen_ids: set[str] = set()

    for path in dataset_paths:
        if not path.exists():
            schema_errors.append(f"Dataset file not found: {path}")
            continue
        examples, errors = load_dataset_with_errors(path)
        schema_errors.extend(errors)
        for ex in examples:
            if ex.id in seen_ids:
                schema_errors.append(f"{path}: Duplicate example id across splits '{ex.id}'")
            seen_ids.add(ex.id)
            all_examples.append(ex)

    sections: dict[str, CorpusSection] = load_corpus_sections(docs_dir)
    section_errors = validate_section_ids(all_examples, set(sections.keys()))
    grounding_violations = check_grounding(all_examples, sections)
    refusal_grep_hits = grep_refusal_terms(all_examples, sections)

    near_duplicates: list[tuple[str, str, float]] = []
    for i, ex_a in enumerate(all_examples):
        for ex_b in all_examples[i + 1 :]:
            sim = jaccard_similarity(ex_a.question, ex_b.question)
            if sim >= jaccard_threshold:
                near_duplicates.append((ex_a.id, ex_b.id, round(sim, 3)))

    high_overlap: list[tuple[str, str, float]] = []
    for ex in all_examples:
        for sid in ex.gold_section_ids:
            sec = sections.get(sid)
            if sec is None:
                continue
            score = heading_lexical_overlap(ex.question, sec.heading)
            if score > overlap_threshold:
                high_overlap.append((ex.id, sid, round(score, 3)))

    total = len(all_examples)
    refuse_count = sum(1 for ex in all_examples if ex.must_refuse)
    return ValidationReport(
        total_examples=total,
        category_counts=dict(Counter(ex.category.value for ex in all_examples)),
        difficulty_counts=dict(Counter(ex.difficulty.value for ex in all_examples)),
        split_counts=dict(Counter(ex.split.value for ex in all_examples)),
        must_refuse_share=round(refuse_count / total, 4) if total else 0.0,
        schema_errors=schema_errors,
        section_errors=section_errors,
        grounding_violations=grounding_violations,
        refusal_grep_hits=refusal_grep_hits,
        near_duplicates=near_duplicates,
        high_heading_overlap=high_overlap,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate evalforge golden datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        type=Path,
        default=[
            Path("evals/datasets/fastapi_qa_dev.jsonl"),
            Path("evals/datasets/fastapi_qa_test.jsonl"),
        ],
    )
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    args = parser.parse_args()

    report = validate_datasets(args.datasets, docs_dir=args.docs_dir)
    print(f"Total valid examples: {report.total_examples}")
    print(f"Category counts:      {report.category_counts}")
    print(f"Difficulty counts:    {report.difficulty_counts}")
    print(f"Split counts:         {report.split_counts}")
    print(f"must_refuse share:    {report.must_refuse_share:.1%}")
    print(f"Schema errors ({len(report.schema_errors)}):")
    for err in report.schema_errors:
        print(f"  - {err}")
    print(f"Section errors ({len(report.section_errors)}):")
    for err in report.section_errors:
        print(f"  - {err}")
    print(f"Grounding violations ({len(report.grounding_violations)}):")
    for err in report.grounding_violations:
        print(f"  - {err}")
    print("must_refuse corpus grep hits:")
    for ex_id, hits in report.refusal_grep_hits.items():
        print(f"  - {ex_id}: {hits}")
    print(f"Near-duplicate pairs ({len(report.near_duplicates)}):")
    for id_a, id_b, sim in report.near_duplicates:
        print(f"  - {id_a} <-> {id_b} (jaccard={sim})")
    print(f"High heading lexical overlap > 0.6 ({len(report.high_heading_overlap)}):")
    for ex_id, sid, score in report.high_heading_overlap:
        print(f"  - {ex_id} @ {sid} (overlap={score})")

    has_failures = bool(
        report.schema_errors or report.section_errors or report.grounding_violations
    )
    return 1 if has_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
