"""Interactive CLI viewer and sidecar logger for reviewing golden dataset examples."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from app.corpus import CorpusSection, load_corpus_sections
from evals.datasets import load_dataset
from evals.schema import EvalExample
from evals.validate import grep_refusal_terms

DEFAULT_DOCS_DIR = Path("app/data/fastapi_docs")
DEFAULT_LOG_PATH = Path("evals/review_log.json")
DEFAULT_DATASET_PATHS = (
    Path("evals/datasets/fastapi_qa_dev.jsonl"),
    Path("evals/datasets/fastapi_qa_test.jsonl"),
    Path("evals/datasets/fastapi_qa_draft_34.jsonl"),
)
ReviewDecision = Literal["ok", "edit", "drop"]


def default_existing_datasets() -> list[Path]:
    """Return existing default dataset JSONL paths in deterministic order."""
    return [p for p in DEFAULT_DATASET_PATHS if p.exists()]


def load_examples(dataset_paths: list[Path]) -> list[EvalExample]:
    """Load and concatenate examples from one or more JSONL dataset files."""
    examples: list[EvalExample] = []
    seen_ids: set[str] = set()
    for path in dataset_paths:
        for ex in load_dataset(path):
            if ex.id in seen_ids:
                raise ValueError(f"Duplicate example id '{ex.id}' across {dataset_paths}")
            seen_ids.add(ex.id)
            examples.append(ex)
    return examples


def load_review_log(log_path: Path = DEFAULT_LOG_PATH) -> list[dict[str, str]]:
    """Load sidecar review log entries from JSON."""
    if not log_path.exists():
        return []
    raw = log_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError(f"{log_path} must contain a JSON list")
    return [dict(entry) for entry in data]


def save_review_log(entries: list[dict[str, str]], log_path: Path = DEFAULT_LOG_PATH) -> None:
    """Persist sidecar review log with LF line endings."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(entries, indent=2) + "\n"
    log_path.write_bytes(text.encode("utf-8"))


def next_unreviewed(
    examples: list[EvalExample],
    log_entries: list[dict[str, str]],
) -> EvalExample | None:
    """Return the first example whose id is not yet in log_entries."""
    reviewed_ids = {entry["id"] for entry in log_entries if "id" in entry}
    for ex in examples:
        if ex.id not in reviewed_ids:
            return ex
    return None


def format_example_for_review(
    ex: EvalExample,
    sections: dict[str, CorpusSection],
) -> str:
    """Render an example, its full gold sections, and refusal grep hits for review."""
    lines = [
        "=" * 72,
        f"ID:               {ex.id}",
        f"Category:         {ex.category.value}",
        f"Difficulty:       {ex.difficulty.value}",
        f"Must refuse:      {ex.must_refuse}"
        + (f" ({ex.refusal_subtype.value})" if ex.refusal_subtype else ""),
        f"Created by:       {ex.created_by}",
        "",
        "Question:",
        f"  {ex.question}",
        "",
        "Reference answer:",
        f"  {ex.reference_answer}",
        "",
        "Expected behavior:",
        f"  {ex.expected_behavior}",
        "",
        f"Required facts ({len(ex.required_facts)}):",
    ]
    if ex.required_facts:
        for i, fact in enumerate(ex.required_facts, start=1):
            lines.append(f"  {i}. {fact}")
    else:
        lines.append("  (none)")

    lines.append("")
    if ex.gold_section_ids:
        lines.append(f"Gold sections ({len(ex.gold_section_ids)}):")
        for sid in ex.gold_section_ids:
            lines.append("-" * 72)
            lines.append(f"[{sid}]")
            sec = sections.get(sid)
            if sec is None:
                lines.append("  <MISSING SECTION IN CORPUS>")
            else:
                lines.append(sec.text)
    else:
        lines.append("Gold sections: (none)")

    if ex.must_refuse:
        lines.append("")
        lines.append("Refusal corpus grep hits (key terms):")
        hits = grep_refusal_terms([ex], sections).get(ex.id, [])
        if not hits:
            lines.append("  (0 hits across corpus)")
        else:
            for sid, terms in hits:
                lines.append(f"  - {sid}: {terms}")

    lines.append("=" * 72)
    return "\n".join(lines)


def compute_review_stats(
    examples: list[EvalExample],
    log_entries: list[dict[str, str]],
) -> dict[str, tuple[int, int]]:
    """Return {category: (reviewed_count, unreviewed_count)} across examples."""
    reviewed_ids = {entry["id"] for entry in log_entries if "id" in entry}
    reviewed_by_cat: Counter[str] = Counter()
    unreviewed_by_cat: Counter[str] = Counter()
    for ex in examples:
        cat = ex.category.value
        if ex.id in reviewed_ids:
            reviewed_by_cat[cat] += 1
        else:
            unreviewed_by_cat[cat] += 1

    all_cats = sorted(set(reviewed_by_cat.keys()) | set(unreviewed_by_cat.keys()))
    return {cat: (reviewed_by_cat[cat], unreviewed_by_cat[cat]) for cat in all_cats}


def review_next_interactive(
    examples: list[EvalExample],
    sections: dict[str, CorpusSection],
    log_path: Path = DEFAULT_LOG_PATH,
) -> bool:
    """Display the next unreviewed example, prompt for ok/edit/drop + note, and log it."""
    entries = load_review_log(log_path)
    ex = next_unreviewed(examples, entries)
    if ex is None:
        print(f"All {len(examples)} examples have been reviewed in {log_path}.")
        return False

    print(format_example_for_review(ex, sections))
    while True:
        try:
            raw = input("Decision [ok / edit / drop / q]: ").strip().lower()
        except EOFError:
            print("\nAborted (EOF); review_log.json unchanged.")
            return False
        if raw in {"q", "quit"}:
            print("Quit without logging.")
            return False
        if raw in {"ok", "edit", "drop"}:
            decision = raw
            break
        print("Please enter 'ok', 'edit', 'drop', or 'q'.")

    try:
        note = input("Optional note (Enter to skip): ").strip()
    except EOFError:
        note = ""

    entry: dict[str, str] = {
        "id": ex.id,
        "category": ex.category.value,
        "status": decision,
        "reviewed_at": datetime.now(UTC).isoformat(),
    }
    if note:
        entry["note"] = note

    entries.append(entry)
    save_review_log(entries, log_path)
    print(f"Logged {ex.id} as '{decision}' in {log_path} ({len(entries)}/{len(examples)} done).")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive golden dataset review viewer.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        type=Path,
        default=None,
        help="JSONL dataset files to review (defaults to dev + test + draft_34).",
    )
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument(
        "--next",
        action="store_true",
        help="Show the next unreviewed example and prompt for ok/edit/drop.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print reviewed and unreviewed counts by category.",
    )
    args = parser.parse_args()

    dataset_paths = args.datasets if args.datasets is not None else default_existing_datasets()
    examples = load_examples(dataset_paths)

    if args.stats:
        entries = load_review_log(args.log)
        stats = compute_review_stats(examples, entries)
        total_rev = sum(r for r, _ in stats.values())
        total_unrev = sum(u for _, u in stats.values())
        print(f"Review progress: {total_rev}/{total_rev + total_unrev} reviewed ({args.log})")
        for cat, (rev, unrev) in stats.items():
            print(f"  - {cat:<24} reviewed={rev:2d}, unreviewed={unrev:2d}")
        if not args.next:
            return

    if args.next or not args.stats:
        sections = load_corpus_sections(args.docs_dir)
        review_next_interactive(examples, sections, log_path=args.log)


if __name__ == "__main__":
    main()
