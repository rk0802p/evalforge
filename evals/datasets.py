"""JSONL dataset loader with line-numbered validation and unique-id enforcement."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from evals.schema import EvalExample


def load_dataset_with_errors(path: Path) -> tuple[list[EvalExample], list[str]]:
    """Load a JSONL dataset, returning (valid_examples, line_numbered_errors)."""
    examples: list[EvalExample] = []
    errors: list[str] = []
    seen_ids: set[str] = set()

    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            example = EvalExample.model_validate_json(stripped)
        except ValidationError as exc:
            errors.append(f"{path}:{line_no}: {exc.errors()[0]['msg']}")
            continue
        if example.id in seen_ids:
            errors.append(f"{path}:{line_no}: Duplicate example id '{example.id}'")
            continue
        seen_ids.add(example.id)
        examples.append(example)

    if not examples and not errors:
        errors.append(f"{path}: Dataset is empty")
    return examples, errors


def load_dataset(path: Path) -> list[EvalExample]:
    """Load and strictly validate evaluation examples from a JSONL file."""
    examples, errors = load_dataset_with_errors(path)
    if errors:
        raise ValueError("\n".join(errors))
    return examples
