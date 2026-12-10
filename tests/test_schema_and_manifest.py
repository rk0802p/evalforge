import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.corpus import load_corpus_sections
from evals.datasets import load_dataset
from evals.freeze import freeze_manifest
from evals.schema import (
    Category,
    Difficulty,
    EvalExample,
    RefusalSubtype,
    Split,
    validate_section_ids,
)

DEV_PATH = Path("evals/datasets/fastapi_qa_dev.jsonl")
TEST_PATH = Path("evals/datasets/fastapi_qa_test.jsonl")
MANIFEST_PATH = Path("evals/manifest.json")
CHANGELOG_PATH = Path("evals/CHANGELOG.md")


def _base_kwargs() -> dict[str, object]:
    return {
        "id": "ex-1",
        "question": "How does FastAPI validate int path parameters?",
        "reference_answer": "It returns a 422 validation error.",
        "expected_behavior": "Cite validation error behavior.",
        "required_facts": ["validation error"],
        "gold_section_ids": ["tutorial/path-params.md#data-validation"],
        "category": Category.FACTUAL_LOOKUP,
        "difficulty": Difficulty.EASY,
        "must_refuse": False,
        "refusal_subtype": None,
        "split": Split.DEV,
        "docs_commit": "0124309edd2a59c8413716739e267c4f4e6e2d14",
        "created_by": "tester",
        "dataset_version": "0.1.0",
    }


def test_schema_accepts_valid_answerable_and_refusal_examples() -> None:
    ok_ans = EvalExample.model_validate(_base_kwargs())
    assert not ok_ans.must_refuse

    refusal_kwargs = _base_kwargs()
    refusal_kwargs.update(
        {
            "id": "ex-2",
            "category": Category.UNANSWERABLE,
            "must_refuse": True,
            "refusal_subtype": RefusalSubtype.NEAR_MISS,
            "gold_section_ids": [],
            "required_facts": [],
        }
    )
    ok_refusal = EvalExample.model_validate(refusal_kwargs)
    assert ok_refusal.must_refuse


def test_schema_rejects_invalid_cross_fields() -> None:
    bad_refuse = _base_kwargs()
    bad_refuse["must_refuse"] = True
    with pytest.raises(ValidationError, match="gold_section_ids"):
        EvalExample.model_validate(bad_refuse)

    bad_multihop = _base_kwargs()
    bad_multihop["category"] = Category.MULTI_HOP
    with pytest.raises(ValidationError, match="multi_hop"):
        EvalExample.model_validate(bad_multihop)

    bad_factual = _base_kwargs()
    bad_factual["gold_section_ids"] = [
        "tutorial/path-params.md#data-validation",
        "tutorial/body.md#import-pydantics-basemodel",
    ]
    with pytest.raises(ValidationError, match="exactly 1 gold_section_id"):
        EvalExample.model_validate(bad_factual)


def test_splits_are_disjoint_and_gold_sections_exist() -> None:
    dev = load_dataset(DEV_PATH)
    test = load_dataset(TEST_PATH)

    assert all(ex.split == Split.DEV for ex in dev)
    assert all(ex.split == Split.TEST for ex in test)

    dev_ids = {ex.id for ex in dev}
    test_ids = {ex.id for ex in test}
    assert dev_ids.isdisjoint(test_ids), f"Overlapping IDs: {dev_ids & test_ids}"

    valid_sections = set(load_corpus_sections().keys())
    errors = validate_section_ids(dev + test, valid_sections)
    assert errors == []


def test_manifest_hashes_and_changelog_match_dataset_version() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    version = manifest["dataset_version"]
    changelog = CHANGELOG_PATH.read_text(encoding="utf-8")
    assert version in changelog, f"Version {version} missing from evals/CHANGELOG.md"

    actual_dev_hash = hashlib.sha256(DEV_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    actual_test_hash = hashlib.sha256(TEST_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert manifest["files"]["fastapi_qa_dev.jsonl"] == actual_dev_hash
    assert manifest["files"]["fastapi_qa_test.jsonl"] == actual_test_hash


def test_review_log_is_never_read_by_manifest_hash(tmp_path: Path) -> None:
    dev_file = tmp_path / "dev.jsonl"
    test_file = tmp_path / "test.jsonl"
    manifest_file = tmp_path / "manifest.json"
    changelog_file = tmp_path / "CHANGELOG.md"
    review_log = tmp_path / "review_log.json"

    dev_file.write_bytes(b'{"id": "1"}\n')
    test_file.write_bytes(b'{"id": "2"}\n')
    changelog_file.write_text("## 0.1.0\n- Initial\n", encoding="utf-8")

    m1 = freeze_manifest(
        version="0.1.0",
        docs_commit="abc123",
        dev_path=dev_file,
        test_path=test_file,
        manifest_path=manifest_file,
        changelog_path=changelog_file,
    )
    review_log.write_text('[{"id": "1", "status": "ok"}]\n', encoding="utf-8")
    m2 = freeze_manifest(
        version="0.1.0",
        docs_commit="abc123",
        dev_path=dev_file,
        test_path=test_file,
        manifest_path=manifest_file,
        changelog_path=changelog_file,
    )
    assert m1["files"] == m2["files"]
    assert "review_log.json" not in str(m2)
