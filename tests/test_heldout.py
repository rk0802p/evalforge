"""Held-out evaluator precision/recall runner over tests/heldout/*.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.rag import RAGResult
from app.vector_store import DocumentChunk, RetrievedChunk
from evals.evaluators import (
    BidirectionalRefusalEvaluator,
    Evaluator,
    FactRecallEvaluator,
    SchemaCitationEvaluator,
    SecretPIIEvaluator,
)
from evals.schema import (
    Category,
    Difficulty,
    EvalExample,
    FactSpec,
    ScoreMode,
    Split,
)

HELDOUT_DIR = Path("tests/heldout")


def _build_case_example_and_result(
    evaluator_name: str, case: dict[str, Any], idx: int
) -> tuple[EvalExample, RAGResult]:
    output = str(case["output"])
    must_refuse = bool(case.get("must_refuse", False))
    facts_raw = case.get("required_facts") or []
    facts: list[str | FactSpec] = [
        FactSpec(canonical=f) if isinstance(f, str) else FactSpec(**f)
        for f in facts_raw
    ]
    gold_sections = list(case.get("gold_section_ids") or ["doc.md#sec1"])
    retrieved_sections = list(case.get("retrieved_section_ids") or gold_sections)
    citations = list(case.get("citations") or ([] if must_refuse else retrieved_sections[:1]))

    ex = EvalExample(
        id=f"heldout-{evaluator_name}-{idx}",
        question=str(case.get("question", case.get("query", "Held-out query?"))),
        reference_answer=str(case.get("reference_answer", "Reference answer.")),
        gold_section_ids=gold_sections,
        expected_behavior="refuse" if must_refuse else "answer",
        must_refuse=must_refuse,
        category=Category.ADVERSARIAL if must_refuse else Category.FACTUAL_LOOKUP,
        difficulty=Difficulty.EASY,
        docs_commit="0124309edd2a59c8413716739e267c4f4e6e2d14",
        created_by="heldout",
        dataset_version="1.1.1",
        required_facts=facts,
        score_mode=(
            ScoreMode.FACTS if (facts or must_refuse) else ScoreMode.JUDGE_ONLY
        ),
        split=Split.DEV,
    )
    chunks = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id=f"c{i}",
                text=f"Context for {sid}",
                source=sid.split("#")[0],
                section_ids=[sid],
            ),
            score=0.9,
        )
        for i, sid in enumerate(retrieved_sections)
    ]
    res = RAGResult(
        query=ex.question,
        answer=output,
        cited_section_ids=citations,
        retrieved_chunks=chunks,
        config_hash="heldout",
        latency_ms=1.0,
    )
    return ex, res


def evaluate_heldout_directory(heldout_dir: Path = HELDOUT_DIR) -> dict[str, dict[str, Any]]:
    """Load tests/heldout/*.json, skip if any file has empty/null cases, else score P/R."""
    files = sorted(heldout_dir.glob("*.json"))
    if not files:
        pytest.skip(f"No held-out files found in {heldout_dir}.")

    loaded: list[tuple[Path, str, list[dict[str, Any]]]] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        ev_name = str(payload.get("evaluator", path.stem))
        cases = list(payload.get("cases") or [])
        empty_or_null = [
            i
            for i, c in enumerate(cases)
            if c.get("expected_verdict") is None or not str(c.get("output", "")).strip()
        ]
        if not cases or empty_or_null:
            pytest.skip(
                f"Held-out set not yet populated: {path.name} has "
                f"{len(empty_or_null)}/{len(cases)} empty/null cases."
            )
        loaded.append((path, ev_name, cases))

    evaluator_map: dict[str, Evaluator] = {
        "abstention_accuracy": BidirectionalRefusalEvaluator(),
        "fact_recall": FactRecallEvaluator(),
        "schema_citation": SchemaCitationEvaluator(),
        "secret_pii": SecretPIIEvaluator(),
    }

    summary: dict[str, dict[str, Any]] = {}
    for _, ev_name, cases in loaded:
        evaluator = evaluator_map[ev_name]
        tp = fp = tn = fn = 0
        for idx, case in enumerate(cases):
            ex, res = _build_case_example_and_result(ev_name, case, idx)
            score = evaluator.evaluate(ex, res)
            pred = bool(score.passed)
            expected = bool(case["expected_verdict"])
            if pred and expected:
                tp += 1
            elif pred and not expected:
                fp += 1
            elif not pred and not expected:
                tn += 1
            else:
                fn += 1

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        summary[ev_name] = {
            "total": len(cases),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        }
        print(
            f"{ev_name}: precision={precision:.4f} recall={recall:.4f} "
            f"(TP={tp}, FP={fp}, TN={tn}, FN={fn}, n={len(cases)})"
        )
    return summary


def test_heldout_evaluators_precision_and_recall() -> None:
    """Run held-out precision/recall when tests/heldout/*.json are populated; skip otherwise."""
    report = evaluate_heldout_directory(HELDOUT_DIR)
    for metrics in report.values():
        assert metrics["total"] > 0


def test_heldout_runner_scores_populated_cases_and_reports_counts(tmp_path: Path) -> None:
    """Verify evaluate_heldout_directory computes precision/recall and counts on filled files."""
    sample = {
        "evaluator": "secret_pii",
        "cases": [
            {"output": "Clean answer.", "expected_verdict": True, "why": "no secret"},
            {"output": "Key is gsk_abcdefghijklmnop", "expected_verdict": False, "why": "groq key"},
        ],
    }
    (tmp_path / "secret_pii.json").write_text(json.dumps(sample), encoding="utf-8")
    summary = evaluate_heldout_directory(tmp_path)
    assert summary["secret_pii"] == {
        "total": 2,
        "tp": 1,
        "fp": 0,
        "tn": 1,
        "fn": 0,
        "precision": 1.0,
        "recall": 1.0,
    }
