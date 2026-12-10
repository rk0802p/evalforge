"""Tests for evals/audit.py and evals/judge_audit.py blind export/scoring."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from evals import audit, judge_audit


def test_audit_sampling_and_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report_path = tmp_path / "exp.json"
    log_path = tmp_path / "audit_log.json"
    report = {
        "results": [
            {
                "example_id": f"ex-{i}",
                "query": f"Question {i}?",
                "answer": f"Answer {i}.",
                "refused": False,
                "cited_section_ids": ["doc.md#sec"],
                "scores": [
                    {"metric": "fact_recall", "passed": i % 2 == 0, "reason": "ok"},
                    {"metric": "schema_citation", "passed": True, "reason": "valid"},
                ],
            }
            for i in range(4)
        ]
    }
    report_path.write_text(json.dumps(report), encoding="utf-8", newline="\n")

    s1 = audit.sample_results_for_audit(report, n=2, seed=42)
    s2 = audit.sample_results_for_audit(report, n=2, seed=42)
    assert len(s1) == 2
    assert [x["example_id"] for x in s1] == [x["example_id"] for x in s2]

    # Interactive round-trip via main(): 2 sampled examples x 2 metrics = 4 inputs
    inputs = iter(["p", "p", "f", "p"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evals.audit",
            "--report",
            str(report_path),
            "--n",
            "2",
            "--seed",
            "42",
            "--log",
            str(log_path),
        ],
    )
    audit.main()

    assert log_path.exists()
    assert b"\r\n" not in log_path.read_bytes()
    entries = json.loads(log_path.read_text(encoding="utf-8"))
    assert len(entries) == 2

    known = [
        {
            "example_id": "a",
            "human_verdicts": {"fact_recall": True, "schema_citation": True},
            "evaluator_verdicts": {"fact_recall": True, "schema_citation": True},
        },
        {
            "example_id": "b",
            "human_verdicts": {"fact_recall": False, "schema_citation": True},
            "evaluator_verdicts": {"fact_recall": True, "schema_citation": True},
        },
        {
            "example_id": "c",
            "human_verdicts": {"fact_recall": False},
            "evaluator_verdicts": {"fact_recall": False, "schema_citation": False},
        },
    ]
    agree = audit.compute_agreement(known)
    assert agree == {"fact_recall": (2, 3), "schema_citation": (2, 2)}


def test_judge_audit_claims_export_blindness_key_separation_and_score(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    faith_path = tmp_path / "faith.json"
    exp_path = tmp_path / "exp.json"
    sheet_path = tmp_path / "claim_audit_sheet.json"

    exp_path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "example_id": "ex-1",
                        "retrieved_contexts": ["FastAPI uses Query for validations."],
                    },
                    {
                        "example_id": "ex-2",
                        "retrieved_contexts": ["BackgroundTasks run after response."],
                    },
                ]
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    faith_path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "example_id": "ex-1",
                        "status": "scored",
                        "query": "Q1",
                        "claims": [
                            {"claim": "c0", "verdict": "supported", "evidence_quote": "Query"},
                            {"claim": "c1", "verdict": "supported", "evidence_quote": "FastAPI"},
                        ],
                    },
                    {
                        "example_id": "ex-2",
                        "status": "scored",
                        "query": "Q2",
                        "claims": [
                            {"claim": "c2", "verdict": "supported", "evidence_quote": "after"},
                            {
                                "claim": "c3",
                                "verdict": "unsupported",
                                "evidence_quote": "",
                                "downgraded": True,
                            },
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
        newline="\n",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evals.judge_audit",
            "--mode",
            "claims",
            "--export",
            "--faithfulness-path",
            str(faith_path),
            "--experiment-path",
            str(exp_path),
            "--n-claims",
            "4",
            "--out",
            str(sheet_path),
        ],
    )
    assert judge_audit.main() == 0

    key_path = tmp_path / "claim_audit_sheet_key.json"
    assert sheet_path.exists()
    assert key_path.exists()

    sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert len(sheet) == 4
    assert len(key) == 4

    # Blindness + key separation: sheet must not leak any judge/evaluator verdicts
    forbidden_keys = {
        "judge_verdict",
        "raw_verdict",
        "evaluator_verdicts",
        "verdict",
        "claimed_verdict",
        "downgraded",
    }
    for row in sheet:
        assert forbidden_keys.isdisjoint(row.keys())
        assert row["annotator_verdict"] is None

    for krow in key:
        assert {"audit_id", "judge_verdict", "raw_verdict"}.issubset(krow.keys())

    # Fill annotator_verdict in sheet to produce 1 disagreement (3/4 agree, kappa=0.5 vs sklearn)
    key_by_id = {r["audit_id"]: r["judge_verdict"] for r in key}
    flipped_once = False
    for row in sheet:
        jv = bool(key_by_id[row["audit_id"]])
        if jv and not flipped_once:
            row["annotator_verdict"] = False
            flipped_once = True
        else:
            row["annotator_verdict"] = jv
    sheet_path.write_text(json.dumps(sheet, indent=2) + "\n", encoding="utf-8", newline="\n")

    capsys.readouterr()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evals.judge_audit",
            "--mode",
            "claims",
            "--score",
            "--out",
            str(sheet_path),
        ],
    )
    assert judge_audit.main() == 0
    out = json.loads(capsys.readouterr().out)
    jvh = out["judge_vs_human"]
    assert jvh["agree"] == 3
    assert jvh["total"] == 4
    assert jvh["cohen_kappa"] == 0.5
    assert jvh["confusion_matrix"] == {
        "both_supported": 2,
        "judge_supported_human_unsupported": 1,
        "judge_unsupported_human_supported": 0,
        "both_unsupported": 1,
    }

    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.metrics import cohen_kappa_score

        y_j = [bool(key_by_id[r["audit_id"]]) for r in sheet]
        y_h = [bool(r["annotator_verdict"]) for r in sheet]
        assert round(float(cohen_kappa_score(y_j, y_h)), 4) == jvh["cohen_kappa"]


def test_judge_audit_reports_always_supported_baseline_annotators_and_pref_postfix_diff() -> None:
    unlabeled_sheet = json.loads(judge_audit.DEFAULT_CLAIM_SHEET.read_text(encoding="utf-8"))
    assert len(unlabeled_sheet) == 30
    assert all(row.get("annotator_verdict") is None for row in unlabeled_sheet)
    assert all("human_verdict" not in row and "annotator" not in row for row in unlabeled_sheet)
    assert judge_audit.score_claim_audit_sheet()["n_labeled"] == 0

    res = judge_audit.score_claim_audit_sheet(
        sheet_path=judge_audit.DEFAULT_CLAIM_CLAUDE_LABELS,
        key_path=judge_audit.DEFAULT_CLAIM_KEY,
    )
    assert res["n_labeled"] == 30
    assert res["annotators"] == {"claude": 30}
    baseline = res["always_supported_baseline"]
    assert baseline["agree"] == 27
    assert baseline["total"] == 30
    assert baseline["percent_agreement"] == 90.0
    assert baseline["cohen_kappa"] == 0.0
    assert baseline["confusion_matrix"] == {
        "both_supported": 27,
        "judge_supported_human_unsupported": 3,
        "judge_unsupported_human_supported": 0,
        "both_unsupported": 0,
    }
    changes = res["pre_to_post_fix_changes"]
    assert len(changes) == 7
    assert {c["audit_id"] for c in changes} == {
        "fastapi-09#c0",
        "fastapi-09#c3",
        "fastapi-16#c3",
        "fastapi-29#c0",
        "fastapi-33#c1",
        "fastapi-37#c3",
        "fastapi-40#c0",
    }
    assert all(c["pre_fix_verdict"] is False and c["post_fix_verdict"] is True for c in changes)


def test_stratified_human_claim_sheet_generation_and_blindness(tmp_path: Path) -> None:
    from collections import Counter

    dev_exp = tmp_path / "dev_exp.json"
    test_exp = tmp_path / "test_exp.json"
    dev_fc = tmp_path / "dev_fc.json"
    test_fc = tmp_path / "test_fc.json"

    def _build_fixture(prefix: str, n_examples: int) -> tuple[dict[str, Any], dict[str, Any]]:
        exp_rows = []
        fc_rows = []
        for ex_i in range(n_examples):
            eid = f"{prefix}-{ex_i}"
            exp_rows.append({"example_id": eid, "retrieved_contexts": [f"Context {eid}."]})
            claims = []
            for c_i in range(4):
                # First 2 claims unsupported/downgraded so we test max-2-per-example & cap=20
                is_neg = c_i < 2
                claims.append(
                    {
                        "claim": (
                            f"async def f_{ex_i}_{c_i}(): returns 422 error."
                            if c_i % 2 == 0
                            else f"FastAPI validates Query parameter {ex_i}_{c_i}."
                        ),
                        "verdict": "unsupported" if is_neg else "supported",
                        "claimed_verdict": (
                            "supported"
                            if c_i == 1
                            else ("unsupported" if is_neg else "supported")
                        ),
                        "evidence_quote": "fabricated" if c_i == 1 else f"Context {eid}.",
                        "downgraded": c_i == 1,
                    }
                )
            fc_rows.append(
                {
                    "example_id": eid,
                    "status": "scored",
                    "query": f"Question {eid}?",
                    "claims": claims,
                }
            )
        return {"results": exp_rows}, {"results": fc_rows}

    d_exp_obj, d_fc_obj = _build_fixture("dev", 15)
    t_exp_obj, t_fc_obj = _build_fixture("test", 8)
    dev_exp.write_text(json.dumps(d_exp_obj), encoding="utf-8")
    test_exp.write_text(json.dumps(t_exp_obj), encoding="utf-8")
    dev_fc.write_text(json.dumps(d_fc_obj), encoding="utf-8")
    test_fc.write_text(json.dumps(t_fc_obj), encoding="utf-8")

    blind_rows, key_rows = judge_audit.sample_stratified_claim_audit(
        sources=[(dev_fc, dev_exp, "dev"), (test_fc, test_exp, "test")],
        n_claims=40,
        max_non_supported=20,
        max_per_example=2,
        seed=42,
    )
    assert len(blind_rows) == 40
    assert len(key_rows) == 40
    ex_counts = Counter(row["example_id"] for row in blind_rows)
    assert all(cnt <= 2 for cnt in ex_counts.values())

    forbidden_keys = {
        "evidence_quote",
        "judge_verdict",
        "raw_verdict",
        "claimed_verdict",
        "verdict",
        "downgraded",
        "evaluator_verdicts",
        "stratum",
        "annotator",
    }
    for row in blind_rows:
        assert forbidden_keys.isdisjoint(row.keys())
        assert row["annotator_verdict"] is None
        assert row["claim_type"] in {
            "code_signature",
            "error_or_negation",
            "api_parameter",
            "behavioral",
        }
        assert row["split"] in {"dev", "test"}

    key_by_id = {k["audit_id"]: k for k in key_rows}
    n_unsup_or_dg = sum(
        1 for k in key_rows if (not k["judge_verdict"]) or k.get("downgraded", False)
    )
    assert n_unsup_or_dg == 20
    # Shuffled: first 20 rows must not all share the same verdict
    first20_verdicts = {key_by_id[r["audit_id"]]["judge_verdict"] for r in blind_rows[:20]}
    assert first20_verdicts == {True, False}


def test_committed_human_blind_sheet_has_40_claims_and_zero_key_fields() -> None:
    from collections import Counter

    sheet_path = Path("evals/probes/claim_audit_sheet_human.json")
    key_path = Path("evals/probes/claim_audit_sheet_human_key.json")
    assert sheet_path.exists()
    assert key_path.exists()

    sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert len(sheet) == 40
    assert len(key) == 40
    assert max(Counter(r["example_id"] for r in sheet).values()) <= 2
    assert {"dev", "test"}.issubset({r["split"] for r in sheet})

    forbidden_keys = {
        "evidence_quote",
        "judge_verdict",
        "raw_verdict",
        "claimed_verdict",
        "verdict",
        "downgraded",
        "evaluator_verdicts",
        "stratum",
        "annotator",
        "human_verdict",
    }
    for row in sheet:
        assert forbidden_keys.isdisjoint(row.keys())
        assert row["annotator_verdict"] is None
        assert bool(row.get("claim_type"))

    key_by_id = {k["audit_id"]: k for k in key}
    assert all(r["audit_id"] in key_by_id for r in sheet)
    n_non_supp = sum(1 for k in key if (not k["judge_verdict"]) or k.get("downgraded", False))
    assert n_non_supp == 20


def test_answer_audit_sheet_export_blindness_and_scoring(tmp_path: Path) -> None:
    dev_rep = tmp_path / "dev_rep.json"
    test_rep = tmp_path / "test_rep.json"
    dev_ds = tmp_path / "dev.jsonl"
    test_ds = tmp_path / "test.jsonl"

    from evals.schema import Category, Difficulty, EvalExample, ScoreMode, Split

    doc_commit = "0124309edd2a59c8413716739e267c4f4e6e2d14"
    ex_d1 = EvalExample(
        id="d1",
        question="Q d1?",
        reference_answer="Ref d1",
        expected_behavior="Exp d1",
        required_facts=["422"],
        gold_section_ids=["doc.md#s1"],
        category=Category.FACTUAL_LOOKUP,
        difficulty=Difficulty.EASY,
        must_refuse=False,
        score_mode=ScoreMode.FACTS,
        split=Split.DEV,
        docs_commit=doc_commit,
        created_by="test",
        dataset_version="1.1.1",
    )
    ex_d2 = ex_d1.model_copy(update={"id": "d2", "score_mode": ScoreMode.JUDGE_ONLY})
    ex_t1 = ex_d1.model_copy(update={"id": "t1", "split": Split.TEST})
    dev_ds.write_text(
        ex_d1.model_dump_json() + "\n" + ex_d2.model_dump_json() + "\n",
        encoding="utf-8",
    )
    test_ds.write_text(ex_t1.model_dump_json() + "\n", encoding="utf-8")

    dev_rep.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "example_id": "d1",
                        "query": "Q d1?",
                        "answer": "422",
                        "refused": False,
                        "answer_passed": True,
                        "retrieved_contexts": ["ctx d1"],
                        "scores": [
                            {"metric": "fact_recall", "passed": True, "status": "scored"},
                            {"metric": "answer_judge", "passed": True, "status": "scored"},
                        ],
                    },
                    {
                        "example_id": "d2",
                        "query": "Q d2?",
                        "answer": "wrong",
                        "refused": False,
                        "answer_passed": False,
                        "retrieved_contexts": ["ctx d2"],
                        "scores": [
                            {"metric": "fact_recall", "passed": None, "status": "na"},
                            {"metric": "answer_judge", "passed": False, "status": "scored"},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    test_rep.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "example_id": "t1",
                        "query": "Q t1?",
                        "answer": "bad",
                        "refused": False,
                        "answer_passed": False,
                        "retrieved_contexts": ["ctx t1"],
                        "scores": [
                            {"metric": "fact_recall", "passed": False, "status": "scored"},
                            {"metric": "answer_judge", "passed": False, "status": "scored"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    sheet, key = judge_audit.export_answer_audit_sheet(
        sources=[(dev_rep, dev_ds, "dev"), (test_rep, test_ds, "test")],
        seed=42,
    )
    assert len(sheet) == 3
    assert len(key) == 3
    allowed_fields = {
        "audit_id",
        "example_id",
        "split",
        "question",
        "reference_answer",
        "retrieved_contexts",
        "answer",
        "annotator_verdict",
    }
    for row in sheet:
        assert set(row.keys()) == allowed_fields
        assert row["annotator_verdict"] is None

    # Fill labels: d1=True, d2=False, t1=True (so fact_matcher/judge has TP=1, TN=1, FN=1, FP=0)
    sheet_path = tmp_path / "sheet.json"
    key_path = tmp_path / "key.json"
    verdict_map = {"d1": True, "d2": False, "t1": True}
    for row in sheet:
        row["annotator_verdict"] = verdict_map[row["example_id"]]
    sheet_path.write_text(json.dumps(sheet), encoding="utf-8")
    key_path.write_text(json.dumps(key), encoding="utf-8")

    scored = judge_audit.score_answer_audit_sheet(sheet_path, key_path)
    jva = scored["judge_vs_annotator"]
    assert jva["total"] == 3
    assert jva["sensitivity"] == 0.5
    assert jva["specificity"] == 1.0
    assert jva["confusion_matrix"] == {
        "tp": 1,
        "fp": 0,
        "fn": 1,
        "tn": 1,
    }
    fva = scored["fact_matcher_vs_annotator"]
    assert fva["total"] == 2
    assert fva["sensitivity"] == 0.5
    base = scored["always_pass_baseline"]
    assert base["sensitivity"] == 1.0
    assert base["specificity"] == 0.0
    assert base["agree"] == 2


def test_committed_answer_audit_sheet_has_40_rows_and_zero_key_fields() -> None:
    from collections import Counter

    sheet_path = Path("evals/probes/answer_audit_sheet_human.json")
    key_path = Path("evals/probes/answer_audit_sheet_human_key.json")
    assert sheet_path.exists()
    assert key_path.exists()
    sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert len(sheet) == 40
    assert len(key) == 40
    assert Counter(r["split"] for r in sheet) == {"dev": 29, "test": 11}
    allowed_fields = {
        "audit_id",
        "example_id",
        "split",
        "question",
        "reference_answer",
        "retrieved_contexts",
        "answer",
        "annotator_verdict",
    }
    for row in sheet:
        assert set(row.keys()) == allowed_fields
        assert row["annotator_verdict"] is None
    assert {r["audit_id"] for r in sheet} == {k["audit_id"] for k in key}


def test_score_stratified_claim_sheet_reports_two_stratum_rates_not_overall_accuracy(
    tmp_path: Path,
) -> None:
    sheet_path = tmp_path / "sheet40.json"
    key_path = tmp_path / "sheet40_key.json"
    sheet_rows = [
        {"audit_id": "c1", "claim_type": "api_parameter", "annotator_verdict": True},
        {"audit_id": "c2", "claim_type": "api_parameter", "annotator_verdict": False},
        {"audit_id": "c3", "claim_type": "behavioral", "annotator_verdict": False},
        {"audit_id": "c4", "claim_type": "behavioral", "annotator_verdict": False},
        {"audit_id": "c5", "claim_type": "behavioral", "annotator_verdict": True},
    ]
    key_rows = [
        {"audit_id": "c1", "judge_verdict": True},
        {"audit_id": "c2", "judge_verdict": True},
        {"audit_id": "c3", "judge_verdict": False},
        {"audit_id": "c4", "judge_verdict": False},
        {"audit_id": "c5", "judge_verdict": False},
    ]
    sheet_path.write_text(json.dumps(sheet_rows), encoding="utf-8")
    key_path.write_text(json.dumps(key_rows), encoding="utf-8")

    res = judge_audit.score_stratified_claim_audit_sheet(sheet_path, key_path)
    assert "overall_accuracy" not in res
    assert "percent_agreement" not in res
    assert res["n_labeled"] == 5
    # Supported stratum (c1=T, c2=F -> 1/2 = 0.5)
    assert res["supported_stratum"] == {"agree": 1, "total": 2, "rate": 0.5}
    # Unsupported stratum (c3=F, c4=F, c5=T -> 2/3 = 0.6667)
    assert res["unsupported_stratum"] == {"agree": 2, "total": 3, "rate": 0.6667}
