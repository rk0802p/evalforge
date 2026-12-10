"""Tests for evals/audit.py and evals/judge_audit.py blind export/scoring."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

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
