"""Tests for audit kappa, retrieval math, validate gates, LF hashing, and Spearman."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from app.corpus import CorpusSection
from evals.judge_audit import cohen_kappa, compute_claim_audit_agreement
from evals.retrieval_eval import compute_retrieval_metrics_for_example
from evals.schema import Category, Difficulty, EvalExample, FactSpec, RefusalSubtype, Split
from evals.split import _validate_primary_disjoint
from evals.validate import (
    check_discrimination_lint,
    check_grounding,
    check_reference_self_pass,
    grep_refusal_terms,
)


def _make_example(
    eid: str = "ex-1",
    *,
    question: str = "How does FastAPI validate query parameters?",
    reference_answer: str = "Use Query(min_length=3) for query validation.",
    required_facts: list[str | FactSpec] | None = None,
    gold_section_ids: list[str] | None = None,
    must_refuse: bool = False,
    split: Split = Split.DEV,
    lint_waivers: dict[str, str] | None = None,
) -> EvalExample:
    return EvalExample(
        id=eid,
        question=question,
        reference_answer=reference_answer,
        expected_behavior="Explain query validation.",
        required_facts=(
            [FactSpec(canonical="Query", case_sensitive=True, word_boundary=True)]
            if required_facts is None and not must_refuse
            else (required_facts or [])
        ),
        gold_section_ids=(
            ["tutorial/query-params.md#validations"]
            if gold_section_ids is None and not must_refuse
            else (gold_section_ids or [])
        ),
        category=Category.UNANSWERABLE if must_refuse else Category.FACTUAL_LOOKUP,
        difficulty=Difficulty.EASY,
        must_refuse=must_refuse,
        refusal_subtype=RefusalSubtype.OUT_OF_SCOPE if must_refuse else None,
        split=split,
        docs_commit="0124309edd2a59c8413716739e267c4f4e6e2d14",
        created_by="test",
        dataset_version="1.1.1",
        lint_waivers=lint_waivers or {},
    )


def test_cohen_kappa_and_confusion_matrix_vs_sklearn() -> None:
    mixed_pairs = [(True, True), (True, True), (True, False), (False, False)]
    po, kappa = cohen_kappa(mixed_pairs)
    assert po == 0.75
    assert kappa == 0.5

    asym_pairs = [
        (True, True),
        (True, False),
        (True, False),
        (False, True),
        (False, False),
        (False, False),
    ]
    po_a, kappa_a = cohen_kappa(asym_pairs)
    assert po_a == 0.5
    assert kappa_a == 0.0

    # Degenerate inputs
    assert cohen_kappa([]) == (0.0, 0.0)
    assert cohen_kappa([(True, True), (True, True)]) == (1.0, 1.0)
    assert cohen_kappa([(False, False), (False, False)]) == (1.0, 1.0)
    assert cohen_kappa([(True, False), (False, True)]) == (0.0, -1.0)

    # Confusion matrix via compute_claim_audit_agreement
    labels = [
        {
            "audit_id": f"id-{i}",
            "claim": f"c{i}",
            "evidence_quote": "q",
            "judge_verdict": j,
            "annotator_verdict": h,
        }
        for i, (j, h) in enumerate(asym_pairs)
    ]
    summary = compute_claim_audit_agreement(labels)
    jvh = summary["judge_vs_human"]
    assert jvh["confusion_matrix"] == {
        "both_supported": 1,
        "judge_supported_human_unsupported": 2,
        "judge_unsupported_human_supported": 1,
        "both_unsupported": 2,
    }
    assert jvh["cohen_kappa"] == 0.0

    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.metrics import cohen_kappa_score

        for pairs, expected in [
            (mixed_pairs, kappa),
            (asym_pairs, kappa_a),
            ([(True, False), (False, True)], -1.0),
        ]:
            sk_k = round(float(cohen_kappa_score([a for a, _ in pairs], [b for _, b in pairs])), 4)
            assert expected == sk_k


def test_retrieval_metrics_hand_computed() -> None:
    ranked = ["s_miss1", "s_gold2", "s_miss2", "s_gold1", "s_miss3"]
    gold = ["s_gold1", "s_gold2"]

    m5 = compute_retrieval_metrics_for_example(ranked, gold, k=5)
    expected_dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert m5["recall"] == 1.0
    assert m5["all_gold_hit"] == 1.0
    assert m5["precision"] == 0.4
    assert m5["mrr"] == 0.5
    assert abs(m5["ndcg"] - expected_dcg / expected_idcg) < 1e-9

    m1 = compute_retrieval_metrics_for_example(ranked, gold, k=1)
    assert m1 == {"recall": 0.0, "all_gold_hit": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0}

    m3 = compute_retrieval_metrics_for_example(ranked, gold, k=3)
    assert m3["recall"] == 0.5
    assert m3["all_gold_hit"] == 0.0
    assert abs(m3["precision"] - (1.0 / 3.0)) < 1e-9
    assert m3["mrr"] == 0.5


def test_validate_gates_fail_on_bad_fixtures() -> None:
    sections = {
        sid: CorpusSection(section_id=sid, path=sid.split("#")[0], heading="h", text=txt)
        for sid, txt in {
            "tutorial/query-params.md#validations": "Use Query(min_length=3) for query validation.",
            "tutorial/other1.md#s1": "common_term appears here.",
            "tutorial/other2.md#s2": "common_term appears here too.",
            "tutorial/other3.md#s3": "common_term appears everywhere.",
        }.items()
    }
    bad_grounding = _make_example(
        gold_section_ids=["tutorial/other1.md#s1"],
        required_facts=[FactSpec(canonical="UnseenSymbol", case_sensitive=True)],
        reference_answer="Use UnseenSymbol.",
    )
    assert len(check_grounding([bad_grounding], sections)) == 1

    bad_self_pass = _make_example(
        required_facts=[FactSpec(canonical="MissingFact", case_sensitive=True)],
        reference_answer="Use Query only.",
    )
    assert len(check_reference_self_pass([bad_self_pass])) == 1

    bad_echo_q = _make_example(
        question="How does FastAPI validate Query parameters?",
        required_facts=[FactSpec(canonical="Query")],
    )
    w_echo, _ = check_discrimination_lint([bad_echo_q], sections)
    assert any("in_question" in w for w in w_echo)

    bad_common_short = _make_example(
        required_facts=[FactSpec(canonical="for")],
        reference_answer="Use it for validation.",
    )
    w_short, _ = check_discrimination_lint([bad_common_short], sections)
    assert any("common_short_word" in w for w in w_short)

    bad_freq = _make_example(
        required_facts=[FactSpec(canonical="common_term")],
        reference_answer="Use common_term.",
    )
    w_freq, _ = check_discrimination_lint([bad_freq], sections)
    assert any(">25%_corpus" in w for w in w_freq)

    # Disjoint primary pages gate
    dev_ex = _make_example(
        "dev-1", split=Split.DEV, gold_section_ids=["tutorial/query-params.md#a"]
    )
    test_ex = _make_example(
        "test-1", split=Split.TEST, gold_section_ids=["tutorial/query-params.md#b"]
    )
    with pytest.raises(RuntimeError, match="leakage"):
        _validate_primary_disjoint([dev_ex], [test_ex])

    # Refusal grep
    ref_ex = _make_example(
        "ref-1",
        must_refuse=True,
        question="Does FastAPI support common_term?",
        reference_answer="I don't know based on the provided context.",
    )
    hits = grep_refusal_terms([ref_ex], sections)
    assert "ref-1" in hits


def test_manifest_hash_identical_for_crlf_and_lf(tmp_path: Path) -> None:
    from evals.freeze import freeze_manifest

    dev_lf = tmp_path / "dev_lf.jsonl"
    test_lf = tmp_path / "test_lf.jsonl"
    man_lf = tmp_path / "manifest_lf.json"
    chg = tmp_path / "CHANGELOG.md"
    chg.write_text("## 1.1.1\n- test\n", encoding="utf-8", newline="\n")

    dev_bytes_lf = b'{"id": "1", "q": "a"}\n{"id": "2", "q": "b"}\n'
    test_bytes_lf = b'{"id": "3", "q": "c"}\n'
    dev_lf.write_bytes(dev_bytes_lf)
    test_lf.write_bytes(test_bytes_lf)
    res_lf = freeze_manifest(
        "1.1.1", "abc", dev_path=dev_lf, test_path=test_lf, manifest_path=man_lf, changelog_path=chg
    )

    dev_crlf = tmp_path / "dev_crlf.jsonl"
    test_crlf = tmp_path / "test_crlf.jsonl"
    man_crlf = tmp_path / "manifest_crlf.json"
    dev_crlf.write_bytes(dev_bytes_lf.replace(b"\n", b"\r\n"))
    test_crlf.write_bytes(test_bytes_lf.replace(b"\n", b"\r\n"))
    res_crlf = freeze_manifest(
        "1.1.1",
        "abc",
        dev_path=dev_crlf,
        test_path=test_crlf,
        manifest_path=man_crlf,
        changelog_path=chg,
    )
    assert res_lf["files"] == res_crlf["files"]


def test_spearman_non_tied_hand_checked() -> None:
    from evals.faithfulness import compute_spearman_non_tied

    ours = [1.0, 1.0, 0.8, 0.6, 0.4]
    ragas = [1.0, 1.0, 0.9, 0.5, 0.7]
    res = compute_spearman_non_tied(ours, ragas)
    assert res["n_non_tied"] == 3
    assert abs(float(res["rho"]) - 0.5) < 1e-4


def test_runner_lf_normalizes_crlf_before_run_hash(tmp_path: Path) -> None:
    from app.chunker import chunk_text
    from app.config import EvalConfig
    from app.llm import LLMResponse
    from app.rag import RAGPipeline
    from app.vector_store import FAISSVectorStore
    from evals.runner import run_evaluation

    class StubClient:
        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            return LLMResponse(content="422", model="stub-model", provider="stub")

    cfg = EvalConfig(model="stub-model", prompt_version="v1", retriever_k=1)
    store = FAISSVectorStore()
    store.add(chunk_text("422 error", source="doc.md"))
    pipeline = RAGPipeline(config=cfg, vector_store=store, llm_client=StubClient())
    examples = [_make_example()]

    prompt_lf = b"Context:\n{context}\nQuestion:\n{query}\n"
    prompt_crlf = prompt_lf.replace(b"\n", b"\r\n")
    ds_lf = b'{"id": "ex-1"}\n'
    ds_crlf = ds_lf.replace(b"\n", b"\r\n")

    rep_lf, _ = run_evaluation(
        config=cfg,
        examples=examples,
        pipeline=pipeline,
        evaluators=[],
        dataset_path="dev.jsonl",
        prompt_bytes=prompt_lf,
        dataset_bytes=ds_lf,
        experiments_dir=tmp_path / "lf",
    )
    rep_crlf, _ = run_evaluation(
        config=cfg,
        examples=examples,
        pipeline=pipeline,
        evaluators=[],
        dataset_path="dev.jsonl",
        prompt_bytes=prompt_crlf,
        dataset_bytes=ds_crlf,
        experiments_dir=tmp_path / "crlf",
    )
    assert rep_lf.run_hash == rep_crlf.run_hash
    assert rep_lf.prompt_hash == rep_crlf.prompt_hash


def test_review_default_datasets_exclude_retired_draft() -> None:
    from evals.review import DEFAULT_DATASET_PATHS

    names = [p.name for p in DEFAULT_DATASET_PATHS]
    assert "fastapi_qa_draft_34.jsonl" not in names
    assert "fastapi_qa_dev.jsonl" in names
    assert "fastapi_qa_test.jsonl" in names
