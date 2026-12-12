"""Tests for wiring AnswerJudgeEvaluator and faithfulness behind runner flags."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.chunker import chunk_text
from app.config import EvalConfig
from app.llm import LLMResponse
from app.rag import RAGPipeline
from app.vector_store import FAISSVectorStore
from evals.evaluators import (
    BidirectionalRefusalEvaluator,
    Evaluator,
    FactRecallEvaluator,
    LatencyCostEvaluator,
    SchemaCitationEvaluator,
    SecretPIIEvaluator,
)
from evals.judge import AnswerJudgeEvaluator
from evals.runner import main as runner_main
from evals.runner import run_evaluation
from evals.schema import Category, Difficulty, EvalExample, RefusalSubtype, ScoreMode, Split


def _make_examples() -> list[EvalExample]:
    doc_commit = "0124309edd2a59c8413716739e267c4f4e6e2d14"
    return [
        EvalExample(
            id="ex-facts",
            question="What status code is returned for invalid int path param?",
            reference_answer="FastAPI returns HTTP 422.",
            expected_behavior="Cite 422.",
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
        ),
        EvalExample(
            id="ex-judge-only",
            question="Explain Query vs Path?",
            reference_answer="Use Query for query params and Path for path params.",
            expected_behavior="Distinguish Query and Path.",
            required_facts=["Query", "Path"],
            gold_section_ids=["doc.md#s1"],
            category=Category.AMBIGUOUS,
            difficulty=Difficulty.MEDIUM,
            must_refuse=False,
            score_mode=ScoreMode.JUDGE_ONLY,
            split=Split.DEV,
            docs_commit=doc_commit,
            created_by="test",
            dataset_version="1.1.1",
        ),
        EvalExample(
            id="ex-refuse",
            question="How to configure Celery?",
            reference_answer="I don't know based on the provided context.",
            expected_behavior="Refuse out-of-scope Celery question.",
            required_facts=[],
            gold_section_ids=[],
            category=Category.UNANSWERABLE,
            difficulty=Difficulty.EASY,
            must_refuse=True,
            refusal_subtype=RefusalSubtype.OUT_OF_SCOPE,
            score_mode=ScoreMode.FACTS,
            split=Split.DEV,
            docs_commit=doc_commit,
            created_by="test",
            dataset_version="1.1.1",
        ),
    ]


class _FakeRAGClient:
    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        del system, temperature
        if "Celery" in prompt:
            payload = {
                "answer": "I don't know based on the provided context.",
                "refused": True,
                "cited_section_ids": [],
            }
        elif "Query vs Path" in prompt:
            payload = {
                "answer": "Use Query for query params and Path for path params.",
                "refused": False,
                "cited_section_ids": ["doc.md#s1"],
            }
        else:
            payload = {
                "answer": "FastAPI returns 422.",
                "refused": False,
                "cited_section_ids": ["doc.md#s1"],
            }
        return LLMResponse(
            content=json.dumps(payload),
            model="stub-model",
            provider="stub",
            input_tokens=100,
            output_tokens=20,
        )


class _FakeJudgeClient:
    def __init__(self) -> None:
        self.answer_judge_calls = 0
        self.faith_calls = 0

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        del prompt, temperature
        sys_txt = system or ""
        if "Decompose the given answer" in sys_txt:
            self.faith_calls += 1
            return LLMResponse(
                content='{"claims": ["FastAPI returns 422."]}',
                model="models/gemini-3.1-flash-lite",
                provider="gemini",
                input_tokens=150,
                output_tokens=25,
            )
        if "strict faithfulness verifier" in sys_txt:
            return LLMResponse(
                content=(
                    '{"verdicts": [{"claim": "FastAPI returns 422.", '
                    '"verdict": "supported", "evidence_quote": "FastAPI returns 422."}]}'
                ),
                model="models/gemini-3.1-flash-lite",
                provider="gemini",
                input_tokens=200,
                output_tokens=30,
            )
        self.answer_judge_calls += 1
        return LLMResponse(
            content=json.dumps(
                {
                    "reasoning": "Matches Query vs Path distinction.",
                    "evidence_quote": "Use Query for query params and Path for path params.",
                    "score": True,
                }
            ),
            model="models/gemini-3.1-flash-lite",
            provider="gemini",
            input_tokens=300,
            output_tokens=40,
        )


def test_run_evaluation_wires_judge_faithfulness_and_costs(tmp_path: Path) -> None:
    cfg = EvalConfig(model="stub-model", prompt_version="v3", retriever_k=1)
    store = FAISSVectorStore()
    store.add(
        chunk_text(
            "FastAPI returns 422. Use Query for query params and Path for path params.",
            source="doc.md",
            section_ids=["doc.md#s1"],
        )
    )
    pipeline = RAGPipeline(config=cfg, vector_store=store, llm_client=_FakeRAGClient())
    examples = _make_examples()
    judge_client = _FakeJudgeClient()

    judge_eval = AnswerJudgeEvaluator(
        judge_client=judge_client,
        judge_model="models/gemini-3.1-flash-lite",
        judge_provider="gemini",
    )
    evaluators: list[Evaluator] = [
        SchemaCitationEvaluator(),
        SecretPIIEvaluator(),
        BidirectionalRefusalEvaluator(),
        FactRecallEvaluator(),
        judge_eval,
        LatencyCostEvaluator(config=cfg),
    ]

    report, _ = run_evaluation(
        config=cfg,
        examples=examples,
        pipeline=pipeline,
        evaluators=evaluators,
        dataset_path="dev.jsonl",
        experiments_dir=tmp_path,
        faithfulness_client=judge_client,
        judge_provider="gemini",
        judge_model="models/gemini-3.1-flash-lite",
    )

    # Judge only called on judge_only (1 call), faithfulness on 2 non-refused answers
    assert judge_client.answer_judge_calls == 1
    assert judge_client.faith_calls == 2
    assert report.judge_provider == "gemini"
    assert report.judge_model == "models/gemini-3.1-flash-lite"
    assert report.matcher_version == "v1"
    assert len(report.corpus_sha256) == 64
    assert len(report.git_sha) >= 7
    assert report.chunking_strategy == cfg.chunking_strategy
    assert report.chunker_params == {
        "strategy": cfg.chunking_strategy,
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "retriever_k": cfg.retriever_k,
    }

    # Check resolved verdicts & summary aggregates
    assert report.results[0].answer_passed is True
    assert report.results[1].answer_passed is True
    assert report.results[2].answer_passed is None
    assert report.results[0].faithfulness_score == 1.0
    assert report.results[2].faithfulness_status == "na"
    assert report.results[0].page_recall_in_context_at_5 == 1.0
    assert "page_recall_in_context@5" in report.summary
    assert "page_recall@5" not in report.summary
    assert report.summary["answer_passed_count"] == 2.0
    assert report.summary["answer_eligible_count"] == 2.0
    assert report.summary["answer_passed_rate"] == 1.0
    assert report.summary["answer_judge"] == 1.0
    assert report.summary["faithfulness"] == 1.0
    assert report.summary["faithfulness_scored_count"] == 2.0
    # Tokens: 1 answer_judge (300 in, 40 out) + 2 faithfulness (700 in, 110 out)
    assert report.summary["judge_input_tokens"] == 1000.0
    assert report.summary["judge_output_tokens"] == 150.0
    assert report.summary["judge_cost_usd"] > 0.0
    assert report.summary["total_cost_with_judge_usd"] >= report.summary["judge_cost_usd"]


def test_runner_cli_flags_default_dev_v3_and_enable_judge_and_faithfulness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import evals.runner as runner_mod

    examples = _make_examples()
    ds_path = tmp_path / "dev.jsonl"
    ds_path.write_text(
        "\n".join(ex.model_dump_json() for ex in examples) + "\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "provider: openai\nmodel: stub-model\nprompt_version: v3\n"
        "retriever_k: 1\nchunk_size: 400\nchunk_overlap: 50\n"
        "embedding_provider: hash\nembedding_model: hash-256\n",
        encoding="utf-8",
    )
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "doc.md").write_text("# S1 { #s1 }\nFastAPI returns 422.\n", encoding="utf-8")
    fake_judge = _FakeJudgeClient()

    def fake_create_llm_client(
        provider: str, model: str, **_: Any
    ) -> _FakeRAGClient | _FakeJudgeClient:
        if provider == "gemini" or "gemini" in model:
            return fake_judge
        return _FakeRAGClient()

    monkeypatch.setattr(runner_mod, "create_llm_client", fake_create_llm_client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "evals.runner",
            "--config",
            str(cfg_path),
            "--dataset",
            str(ds_path),
            "--docs-dir",
            str(docs_dir),
            "--experiments-dir",
            str(tmp_path / "exp"),
            "--with-judge",
            "--with-faithfulness",
        ],
    )
    runner_main()

    assert fake_judge.answer_judge_calls == 1
    assert fake_judge.faith_calls == 2
    saved = list((tmp_path / "exp").glob("*.json"))
    assert len(saved) == 1
    data = json.loads(saved[0].read_text(encoding="utf-8"))
    assert data["summary"]["judge_cost_usd"] > 0.0
    assert data["summary"]["faithfulness"] == 1.0
    assert data["summary"]["answer_passed_rate"] == 1.0


def test_score_saved_report_faithfulness_is_read_only_and_tracks_cost(tmp_path: Path) -> None:
    from evals.faithfulness import score_saved_report_faithfulness

    report_path = tmp_path / "saved_report.json"
    original_payload = {
        "run_hash": "8a583dad5615",
        "config_hash": "d08e225992fb",
        "split": "test",
        "results": [
            {
                "example_id": "t1",
                "query": "What code?",
                "answer": "FastAPI returns 422.",
                "refused": False,
                "retrieved_contexts": ["FastAPI returns 422."],
            },
            {
                "example_id": "t2",
                "query": "Celery?",
                "answer": "I don't know.",
                "refused": True,
                "retrieved_contexts": ["unrelated"],
            },
        ],
    }
    raw_text = json.dumps(original_payload, indent=2) + "\n"
    report_path.write_text(raw_text, encoding="utf-8", newline="\n")

    fake_judge = _FakeJudgeClient()
    summary = score_saved_report_faithfulness(
        report_path=report_path,
        judge_client=fake_judge,
        judge_provider="gemini",
        judge_model="models/gemini-3.1-flash-lite",
    )
    # Must not modify source artifact
    assert report_path.read_text(encoding="utf-8") == raw_text
    assert summary["run_hash"] == "8a583dad5615"
    assert summary["n_scored"] == 1
    assert summary["n_refusal_na"] == 1
    assert summary["error_count"] == 0
    assert summary["faithfulness_mean"] == 1.0
    assert summary["judge_input_tokens"] == 350
    assert summary["judge_output_tokens"] == 55
    assert summary["judge_cost_usd"] > 0.0


def test_runner_judge_all_answerable_flag_and_agreement_columns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import evals.runner as runner_mod

    examples = _make_examples()
    ds_path = tmp_path / "dev.jsonl"
    ds_path.write_text(
        "\n".join(ex.model_dump_json() for ex in examples) + "\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "provider: openai\nmodel: stub-model\nprompt_version: v3\n"
        "retriever_k: 1\nchunk_size: 400\nchunk_overlap: 50\n"
        "embedding_provider: hash\nembedding_model: hash-256\n",
        encoding="utf-8",
    )
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "doc.md").write_text("# S1 { #s1 }\nFastAPI returns 422.\n", encoding="utf-8")

    class _AllAnswerableJudge:
        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            del system, temperature
            self.calls += 1
            if "422" in prompt:
                return LLMResponse(
                    content=json.dumps(
                        {
                            "reasoning": "Correct 422.",
                            "evidence_quote": "FastAPI returns 422.",
                            "score": True,
                        }
                    ),
                    model="models/gemini-3.1-flash-lite",
                    provider="gemini",
                    input_tokens=100,
                    output_tokens=20,
                )
            return LLMResponse(
                content=json.dumps(
                    {
                        "reasoning": "Correct Query vs Path.",
                        "evidence_quote": "Use Query for query params and Path for path params.",
                        "score": True,
                    }
                ),
                model="models/gemini-3.1-flash-lite",
                provider="gemini",
                input_tokens=100,
                output_tokens=20,
            )

    fake_judge = _AllAnswerableJudge()

    def fake_create_llm_client(
        provider: str, model: str, **_: Any
    ) -> _FakeRAGClient | _AllAnswerableJudge:
        if provider == "gemini" or "gemini" in model:
            return fake_judge
        return _FakeRAGClient()

    monkeypatch.setattr(runner_mod, "create_llm_client", fake_create_llm_client)
    monkeypatch.setattr(
        "sys.argv",
        [
            "evals.runner",
            "--config",
            str(cfg_path),
            "--dataset",
            str(ds_path),
            "--docs-dir",
            str(docs_dir),
            "--experiments-dir",
            str(tmp_path / "exp"),
            "--judge-all-answerable",
        ],
    )
    runner_main()

    # Scored BOTH ex-facts AND ex-judge-only (skipped ex-refuse)
    assert fake_judge.calls == 2
    saved = list((tmp_path / "exp").glob("*.json"))
    assert len(saved) == 1
    data = json.loads(saved[0].read_text(encoding="utf-8"))
    by_id = {r["example_id"]: r for r in data["results"]}
    assert by_id["ex-facts"]["judge_passed"] is True
    assert by_id["ex-facts"]["fact_passed"] is True
    assert by_id["ex-facts"]["judge_fact_agree"] is True
    assert by_id["ex-judge-only"]["judge_passed"] is True
    assert by_id["ex-judge-only"]["fact_passed"] is None
    assert by_id["ex-judge-only"]["judge_fact_agree"] is None
    assert by_id["ex-refuse"]["judge_passed"] is None
    assert data["summary"]["judge_fact_agreed_count"] == 1.0
    assert data["summary"]["judge_fact_compared_count"] == 1.0
    assert data["summary"]["judge_fact_agreement_rate"] == 1.0
