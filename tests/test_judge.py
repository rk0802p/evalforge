"""Tests for calibrated AnswerJudgeEvaluator, schema order, quote verification, and pricing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from app.config import MODEL_PRICING, estimate_cost_usd
from app.llm import LLMResponse, OpenAIClient
from app.rag import RAGResult
from app.vector_store import DocumentChunk, RetrievedChunk
from evals.datasets import load_dataset
from evals.schema import (
    Category,
    Difficulty,
    EvalExample,
    FactSpec,
    RefusalSubtype,
    ScoreMode,
    Split,
)


def _make_example(
    eid: str = "ex-judge-1",
    *,
    score_mode: ScoreMode = ScoreMode.JUDGE_ONLY,
    must_refuse: bool = False,
    reference_answer: str = (
        "Declare /users/me before /users/{user_id} because routes match in order."
    ),
    required_facts: list[str | FactSpec] | None = None,
) -> EvalExample:
    facts: list[str | FactSpec] = (
        ["order"] if required_facts is None and not must_refuse else (required_facts or [])
    )
    return EvalExample(
        id=eid,
        question="Why does route declaration order matter for /users/me and /users/{user_id}?",
        reference_answer=reference_answer,
        expected_behavior="Explain that /users/me must come before /users/{user_id}.",
        required_facts=facts,
        gold_section_ids=[] if must_refuse else ["tutorial/path-params.md#order-matters"],
        category=Category.UNANSWERABLE if must_refuse else Category.ADVERSARIAL,
        difficulty=Difficulty.MEDIUM,
        must_refuse=must_refuse,
        refusal_subtype=RefusalSubtype.OUT_OF_SCOPE if must_refuse else None,
        score_mode=score_mode,
        split=Split.DEV,
        docs_commit="0124309edd2a59c8413716739e267c4f4e6e2d14",
        created_by="test",
        dataset_version="1.1.1",
    )


def _make_result(answer: str, *, refused: bool = False) -> RAGResult:
    chunk = DocumentChunk(
        chunk_id="c1",
        text="Order matters in path operations.",
        source="tutorial/path-params.md",
        section_ids=["tutorial/path-params.md#order-matters"],
    )
    return RAGResult(
        query="q",
        answer=answer,
        refused=refused,
        cited_section_ids=["tutorial/path-params.md#order-matters"] if not refused else [],
        schema_valid=True,
        retrieved_chunks=[RetrievedChunk(chunk=chunk, score=0.9)],
        config_hash="0123456789ab",
        latency_ms=10.0,
    )


def test_judge_models_in_model_pricing() -> None:
    for model_id in (
        "models/gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "mistralai/mistral-large-4-1t-a52b",
    ):
        assert model_id in MODEL_PRICING
        cost = estimate_cost_usd(model_id, input_tokens=10_000, output_tokens=2_000)
        assert cost > 0.0


def test_answer_judge_schema_has_reasoning_before_score() -> None:
    from evals.judge import ANSWER_JUDGE_RESPONSE_FORMAT, PINNED_JUDGE_MODEL, PINNED_JUDGE_PROVIDER

    assert PINNED_JUDGE_PROVIDER == "gemini"
    assert PINNED_JUDGE_MODEL == "models/gemini-3.1-flash-lite"

    schema = ANSWER_JUDGE_RESPONSE_FORMAT["json_schema"]["schema"]
    prop_keys = list(schema["properties"].keys())
    req_keys = list(schema["required"])
    assert prop_keys.index("reasoning") < prop_keys.index("score")
    assert req_keys.index("reasoning") < req_keys.index("score")
    assert "evidence_quote" in prop_keys
    assert "evidence_quote" in req_keys
    assert schema["additionalProperties"] is False


def test_answer_judge_evaluator_routing_quote_verification_and_cost() -> None:
    from evals.judge import AnswerJudgeEvaluator

    captured_prompts: list[str] = []

    class StubJudge:
        def __init__(self, responses: list[LLMResponse]) -> None:
            self._responses = list(responses)

        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            del system, temperature
            captured_prompts.append(prompt)
            return self._responses.pop(0)

    # 1. Valid pass with verbatim evidence quote -> passed=True + cost recorded
    stub = StubJudge(
        [
            LLMResponse(
                content=json.dumps(
                    {
                        "reasoning": (
                            "Matches reference direction (/users/me before /users/{user_id})."
                        ),
                        "evidence_quote": "/users/me must be declared before /users/{user_id}",
                        "score": True,
                    }
                ),
                model="models/gemini-3.1-flash-lite",
                provider="gemini",
                input_tokens=400,
                output_tokens=60,
            ),
            # 2. Claimed score=True but fabricated quote -> downgraded to False
            LLMResponse(
                content=json.dumps(
                    {
                        "reasoning": "Claimed correct.",
                        "evidence_quote": "completely fabricated quote not in candidate",
                        "score": True,
                    }
                ),
                model="models/gemini-3.1-flash-lite",
                provider="gemini",
                input_tokens=300,
                output_tokens=50,
            ),
        ]
    )
    evaluator = AnswerJudgeEvaluator(
        judge_client=stub,
        judge_model="models/gemini-3.1-flash-lite",
        judge_provider="gemini",
    )

    # Skips must_refuse and score_mode=facts when score_all_answerable=False
    assert evaluator.evaluate(_make_example(must_refuse=True), _make_result("no")).status == "na"
    assert (
        evaluator.evaluate(
            _make_example(score_mode=ScoreMode.FACTS), _make_result("ordered")
        ).status
        == "na"
    )
    assert len(captured_prompts) == 0

    good_ans = "Declare /users/me must be declared before /users/{user_id}."
    s_pass = evaluator.evaluate(
        _make_example(score_mode=ScoreMode.JUDGE_ONLY), _make_result(good_ans)
    )
    assert s_pass.status == "scored"
    assert s_pass.passed is True
    assert s_pass.score == 1.0
    assert s_pass.metadata["downgraded"] is False
    assert s_pass.metadata["input_tokens"] == 400
    assert s_pass.metadata["output_tokens"] == 60
    assert s_pass.metadata["estimated_cost_usd"] > 0.0

    s_downgrade = evaluator.evaluate(
        _make_example(score_mode=ScoreMode.FACTS_PLUS_JUDGE),
        _make_result("Declare /users/{user_id} before /users/me."),
    )
    assert s_downgrade.status == "scored"
    assert s_downgrade.passed is False
    assert s_downgrade.score == 0.0
    assert s_downgrade.metadata["claimed_score"] is True
    assert s_downgrade.metadata["downgraded"] is True


def test_answer_judge_forwards_structured_response_format_to_openai_client() -> None:
    from evals.judge import ANSWER_JUDGE_RESPONSE_FORMAT, AnswerJudgeEvaluator

    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "reasoning": "Accurate.",
                                    "evidence_quote": "/users/me before /users/{user_id}",
                                    "score": True,
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            },
        )

    client = OpenAIClient(
        model="models/gemini-3.1-flash-lite",
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    ev = AnswerJudgeEvaluator(
        judge_client=client,
        judge_model="models/gemini-3.1-flash-lite",
        judge_provider="gemini",
    )
    score = ev.evaluate(
        _make_example(),
        _make_result("Always declare /users/me before /users/{user_id}."),
    )
    assert score.passed is True
    assert seen_bodies[0]["response_format"] == ANSWER_JUDGE_RESPONSE_FORMAT


def test_run_judge_controls_checks_both_sensitivity_and_specificity() -> None:
    from evals.judge import AnswerJudgeEvaluator, run_judge_controls

    dev_examples = load_dataset(Path("evals/datasets/fastapi_qa_dev.jsonl"))
    neg_raw = json.loads(Path("tests/negative_controls.json").read_text(encoding="utf-8"))
    by_id = {ex.id: ex for ex in dev_examples}

    class ControlStubJudge:
        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            del system, temperature
            # Extract candidate answer block to quote verbatim when positive control
            cand_marker = "Candidate answer:\n"
            cand = prompt.split(cand_marker, 1)[1].strip()
            pos_ids = ("fastapi-07", "fastapi-29", "fastapi-30", "fastapi-32")
            is_pos = any(cand == by_id[nid].reference_answer for nid in pos_ids)
            quote = cand[:40] if is_pos else ""
            return LLMResponse(
                content=json.dumps(
                    {
                        "reasoning": "Matches reference." if is_pos else "Reversed/wrong premise.",
                        "evidence_quote": quote,
                        "score": is_pos,
                    }
                ),
                model="models/gemini-3.1-flash-lite",
                provider="gemini",
                input_tokens=200,
                output_tokens=40,
            )

    evaluator = AnswerJudgeEvaluator(
        judge_client=ControlStubJudge(),
        judge_model="models/gemini-3.1-flash-lite",
        judge_provider="gemini",
    )
    report = run_judge_controls(evaluator=evaluator, dev_examples=dev_examples)
    assert report.specificity_total == len(neg_raw) == 5
    assert report.specificity_rejected == 5
    assert report.specificity == 1.0
    assert report.sensitivity_total == 4
    assert report.sensitivity_accepted == 4
    assert report.sensitivity == 1.0
    assert report.total_input_tokens == 9 * 200
    assert report.total_output_tokens == 9 * 40
    assert report.judge_cost_usd > 0.0


def test_rescore_report_with_judge_reads_cached_answers_and_computes_cost(tmp_path: Path) -> None:
    from evals.judge import rescore_report_with_judge

    ds_path = tmp_path / "dev.jsonl"
    ex1 = _make_example("ex-facts", score_mode=ScoreMode.FACTS, required_facts=["422"])
    ex2 = _make_example("ex-judge", score_mode=ScoreMode.JUDGE_ONLY, required_facts=["order"])
    ex3 = _make_example("ex-ref", must_refuse=True)
    ds_path.write_text(
        "\n".join(ex.model_dump_json() for ex in (ex1, ex2, ex3)) + "\n",
        encoding="utf-8",
    )

    rep_path = tmp_path / "old_report.json"
    rep_path.write_text(
        json.dumps(
            {
                "run_hash": "a04fa68fdb58",
                "config_hash": "d08e225992fb",
                "results": [
                    {
                        "example_id": "ex-facts",
                        "answer": "FastAPI returns 422.",
                        "refused": False,
                        "cited_section_ids": ["tutorial/path-params.md#order-matters"],
                        "retrieved_contexts": ["FastAPI returns 422."],
                    },
                    {
                        "example_id": "ex-judge",
                        "answer": "Declare /users/me before /users/{user_id}.",
                        "refused": False,
                        "cited_section_ids": ["tutorial/path-params.md#order-matters"],
                        "retrieved_contexts": ["Declare /users/me before /users/{user_id}."],
                    },
                    {
                        "example_id": "ex-ref",
                        "answer": "I don't know.",
                        "refused": True,
                        "cited_section_ids": [],
                        "retrieved_contexts": [],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    class _StubJudge:
        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            del prompt, system, temperature
            return LLMResponse(
                content=json.dumps(
                    {
                        "reasoning": "Correct route ordering.",
                        "evidence_quote": "Declare /users/me before /users/{user_id}.",
                        "score": True,
                    }
                ),
                model="models/gemini-3.1-flash-lite",
                provider="gemini",
                input_tokens=250,
                output_tokens=45,
            )

    res = rescore_report_with_judge(
        report_path=rep_path,
        dataset_path=ds_path,
        judge_client=_StubJudge(),
        judge_provider="gemini",
        judge_model="models/gemini-3.1-flash-lite",
    )
    assert res["source_run_hash"] == "a04fa68fdb58"
    assert res["answer_passed_count"] == 2
    assert res["answer_eligible_count"] == 2
    assert res["answer_passed_rate"] == 1.0
    assert res["facts_mode_passed"] == 1
    assert res["facts_mode_total"] == 1
    assert res["judge_cost_usd"] > 0.0


def test_compute_noise_floor_summary_mean_sd_flips_and_hash_consistency(tmp_path: Path) -> None:
    from evals.runner import compute_noise_floor_summary

    paths: list[Path] = []
    # 3 runs over 2 answerable items + 1 must_refuse:
    # item A passes [T, F, T] (flaky), item B passes [T, T, T] (stable)
    run_specs = [
        [True, True],
        [False, True],
        [True, True],
    ]
    for i, (a_ok, b_ok) in enumerate(run_specs):
        p = tmp_path / f"run_{i}.json"
        p.write_text(
            json.dumps(
                {
                    "config_hash": "d08e225992fb",
                    "run_hash": "f200117168a5",
                    "summary": {
                        "answer_passed_count": float(int(a_ok) + int(b_ok)),
                        "answer_eligible_count": 2.0,
                        "answer_passed_rate": (int(a_ok) + int(b_ok)) / 2.0,
                        "faithfulness": 0.9,
                        "total_cost_with_judge_usd": 0.01,
                    },
                    "results": [
                        {"example_id": "ex-a", "answer": f"ans-{i}", "answer_passed": a_ok},
                        {"example_id": "ex-b", "answer": "stable", "answer_passed": b_ok},
                        {"example_id": "ex-ref", "answer": "I don't know.", "answer_passed": None},
                    ],
                }
            ),
            encoding="utf-8",
        )
        paths.append(p)

    nf = compute_noise_floor_summary(paths)
    assert nf["n_runs"] == 3
    assert nf["config_hash_identical"] is True
    assert nf["run_hash_identical"] is True
    assert nf["config_hashes"] == ["d08e225992fb"]
    assert nf["answer_passed_rate_mean"] == 0.8333
    assert nf["answer_passed_rate_sd"] > 0.0
    assert nf["flaky_count"] == 1
    assert nf["flaky_ids"] == ["ex-a"]
    assert nf["per_example_flips"]["ex-a"]["pass_count"] == 2
    assert nf["per_example_flips"]["ex-a"]["fail_count"] == 1
    assert nf["exact_text_stability_count"] == 2


def test_measure_judge_variance_reports_agreement_and_flips(tmp_path: Path) -> None:
    from evals.judge import measure_judge_variance

    ds_path = tmp_path / "dev.jsonl"
    ex1 = _make_example("ex-j1", score_mode=ScoreMode.JUDGE_ONLY, required_facts=["order"])
    ex2 = _make_example("ex-j2", score_mode=ScoreMode.FACTS_PLUS_JUDGE, required_facts=["order"])
    ds_path.write_text(
        ex1.model_dump_json() + "\n" + ex2.model_dump_json() + "\n",
        encoding="utf-8",
    )

    rep_path = tmp_path / "cached.json"
    rep_path.write_text(
        json.dumps(
            {
                "run_hash": "f200117168a5",
                "config_hash": "d08e225992fb",
                "results": [
                    {
                        "example_id": "ex-j1",
                        "answer": "Declare /users/me before /users/{user_id}.",
                        "refused": False,
                        "cited_section_ids": ["tutorial/path-params.md#order-matters"],
                        "retrieved_contexts": ["Order matters."],
                    },
                    {
                        "example_id": "ex-j2",
                        "answer": "Declare /users/me before /users/{user_id}.",
                        "refused": False,
                        "cited_section_ids": ["tutorial/path-params.md#order-matters"],
                        "retrieved_contexts": ["Order matters."],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    class _FlippingJudge:
        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            del prompt, system, temperature
            self.calls += 1
            # ex-j1 (odd calls 1,3,5): [T, T, T]; ex-j2 (even calls 2,4,6): [T, F, T]
            score = bool(self.calls % 2 == 1 or self.calls != 4)
            quote = "Declare /users/me before /users/{user_id}." if score else ""
            return LLMResponse(
                content=json.dumps(
                    {
                        "reasoning": "Checked order.",
                        "evidence_quote": quote,
                        "score": score,
                    }
                ),
                model="models/gemini-3.1-flash-lite",
                provider="gemini",
                input_tokens=100,
                output_tokens=20,
            )

    res = measure_judge_variance(
        report_path=rep_path,
        dataset_path=ds_path,
        n_repeats=3,
        judge_client=_FlippingJudge(),
        judge_provider="gemini",
        judge_model="models/gemini-3.1-flash-lite",
    )
    assert res["n_repeats"] == 3
    assert res["judge_scored_examples"] == 2
    assert res["unanimous_count"] == 1
    assert res["unanimous_rate"] == 0.5
    assert res["flaky_ids"] == ["ex-j2"]
    assert res["per_example"]["ex-j1"]["verdicts"] == [True, True, True]
    assert res["per_example"]["ex-j1"]["unanimous"] is True
    assert res["per_example"]["ex-j2"]["verdicts"] == [True, False, True]
    assert res["per_example"]["ex-j2"]["unanimous"] is False
    assert res["total_judge_cost_usd"] > 0.0
