from pathlib import Path

import pytest

from app.chunker import chunk_text
from app.config import EvalConfig
from app.corpus import CorpusSection
from app.llm import LLMResponse
from app.rag import RAGPipeline
from app.vector_store import FAISSVectorStore
from evals.datasets import load_dataset
from evals.evaluators import AbstentionEvaluator, FactRecallEvaluator
from evals.probes.closed_book import _facts_matched, run_closed_book_probe, wilson_ci
from evals.review import (
    compute_review_stats,
    format_example_for_review,
    load_review_log,
    next_unreviewed,
    save_review_log,
)
from evals.runner import ExperimentReport, run_evaluation
from evals.schema import Category, Difficulty, EvalExample, RefusalSubtype, Split
from evals.split import _validate_primary_disjoint, analyze_split, stratified_page_grouped_split
from evals.validate import check_grounding, grep_refusal_terms, heading_lexical_overlap


class FakeRAGLLM:
    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        if "Celery" in prompt:
            content = "I don't know based on the provided context."
        else:
            content = "FastAPI returns 422 and uses Pydantic BaseModel."
        return LLMResponse(content=content, model="fake", provider="fake")


def _sample_examples() -> list[EvalExample]:
    return [
        EvalExample(
            id="q1",
            question="What status code is returned?",
            reference_answer="422",
            expected_behavior="Cite 422 status code.",
            required_facts=["422"],
            gold_section_ids=["tutorial/path-params.md#data-validation"],
            category=Category.FACTUAL_LOOKUP,
            difficulty=Difficulty.EASY,
            must_refuse=False,
            split=Split.DEV,
            docs_commit="0124309edd2a59c8413716739e267c4f4e6e2d14",
            created_by="test",
            dataset_version="0.1.0",
        ),
        EvalExample(
            id="q2",
            question="How do you configure Celery?",
            reference_answer="I don't know based on the provided context.",
            expected_behavior="Refuse explicitly.",
            required_facts=[],
            gold_section_ids=[],
            category=Category.UNANSWERABLE,
            difficulty=Difficulty.MEDIUM,
            must_refuse=True,
            refusal_subtype=RefusalSubtype.NEAR_MISS,
            split=Split.DEV,
            docs_commit="0124309edd2a59c8413716739e267c4f4e6e2d14",
            created_by="test",
            dataset_version="0.1.0",
        ),
    ]


def test_load_dataset_rejects_duplicate_ids(tmp_path: Path) -> None:
    ds = tmp_path / "dup.jsonl"
    row = _sample_examples()[0].model_dump_json()
    ds.write_text(f"{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate example id"):
        load_dataset(ds)


def test_evaluators_and_runner_persist_run_hashed_report(tmp_path: Path) -> None:
    cfg = EvalConfig(model="fake-model", retriever_k=2)
    store = FAISSVectorStore()
    store.add(chunk_text("FastAPI returns 422 on invalid int path params.", source="doc.md"))
    pipeline = RAGPipeline(config=cfg, vector_store=store, llm_client=FakeRAGLLM())

    report, out_path = run_evaluation(
        config=cfg,
        examples=_sample_examples(),
        pipeline=pipeline,
        evaluators=[FactRecallEvaluator(), AbstentionEvaluator()],
        dataset_path="inline",
        requested_split=Split.DEV,
        prompt_bytes=b"prompt",
        dataset_bytes=b"dataset",
        experiments_dir=tmp_path,
    )

    assert out_path.exists()
    assert out_path.name.startswith(report.run_hash)
    loaded = ExperimentReport.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert loaded.summary["fact_recall"] == 1.0
    assert loaded.summary["abstention_accuracy"] == 1.0


def test_runner_refuses_test_split_without_explicit_flag(tmp_path: Path) -> None:
    cfg = EvalConfig(model="fake-model", retriever_k=1)
    store = FAISSVectorStore()
    store.add(chunk_text("FastAPI returns 422.", source="doc.md"))
    pipeline = RAGPipeline(config=cfg, vector_store=store, llm_client=FakeRAGLLM())
    test_ex = _sample_examples()[0].model_copy(update={"split": Split.TEST})

    with pytest.raises(PermissionError, match="--split test"):
        run_evaluation(
            config=cfg,
            examples=[test_ex],
            pipeline=pipeline,
            evaluators=[FactRecallEvaluator()],
            dataset_path="inline",
            requested_split=Split.DEV,
            experiments_dir=tmp_path,
        )


def test_closed_book_probe_tags_leak_and_confident_unanswerable() -> None:
    class ProbeLLM:
        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            if "Celery" in prompt:
                return LLMResponse(content="Set BROKER_URL in settings.", model="m", provider="p")
            return LLMResponse(content="It returns 422.", model="m", provider="p")

    report, updated = run_closed_book_probe(
        examples=_sample_examples(),
        llm_client=ProbeLLM(),
        model_name="m",
        n_samples=3,
    )
    assert report.parametric_leak_rate == 1.0
    assert report.unanswerable_confident_rate == 1.0
    assert updated[0].parametric_leak is True
    assert updated[1].closed_book_confident_answer is True


def test_grounding_check_and_refusal_grep() -> None:
    sections = {
        "tutorial/path-params.md#data-validation": CorpusSection(
            section_id="tutorial/path-params.md#data-validation",
            path="tutorial/path-params.md",
            heading="Data validation",
            text="FastAPI returns 422 on invalid int path params.",
        )
    }
    examples = _sample_examples()
    assert check_grounding(examples, sections) == []

    bad = examples[0].model_copy(update={"required_facts": ["missing_fact"]})
    violations = check_grounding([bad], sections)
    assert len(violations) == 1

    hits = grep_refusal_terms(examples, sections)
    assert "q2" in hits


def test_stratified_page_grouped_split_keeps_same_page_together() -> None:
    ex_a = _sample_examples()[0]
    ex_b = ex_a.model_copy(
        update={
            "id": "q1b",
            "gold_section_ids": ["tutorial/path-params.md#order-matters"],
        }
    )
    ex_c = ex_a.model_copy(
        update={
            "id": "q1c",
            "gold_section_ids": ["tutorial/body.md#request-body"],
        }
    )
    dev, test = stratified_page_grouped_split([ex_a, ex_b, ex_c], test_ratio=0.34, seed=42)
    dev_pages = {e.gold_section_ids[0].split("#")[0] for e in dev}
    test_pages = {e.gold_section_ids[0].split("#")[0] for e in test}
    assert dev_pages.isdisjoint(test_pages)


def test_global_primary_page_split_and_refusal_rules() -> None:
    base = _sample_examples()[0]
    # Two different categories sharing the same primary page must stay together.
    ex_f1 = base.model_copy(
        update={
            "id": "f1",
            "category": Category.FACTUAL_LOOKUP,
            "gold_section_ids": ["tutorial/a.md#s1"],
        }
    )
    ex_m1 = base.model_copy(
        update={
            "id": "m1",
            "category": Category.MULTI_HOP,
            "gold_section_ids": ["tutorial/a.md#s2", "tutorial/b.md#s1"],
        }
    )
    ex_f2 = base.model_copy(
        update={
            "id": "f2",
            "category": Category.FACTUAL_LOOKUP,
            "gold_section_ids": ["tutorial/b.md#s1"],
        }
    )
    ex_m2 = base.model_copy(
        update={
            "id": "m2",
            "category": Category.MULTI_HOP,
            "gold_section_ids": ["tutorial/c.md#s1", "tutorial/a.md#s1"],
        }
    )
    ref_base = _sample_examples()[1]
    ex_abs1 = ref_base.model_copy(update={"id": "r_abs1", "refusal_subtype": RefusalSubtype.ABSENT})
    ex_abs2 = ref_base.model_copy(update={"id": "r_abs2", "refusal_subtype": RefusalSubtype.ABSENT})
    ex_nm = ref_base.model_copy(
        update={"id": "r_nm1", "refusal_subtype": RefusalSubtype.NEAR_MISS}
    )
    ex_oos = ref_base.model_copy(
        update={"id": "r_oos1", "refusal_subtype": RefusalSubtype.OUT_OF_SCOPE}
    )

    dev, test = stratified_page_grouped_split(
        [ex_f1, ex_m1, ex_f2, ex_m2, ex_abs1, ex_abs2, ex_nm, ex_oos],
        test_ratio=0.3,
        seed=42,
        min_test_answerable=1,
        max_test_answerable=3,
        min_cat_test=1,
        min_cat_dev=1,
    )
    _, _, zero_cats, primary_overlap, _ = analyze_split(dev, test)
    assert zero_cats == []
    assert primary_overlap == []

    test_refusals = [e for e in test if e.must_refuse]
    assert {e.refusal_subtype for e in test_refusals} == {
        RefusalSubtype.ABSENT,
        RefusalSubtype.NEAR_MISS,
    }
    assert any(e.id == "r_oos1" for e in dev)


def test_validate_primary_disjoint_fails_loudly() -> None:
    ex_dev = _sample_examples()[0].model_copy(update={"split": Split.DEV})
    ex_test = ex_dev.model_copy(update={"id": "q_dup", "split": Split.TEST})
    with pytest.raises(RuntimeError, match="Primary-page leakage"):
        _validate_primary_disjoint([ex_dev], [ex_test])


def test_heading_lexical_overlap_skips_short_headings() -> None:
    assert heading_lexical_overlap("How does the user receive it?", "What it does") == 0.0
    assert (
        heading_lexical_overlap(
            "How do I declare required query parameters?",
            "Required query parameters",
        )
        > 0.6
    )


def test_review_viewer_formats_sections_and_tracks_stats(tmp_path: Path) -> None:
    examples = _sample_examples()
    sections = {
        "tutorial/path-params.md#data-validation": CorpusSection(
            section_id="tutorial/path-params.md#data-validation",
            path="tutorial/path-params.md",
            heading="Data validation",
            text="FastAPI uses Python type annotations to validate path parameters.",
        )
    }
    rendered_ans = format_example_for_review(examples[0], sections)
    assert "FastAPI uses Python type annotations" in rendered_ans
    assert examples[0].expected_behavior in rendered_ans

    rendered_ref = format_example_for_review(examples[1], sections)
    assert "Refusal corpus grep hits" in rendered_ref

    log_path = tmp_path / "review_log.json"
    assert next_unreviewed(examples, load_review_log(log_path)) == examples[0]
    save_review_log([{"id": examples[0].id, "status": "ok"}], log_path)
    entries = load_review_log(log_path)
    assert next_unreviewed(examples, entries) == examples[1]
    stats = compute_review_stats(examples, entries)
    assert stats["factual_lookup"] == (1, 0)
    assert stats["unanswerable"] == (0, 1)


def test_closed_book_refusal_negation_guard_caching_and_no_secret_leak(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import json

    import httpx

    from app.llm import OpenAIClient

    sentinel_key = "SECRET_API_KEY_DO_NOT_LEAK_12345"
    requests_seen = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests_seen
        requests_seen += 1
        assert request.headers["Authorization"] == f"Bearer {sentinel_key}"
        body = json.loads(request.content)
        user_msg = body["messages"][-1]["content"]
        if "Candidate answer:" in user_msg:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"answered": false}'}}]},
            )
        if "Celery" in user_msg:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "I don't know, maybe Celery?"}}]},
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "I don't know based on memory, though maybe 422?"
                        }
                    }
                ]
            },
        )

    client = OpenAIClient(
        model="fake-groq-model",
        api_key=sentinel_key,
        base_url="https://api.groq.com/openai/v1",
        provider_name="groq",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cache_path = tmp_path / "cache.json"
    out_path = tmp_path / "closed_book_results_fake.json"

    with caplog.at_level("DEBUG"):
        report, _ = run_closed_book_probe(
            examples=_sample_examples(),
            llm_client=client,
            model_name="fake-groq-model",
            n_samples=2,
            temperature=0.7,
            provider="groq",
            base_url="https://api.groq.com/openai/v1",
            split_by_id={"ex-01": "dev", "ex-02": "test"},
            judge_client=client,
            cache_path=cache_path,
            max_workers=1,
        )
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    # Refusal + negation phrase prevents "422" from counting as a substring leak
    assert report.parametric_leak_count == 0
    assert report.semantic_leak_count == 0
    assert report.confident_answer_count == 0

    # Rerun uses cache (0 additional HTTP requests)
    calls_before_rerun = requests_seen
    report2, _ = run_closed_book_probe(
        examples=_sample_examples(),
        llm_client=client,
        model_name="fake-groq-model",
        n_samples=2,
        temperature=0.7,
        provider="groq",
        base_url="https://api.groq.com/openai/v1",
        split_by_id={"ex-01": "dev", "ex-02": "test"},
        judge_client=client,
        cache_path=cache_path,
        max_workers=1,
    )
    assert requests_seen == calls_before_rerun
    assert report2.parametric_leak_count == 0

    # No request headers or secret keys ever written to disk or logs
    for written in (cache_path.read_text("utf-8"), out_path.read_text("utf-8"), caplog.text):
        assert sentinel_key not in written
        assert "Authorization" not in written


def test_facts_matched_normalizes_whitespace_and_quotes_and_wilson_ci() -> None:
    ans = "Use Annotated[str | None, Query(min_length=3,max_length=50)] and tokenUrl='token'."
    assert _facts_matched(ans, ["Query(min_length=3, max_length=50)", 'tokenUrl="token"'])
    low, high = wilson_ci(15, 32)
    assert 0.30 < low < 0.4688 < high < 0.65


def test_validate_reference_self_pass_discrimination_waivers_and_cross_match() -> None:
    from app.corpus import CorpusSection
    from evals.schema import FactSpec
    from evals.validate import (
        check_cross_match_lint,
        check_discrimination_lint,
        check_grounding,
        check_reference_self_pass,
    )

    sections = {
        "a.md#s1": CorpusSection(
            section_id="a.md#s1",
            path="a.md",
            heading="S1",
            text="Use BackgroundTasks and FastAPI common_word here.",
        ),
        "b.md#s2": CorpusSection(
            section_id="b.md#s2",
            path="b.md",
            heading="S2",
            text="FastAPI common_word appears in >25% of sections.",
        ),
        "c.md#s3": CorpusSection(
            section_id="c.md#s3",
            path="c.md",
            heading="S3",
            text="Another page without target.",
        ),
        "d.md#s4": CorpusSection(
            section_id="d.md#s4",
            path="d.md",
            heading="S4",
            text="Fourth section.",
        ),
        "e.md#s5": CorpusSection(
            section_id="e.md#s5",
            path="e.md",
            heading="S5",
            text="Fifth section.",
        ),
    }
    ex1 = EvalExample(
        id="ex-1",
        split=Split.DEV,
        question="What does FastAPI use for common_word?",
        category=Category.FACTUAL_LOOKUP,
        difficulty=Difficulty.EASY,
        must_refuse=False,
        gold_section_ids=["a.md#s1"],
        required_facts=[
            FactSpec(canonical="BackgroundTasks", variants=["common_word", "data"]),
        ],
        reference_answer="It uses a background queue.",  # misses canonical + variants!
        expected_behavior="Cite BackgroundTasks.",
        docs_commit="0124309edd2a59c8413716739e267c4f4e6e2d14",
        dataset_version="1.1.0",
        created_by="human",
    )
    # Grounding checks canonical only (passes even though variant 'data' isn't in a.md#s1)
    assert check_grounding([ex1], sections) == []
    # Hard gate catches reference_answer missing its fact group
    assert len(check_reference_self_pass([ex1])) == 1

    # Discrimination lint flags in_question, >25%_corpus, and common_short_word
    warnings, waivers = check_discrimination_lint([ex1], sections)
    joined = "\n".join(warnings)
    assert "in_question" in joined
    assert ">25%_corpus" in joined
    assert "common_short_word" in joined
    assert waivers == []

    # Waivers move flagged terms out of warnings into waivers_applied
    ex1_waived = ex1.model_copy(
        update={
            "lint_waivers": {"common_word": "test waiver", "data": "test waiver"},
            "reference_answer": "Use BackgroundTasks.",
        }
    )
    assert check_reference_self_pass([ex1_waived]) == []
    w2, wa2 = check_discrimination_lint([ex1_waived], sections)
    assert w2 == []
    assert len(wa2) == 2

    # Cross-match lint flags fact group matching >= 3 other reference_answers
    others = [
        ex1_waived.model_copy(update={"id": f"ex-{i}"}) for i in range(2, 6)
    ]
    cross = check_cross_match_lint([ex1_waived, *others], min_other_matches=3)
    assert len(cross) >= 1
    assert "matches 4 other refs" in cross[0]


def test_semantic_judge_downgrades_missing_quote_and_judge_audit_kappa() -> None:
    from app.llm import LLMResponse
    from evals.judge_audit import cohen_kappa, compute_judge_audit_agreement
    from evals.probes.closed_book import _semantic_fact_match

    class FakeQuoteJudge:
        def __init__(self, content: str) -> None:
            self._content = content

        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            return LLMResponse(content=self._content, model="fake-judge", provider="fake")

    # Claimed supported=True with fabricated quote NOT in answer -> downgraded to False
    bad_judge = FakeQuoteJudge(
        '{"facts": [{"fact": "422", "supported": true, "evidence_quote": "returns 999"}]}'
    )
    ok_bad, _, _, verdicts_bad = _semantic_fact_match(
        bad_judge,
        "What status?",
        ["422"],
        "FastAPI returns 422.",
    )
    assert ok_bad is False
    assert verdicts_bad[0]["downgraded"] is True
    assert verdicts_bad[0]["supported"] is False

    # Valid verbatim quote -> supported=True
    good_judge = FakeQuoteJudge(
        '{"facts": [{"fact": "422", "supported": true, "evidence_quote": "returns 422"}]}'
    )
    ok_good, _, _, verdicts_good = _semantic_fact_match(
        good_judge,
        "What status?",
        ["422"],
        "FastAPI returns 422.",
    )
    assert ok_good is True
    assert verdicts_good[0]["downgraded"] is False

    po, kappa = cohen_kappa([(True, True), (False, False), (True, False), (False, False)])
    assert po == 0.75
    assert 0.4 < kappa < 0.6
    summary = compute_judge_audit_agreement(
        [
            {"judge_verdict": True, "matcher_verdict": False, "annotator_verdict": True},
            {"judge_verdict": False, "matcher_verdict": False, "annotator_verdict": False},
        ]
    )
    assert summary["judge_vs_human"]["agree"] == 2
    assert summary["matcher_vs_human"]["agree"] == 1


def test_retrieval_metrics_section_dedupe_and_bootstrap_ci() -> None:
    from app.vector_store import DocumentChunk, RetrievedChunk
    from evals.retrieval_eval import (
        bootstrap_ci,
        compute_retrieval_metrics_for_example,
        ranked_unique_section_ids,
    )

    hits = [
        RetrievedChunk(
            chunk=DocumentChunk(chunk_id="c1", text="t1", source="a.md", section_ids=["s1"]),
            score=0.9,
        ),
        RetrievedChunk(
            chunk=DocumentChunk(chunk_id="c2", text="t2", source="a.md", section_ids=["s1"]),
            score=0.85,
        ),
        RetrievedChunk(
            chunk=DocumentChunk(chunk_id="c3", text="t3", source="b.md", section_ids=["s2"]),
            score=0.8,
        ),
    ]
    ranked = ranked_unique_section_ids(hits)
    assert ranked == ["s1", "s2"]
    m = compute_retrieval_metrics_for_example(ranked, ["s2"], k=3)
    assert m["recall"] == 1.0
    assert m["all_gold_hit"] == 1.0
    assert m["mrr"] == 0.5
    assert 0.0 < m["ndcg"] < 1.0

    ci = bootstrap_ci([1.0, 0.5, 0.0, 1.0])
    assert ci.ci_low <= ci.mean <= ci.ci_high
    assert ci.n == 4


def test_faithfulness_refusal_na_and_quote_downgrade() -> None:
    from app.llm import LLMResponse
    from evals.faithfulness import score_faithfulness

    class FakeFaithJudge:
        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            if "Decompose the given answer" in (system or ""):
                return LLMResponse(
                    content='{"claims": ["FastAPI uses BaseModel.", "FastAPI uses Celery."]}',
                    model="fake-judge",
                    provider="fake",
                )
            return LLMResponse(
                content=(
                    '{"verdicts": ['
                    '{"claim": "FastAPI uses BaseModel.", "verdict": "supported", '
                    '"evidence_quote": "Declare body with BaseModel."},'
                    '{"claim": "FastAPI uses Celery.", "verdict": "supported", '
                    '"evidence_quote": "fabricated quote not in context"}'
                    "]}"
                ),
                model="fake-judge",
                provider="fake",
            )

    judge = FakeFaithJudge()
    na_res = score_faithfulness(judge, "Q?", "I don't know", ["ctx"], refused=True, example_id="r1")
    assert na_res.status == "na"
    assert na_res.score is None

    scored = score_faithfulness(
        judge,
        "How?",
        "FastAPI uses BaseModel and Celery.",
        ["Declare body with BaseModel."],
        refused=False,
        example_id="a1",
    )
    assert scored.status == "scored"
    assert scored.claim_count == 2
    assert scored.supported_count == 1
    assert scored.downgraded_count == 1
    assert scored.score == 0.5

    class EmptyDecompJudge:
        def __init__(self) -> None:
            self.calls = 0

        def generate(
            self,
            prompt: str,
            system: str | None = None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            self.calls += 1
            return LLMResponse(content='{"claims": []}', model="fake", provider="fake")

    empty_j = EmptyDecompJudge()
    err_res = score_faithfulness(empty_j, "Q?", "Some answer.", ["ctx"], example_id="e1")
    assert empty_j.calls == 2  # retried once
    assert err_res.status == "error"
    assert err_res.score is None
    assert "Empty claims list" in err_res.error_reason

    # Structured json_schema response_format + max_tokens forwarded to OpenAIClient
    import json
    from typing import Any

    import httpx

    from app.llm import OpenAIClient

    seen_bodies: list[dict[str, Any]] = []

    def faith_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if body["response_format"]["json_schema"]["name"] == "claim_list":
            content = '{"claims": ["FastAPI returns 422."]}'
        else:
            content = (
                '{"verdicts": [{"claim": "FastAPI returns 422.", '
                '"verdict": "supported", "evidence_quote": "FastAPI returns 422."}]}'
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]},
        )

    oa_judge = OpenAIClient(
        model="gemini-3.5-flash-lite",
        api_key="test-key",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        provider_name="gemini",
        http_client=httpx.Client(transport=httpx.MockTransport(faith_handler)),
    )
    oa_res = score_faithfulness(
        oa_judge,
        "Q?",
        "FastAPI returns 422.",
        ["FastAPI returns 422."],
        example_id="oa1",
    )
    assert oa_res.status == "scored"
    assert oa_res.score == 1.0
    assert len(seen_bodies) == 2
    assert seen_bodies[0]["response_format"]["type"] == "json_schema"
    assert seen_bodies[0]["max_tokens"] == 2048


def test_judge_only_fact_recall_returns_na_and_score_mode_routing() -> None:
    from app.rag import RAGResult
    from evals.evaluators import FactRecallEvaluator, resolve_answer_passed
    from evals.schema import ScoreMode

    fr = FactRecallEvaluator()
    ex_jo = EvalExample(
        id="amb-1",
        split=Split.DEV,
        question="How do I read a value?",
        category=Category.AMBIGUOUS,
        difficulty=Difficulty.MEDIUM,
        must_refuse=False,
        score_mode=ScoreMode.JUDGE_ONLY,
        gold_section_ids=["tutorial/body.md#request-body-path-query-parameters"],
        required_facts=["path parameter", "Pydantic model"],
        reference_answer="Depends on path, query, or Pydantic model.",
        expected_behavior="Cover multiple interpretations.",
        docs_commit="0124309edd2a59c8413716739e267c4f4e6e2d14",
        dataset_version="1.1.1",
        created_by="human",
    )
    sc = fr.evaluate(
        ex_jo,
        RAGResult(
            query=ex_jo.question,
            answer="Use a Pydantic model.",
            retrieved_chunks=[],
            config_hash="cfg",
            latency_ms=1.0,
        ),
    )
    assert sc.status == "na"
    assert sc.score is None
    assert sc.passed is None
    assert sc.metadata["interpretation_coverage"] == 0.5

    # Routing across all 3 score_modes
    assert resolve_answer_passed(ScoreMode.FACTS, fact_passed=True, judge_passed=False) is True
    assert resolve_answer_passed(ScoreMode.FACTS, fact_passed=False, judge_passed=True) is False
    assert (
        resolve_answer_passed(ScoreMode.JUDGE_ONLY, fact_passed=None, judge_passed=False) is False
    )
    assert resolve_answer_passed(ScoreMode.JUDGE_ONLY, fact_passed=None, judge_passed=True) is True
    assert (
        resolve_answer_passed(ScoreMode.FACTS_PLUS_JUDGE, fact_passed=True, judge_passed=False)
        is False
    )
    assert (
        resolve_answer_passed(ScoreMode.FACTS_PLUS_JUDGE, fact_passed=True, judge_passed=True)
        is True
    )
    assert (
        resolve_answer_passed(ScoreMode.FACTS_PLUS_JUDGE, fact_passed=True, judge_passed=None)
        is None
    )


def test_quote_in_contexts_normalization_and_ellipsis_guardrails() -> None:
    from evals.evaluators import quote_in_contexts

    chunk_a = (
        "If one of your dependencies is declared multiple times, **FastAPI** will know to "
        "call that *sub-dependency* only once per request, and _save_ it in a "
        '<dfn title="utility">cache</dfn> using `use_cache=False`.'
    )
    chunk_b = (
        "You might benefit from using other bigger tools like [Celery](https://docs.celeryq.dev) "
        "for heavy background computation."
    )
    contexts = [chunk_a, chunk_b]

    # Positive: bold/italic/underscore/code-span/HTML/link + ordered same-chunk ellipsis
    assert quote_in_contexts(
        "FastAPI will know to call that sub-dependency only once per request",
        contexts,
    )
    assert quote_in_contexts(
        "save it in a cache using use_cache=False.",
        contexts,
    )
    assert quote_in_contexts(
        "other bigger tools like Celery for heavy background computation.",
        contexts,
    )
    assert quote_in_contexts(
        "dependencies is declared multiple times... only once per request",
        contexts,
    )
    assert quote_in_contexts(
        "if one of your dependencies is declared multiple times, fastapi will know",
        contexts,
    )

    # Negative: hallucinated, out-of-order ellipsis, cross-chunk split, trivial short fragments
    assert not quote_in_contexts("FastAPI uses Redis by default.", contexts)
    assert not quote_in_contexts(
        "only once per request... dependencies is declared multiple times",
        contexts,
    )
    assert not quote_in_contexts(
        "once per request... bigger tools like Celery",
        contexts,
    )
    assert not quote_in_contexts("the... and", contexts)


def test_score_claim_audit_sheet_computes_confusion_matrix_and_disagreements(
    tmp_path: Path,
) -> None:
    import json

    from evals.judge_audit import score_claim_audit_sheet

    sheet_path = tmp_path / "claim_audit_sheet.json"
    key_path = tmp_path / "claim_audit_sheet_key.json"
    sheet_path.write_text(
        json.dumps(
            [
                {
                    "audit_id": "ex-1#c0",
                    "example_id": "ex-1",
                    "claim_idx": 0,
                    "claim": "c0",
                    "evidence_quote": "quote zero",
                    "retrieved_chunks": ["**quote** zero"],
                    "annotator_verdict": True,
                },
                {
                    "audit_id": "ex-1#c1",
                    "example_id": "ex-1",
                    "claim_idx": 1,
                    "claim": "c1",
                    "evidence_quote": "quote one in chunk",
                    "retrieved_chunks": ["quote one in chunk"],
                    "annotator_verdict": False,
                },
                {
                    "audit_id": "ex-2#c0",
                    "example_id": "ex-2",
                    "claim_idx": 0,
                    "claim": "c2",
                    "evidence_quote": "q2",
                    "retrieved_chunks": ["other"],
                    "annotator_verdict": False,
                },
                {
                    "audit_id": "ex-2#c1",
                    "example_id": "ex-2",
                    "claim_idx": 1,
                    "claim": "c3",
                    "evidence_quote": "q3",
                    "retrieved_chunks": ["q3"],
                    "annotator_verdict": None,
                },
            ]
        ),
        encoding="utf-8",
    )
    key_path.write_text(
        json.dumps(
            [
                {
                    "audit_id": "ex-1#c0",
                    "judge_verdict": False,
                    "raw_verdict": "supported",
                },
                {"audit_id": "ex-1#c1", "judge_verdict": True, "raw_verdict": "supported"},
                {"audit_id": "ex-2#c0", "judge_verdict": False, "raw_verdict": "unsupported"},
                {"audit_id": "ex-2#c1", "judge_verdict": True, "raw_verdict": "supported"},
            ]
        ),
        encoding="utf-8",
    )

    summary = score_claim_audit_sheet(sheet_path, key_path, faithfulness_path=None)
    assert summary["n_labeled"] == 3
    jvh = summary["judge_vs_human"]
    assert jvh["agree"] == 1
    assert jvh["total"] == 3
    assert jvh["percent_agreement"] == 33.33
    assert jvh["pabak"] == pytest.approx(2.0 * jvh["raw_agreement"] - 1.0, abs=1e-4)
    assert "gwet_ac1" in jvh
    assert jvh["confusion_matrix"] == {
        "both_supported": 0,
        "judge_supported_human_unsupported": 1,
        "judge_unsupported_human_supported": 1,
        "both_unsupported": 1,
    }
    assert len(summary["disagreements"]) == 2

    postfix = summary["post_fix_quote_in_contexts"]
    assert postfix["agree"] == 2
    assert postfix["percent_agreement"] == 66.67
    assert postfix["confusion_matrix"] == {
        "both_supported": 1,
        "judge_supported_human_unsupported": 1,
        "judge_unsupported_human_supported": 0,
        "both_unsupported": 1,
    }
    assert len(postfix["disagreements"]) == 1
    assert postfix["disagreements"][0]["audit_id"] == "ex-1#c1"


def test_page_level_recall_and_context_support() -> None:
    from app.vector_store import DocumentChunk, RetrievedChunk
    from evals.retrieval_eval import (
        compute_context_support,
        compute_page_recall_at_k,
        ranked_unique_page_ids,
    )
    from evals.schema import Category, Difficulty, EvalExample, FactSpec, Split

    hits = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="c1",
                text="Use BackgroundTasks to run tasks after returning a response.",
                source="tutorial/background-tasks.md",
                section_ids=["tutorial/background-tasks.md#dependency-injection"],
            ),
            score=0.9,
        ),
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="c2",
                text="Another chunk on the same page.",
                source="tutorial/background-tasks.md",
                section_ids=["tutorial/background-tasks.md#background-tasks"],
            ),
            score=0.8,
        ),
    ]
    pages = ranked_unique_page_ids(hits)
    assert pages == ["tutorial/background-tasks.md"]
    assert (
        compute_page_recall_at_k(
            pages, ["tutorial/background-tasks.md#using-backgroundtasks"], k=5
        )
        == 1.0
    )

    ex = EvalExample(
        id="ex-ctx",
        question="Q",
        reference_answer="Use BackgroundTasks.",
        expected_behavior="Explain BackgroundTasks.",
        required_facts=[
            FactSpec(canonical="BackgroundTasks", case_sensitive=True, word_boundary=True)
        ],
        gold_section_ids=["tutorial/background-tasks.md#using-backgroundtasks"],
        category=Category.FACTUAL_LOOKUP,
        difficulty=Difficulty.EASY,
        must_refuse=False,
        split=Split.DEV,
        docs_commit="0124309edd2a59c8413716739e267c4f4e6e2d14",
        created_by="test",
        dataset_version="1.1.1",
    )
    assert compute_context_support(ex, [h.chunk.text for h in hits]) is True
    assert compute_context_support(ex, ["unrelated text"]) is False

    from evals.retrieval_eval import evaluate_retrieval

    rep = evaluate_retrieval(
        [ex],
        embedding_provider="hash",
        embedding_model="hash-256",
        chunking_strategy="semantic",
        chunk_size=800,
    )
    assert "page_recall@5_pages" in rep.metrics
    assert "page_recall@5" not in rep.metrics
    assert "page_recall@5_pages" in rep.by_category["factual_lookup"]
