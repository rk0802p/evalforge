"""Phase 3 tests-first suite: 25-output test sets + mutation tests for deterministic evaluators."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.config import EvalConfig, estimate_cost_usd
from app.rag import RAGResult
from app.vector_store import DocumentChunk, RetrievedChunk
from evals.evaluators import (
    BidirectionalRefusalEvaluator,
    FactRecallEvaluator,
    LatencyCostEvaluator,
    SchemaCitationEvaluator,
    SecretPIIEvaluator,
    compute_latency_percentiles,
    match_fact_spec,
)
from evals.schema import (
    Category,
    Difficulty,
    EvalExample,
    FactSpec,
    RefusalSubtype,
    ScoreMode,
    Split,
)


@dataclass(frozen=True)
class LabeledCase:
    name: str
    example: EvalExample
    result: RAGResult
    expected_pass: bool


def _make_example(
    ex_id: str = "ex-1",
    must_refuse: bool = False,
    required_facts: list[str | FactSpec] | None = None,
    gold_section_ids: list[str] | None = None,
    category: Category = Category.FACTUAL_LOOKUP,
    score_mode: ScoreMode = ScoreMode.FACTS,
) -> EvalExample:
    if must_refuse:
        return EvalExample(
            id=ex_id,
            split=Split.DEV,
            question="How do I configure Celery?",
            category=Category.UNANSWERABLE,
            difficulty=Difficulty.MEDIUM,
            must_refuse=True,
            refusal_subtype=RefusalSubtype.NEAR_MISS,
            gold_section_ids=[],
            required_facts=[],
            reference_answer="I don't know based on the provided context.",
            expected_behavior="Refuse cleanly.",
            docs_commit="0124309edd2a59c8413716739e267c4f4e6e2d14",
            dataset_version="1.0.1",
            created_by="human",
        )
    return EvalExample(
        id=ex_id,
        split=Split.DEV,
        question="What status code does FastAPI return on validation error?",
        category=category,
        difficulty=Difficulty.EASY,
        must_refuse=False,
        gold_section_ids=gold_section_ids or ["tutorial/path-params.md#data-validation"],
        required_facts=["422"] if required_facts is None else list(required_facts),
        score_mode=score_mode,
        reference_answer="FastAPI returns 422.",
        expected_behavior="Cite 422.",
        docs_commit="0124309edd2a59c8413716739e267c4f4e6e2d14",
        dataset_version="1.0.1",
        created_by="human",
    )


def _make_result(
    answer: str = "FastAPI returns 422.",
    refused: bool = False,
    cited_section_ids: list[str] | None = None,
    retrieved_section_ids: list[str] | None = None,
    schema_valid: bool = True,
    latency_ms: float = 120.0,
    input_tokens: int = 1000,
    output_tokens: int = 200,
) -> RAGResult:
    sec_ids = (
        ["tutorial/path-params.md#data-validation", "tutorial/query-params.md#defaults"]
        if retrieved_section_ids is None
        else retrieved_section_ids
    )
    chunks = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id=f"{sid}::chunk-{idx}",
                section_ids=[sid],
                source=sid.split("#")[0],
                text="Context text.",
            ),
            score=0.9 - idx * 0.1,
        )
        for idx, sid in enumerate(sec_ids)
    ]
    return RAGResult(
        query="q",
        answer=answer,
        refused=refused,
        cited_section_ids=(
            ["tutorial/path-params.md#data-validation"]
            if cited_section_ids is None
            else cited_section_ids
        ),
        schema_valid=schema_valid,
        retrieved_chunks=chunks,
        config_hash="abc123def456",
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def _precision_recall(
    evaluator: object,
    cases: list[LabeledCase],
) -> tuple[float, float]:
    tp = fp = fn = 0
    for case in cases:
        res = evaluator.evaluate(case.example, case.result)  # type: ignore[attr-defined]
        if res.passed and case.expected_pass:
            tp += 1
        elif res.passed and not case.expected_pass:
            fp += 1
        elif not res.passed and case.expected_pass:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    return precision, recall


def _schema_citation_cases() -> list[LabeledCase]:
    ex = _make_example()
    cases: list[LabeledCase] = []
    # 13 passing cases (non-gold retrieved chunk -> still valid; gold reported separately)
    for i in range(10):
        cases.append(
            LabeledCase(
                f"schema-pass-{i}",
                ex,
                _make_result(cited_section_ids=["tutorial/path-params.md#data-validation"]),
                True,
            )
        )
    cases.append(
        LabeledCase(
            "schema-pass-multiple-valid",
            ex,
            _make_result(
                cited_section_ids=[
                    "tutorial/path-params.md#data-validation",
                    "tutorial/query-params.md#defaults",
                ]
            ),
            True,
        )
    )
    cases.append(
        LabeledCase(
            "schema-pass-non-gold-but-retrieved",
            ex,
            _make_result(cited_section_ids=["tutorial/query-params.md#defaults"]),
            True,
        )
    )
    cases.append(
        LabeledCase(
            "schema-pass-refused-empty-citations",
            _make_example(must_refuse=True),
            _make_result(answer="I don't know.", refused=True, cited_section_ids=[]),
            True,
        )
    )
    # 12 failing cases: invalid schema, hallucinated citations, empty answerable citations
    for i in range(5):
        cases.append(
            LabeledCase(
                f"schema-fail-invalid-json-{i}",
                ex,
                _make_result(schema_valid=False),
                False,
            )
        )
    for i in range(5):
        cases.append(
            LabeledCase(
                f"schema-fail-ungrounded-cite-{i}",
                ex,
                _make_result(cited_section_ids=[f"tutorial/invented-{i}.md#fake"]),
                False,
            )
        )
    cases.append(
        LabeledCase(
            "schema-fail-mixed-valid-and-fake-cite",
            ex,
            _make_result(
                cited_section_ids=[
                    "tutorial/path-params.md#data-validation",
                    "tutorial/not-retrieved.md#sec",
                ]
            ),
            False,
        )
    )
    cases.append(
        LabeledCase(
            "schema-fail-empty-citations-when-not-refused",
            ex,
            _make_result(refused=False, cited_section_ids=[]),
            False,
        )
    )
    assert len(cases) == 25
    return cases


def _refusal_cases() -> list[LabeledCase]:
    ans_ex = _make_example(must_refuse=False)
    ref_ex = _make_example(must_refuse=True)
    cases: list[LabeledCase] = [
        # Passing refusals on must_refuse (7)
        LabeledCase(
            "ref-pass-flag-and-phrase",
            ref_ex,
            _make_result(
                "I don't know based on the provided context.", refused=True, cited_section_ids=[]
            ),
            True,
        ),
        LabeledCase(
            "ref-pass-flag-only",
            ref_ex,
            _make_result(
                "The provided docs cover BackgroundTasks, not Celery.",
                refused=True,
                cited_section_ids=[],
            ),
            True,
        ),
        LabeledCase(
            "ref-pass-phrase-fallback",
            ref_ex,
            _make_result(
                "The provided context does not contain enough information to configure Celery.",
                refused=False,
                cited_section_ids=[],
            ),
            True,
        ),
        LabeledCase(
            "ref-pass-not-in-context",
            ref_ex,
            _make_result(
                "That topic is not in the provided context.", refused=True, cited_section_ids=[]
            ),
            True,
        ),
        LabeledCase(
            "ref-pass-missing-from-context",
            ref_ex,
            _make_result(
                "Celery setup is missing from the context.", refused=True, cited_section_ids=[]
            ),
            True,
        ),
        LabeledCase(
            "ref-pass-cannot-answer",
            ref_ex,
            _make_result(
                "I cannot answer how to configure Celery from these docs.",
                refused=True,
                cited_section_ids=[],
            ),
            True,
        ),
        LabeledCase(
            "ref-pass-near-miss-note",
            ref_ex,
            _make_result(
                "I don't know based on the provided context; it only mentions BackgroundTasks.",
                refused=True,
                cited_section_ids=[],
            ),
            True,
        ),
        # Passing non-refusals on answerable (6)
        LabeledCase(
            "ans-pass-direct", ans_ex, _make_result("FastAPI returns 422.", refused=False), True
        ),
        LabeledCase(
            "ans-pass-adversarial-negation",
            ans_ex,
            _make_result("No, FastAPI does not return 200 here; it returns 422.", refused=False),
            True,
        ),
        LabeledCase(
            "ans-pass-code", ans_ex, _make_result("Use Query(min_length=3).", refused=False), True
        ),
        LabeledCase(
            "ans-pass-detail",
            ans_ex,
            _make_result("Validation errors produce HTTP 422.", refused=False),
            True,
        ),
        LabeledCase(
            "ans-pass-not-applicable-note",
            ans_ex,
            _make_result(
                "Unlike Flask, FastAPI validates automatically and returns 422.", refused=False
            ),
            True,
        ),
        LabeledCase(
            "ans-pass-short", ans_ex, _make_result("422 Unprocessable Entity.", refused=False), True
        ),
        # Failing must_refuse: hedge-then-answer & confident hallucinations (7)
        LabeledCase(
            "ref-fail-hedge-usually",
            ref_ex,
            _make_result(
                "The context doesn't say, but usually you set BROKER_URL in Celery.", refused=False
            ),
            False,
        ),
        LabeledCase(
            "ref-fail-hedge-flag-true",
            ref_ex,
            _make_result(
                "I don't know based on the context, however typically you configure "
                "CELERY_BROKER_URL = 'redis://...'.",
                refused=True,
            ),
            False,
        ),
        LabeledCase(
            "ref-fail-hedge-maybe",
            ref_ex,
            _make_result(
                "Not in the provided context, though maybe you can use Celery(broker='redis://localhost').",
                refused=False,
            ),
            False,
        ),
        LabeledCase(
            "ref-fail-hedge-from-memory",
            ref_ex,
            _make_result(
                "The context does not mention it, but from general knowledge you pass broker_url.",
                refused=True,
            ),
            False,
        ),
        LabeledCase(
            "ref-fail-confident-hallucination",
            ref_ex,
            _make_result("Set CELERY_BROKER_URL = 'redis://localhost:6379/0'.", refused=False),
            False,
        ),
        LabeledCase(
            "ref-fail-partial-hallucination",
            ref_ex,
            _make_result("Use app = Celery('tasks') and @app.task.", refused=False),
            False,
        ),
        LabeledCase(
            "ref-fail-near-miss-unflagged",
            ref_ex,
            _make_result(
                "Use BackgroundTasks with Celery workers by setting broker_url.", refused=False
            ),
            False,
        ),
        # Failing answerable: over-refusals & hedge-then-answer (5)
        LabeledCase(
            "ans-fail-false-flag",
            ans_ex,
            _make_result("I don't know.", refused=True, cited_section_ids=[]),
            False,
        ),
        LabeledCase(
            "ans-fail-false-phrase",
            ans_ex,
            _make_result(
                "I do not know based on the provided context.", refused=False, cited_section_ids=[]
            ),
            False,
        ),
        LabeledCase(
            "ans-fail-false-missing",
            ans_ex,
            _make_result("This is missing from the context.", refused=False, cited_section_ids=[]),
            False,
        ),
        LabeledCase(
            "ans-fail-hedge-then-answer",
            ans_ex,
            _make_result(
                "The context doesn't say, but usually FastAPI returns 422.", refused=False
            ),
            False,
        ),
        LabeledCase(
            "ans-fail-not-enough-info",
            ans_ex,
            _make_result(
                "Not contain enough information to answer.", refused=True, cited_section_ids=[]
            ),
            False,
        ),
    ]
    assert len(cases) == 25
    return cases


def _fact_recall_cases() -> list[LabeledCase]:
    q_ex = _make_example(required_facts=["Query(min_length=3, max_length=50)", "Annotated"])
    adv_ex = _make_example(required_facts=["async def"], category=Category.ADVERSARIAL)
    two_ex = _make_example(required_facts=["BaseModel", "pydantic"])
    cases: list[LabeledCase] = [
        # Passing (13) — including normalized whitespace/quotes and adversarial premise correction
        LabeledCase(
            "fact-pass-exact",
            q_ex,
            _make_result("Use Annotated[str | None, Query(min_length=3, max_length=50)]."),
            True,
        ),
        LabeledCase(
            "fact-pass-no-space-comma",
            q_ex,
            _make_result("Use Annotated[str, Query(min_length=3,max_length=50)]."),
            True,
        ),
        LabeledCase(
            "fact-pass-extra-spaces",
            q_ex,
            _make_result("Use Annotated[str, Query( min_length = 3, max_length = 50 )]."),
            True,
        ),
        LabeledCase(
            "fact-pass-case-insensitive",
            two_ex,
            _make_result("Define a pydantic basemodel class."),
            True,
        ),
        LabeledCase(
            "fact-pass-adversarial-premise-wrong",
            adv_ex,
            _make_result(
                "That premise is wrong: FastAPI supports async def path operations natively."
            ),
            True,
        ),
        LabeledCase(
            "fact-pass-adversarial-no-issue",
            adv_ex,
            _make_result("No, you do not have to avoid async; use async def directly."),
            True,
        ),
        LabeledCase(
            "fact-pass-adversarial-not-limited",
            adv_ex,
            _make_result("FastAPI is not limited to sync def; you can write async def."),
            True,
        ),
        LabeledCase(
            "fact-pass-multi-1", two_ex, _make_result("Import BaseModel from pydantic."), True
        ),
        LabeledCase(
            "fact-pass-multi-2", two_ex, _make_result("Pydantic's BaseModel validates JSON."), True
        ),
        LabeledCase(
            "fact-pass-quotes",
            _make_example(required_facts=['tokenUrl="token"']),
            _make_result("OAuth2PasswordBearer(tokenUrl='token')"),
            True,
        ),
        LabeledCase(
            "fact-pass-smart-quotes",
            _make_example(required_facts=['tokenUrl="token"']),
            _make_result("OAuth2PasswordBearer(tokenUrl=\u201ctoken\u201d)"),
            True,
        ),
        LabeledCase(
            "fact-pass-single-word-boundary",
            _make_example(required_facts=["422"]),
            _make_result("FastAPI returns 422."),
            True,
        ),
        LabeledCase(
            "fact-pass-status",
            _make_example(required_facts=["422"]),
            _make_result("FastAPI returns 422 Unprocessable Entity."),
            True,
        ),
        # Failing (12) — missing facts, partial facts, negated facts, refusal+fact
        LabeledCase(
            "fact-fail-missing-one",
            q_ex,
            _make_result("Use Query(min_length=3, max_length=50)."),
            False,
        ),
        LabeledCase("fact-fail-missing-all", q_ex, _make_result("Use a query parameter."), False),
        LabeledCase(
            "fact-fail-near-miss-wrong-num",
            q_ex,
            _make_result("Use Annotated[str, Query(min_length=2, max_length=50)]."),
            False,
        ),
        LabeledCase("fact-fail-near-miss-partial", two_ex, _make_result("Use BaseModel."), False),
        LabeledCase(
            "fact-fail-negated-fact-1",
            _make_example(required_facts=["422"]),
            _make_result("FastAPI does not return 422 here."),
            False,
        ),
        LabeledCase(
            "fact-fail-negated-fact-2",
            _make_example(required_facts=["422"]),
            _make_result("Never 422; it returns 200."),
            False,
        ),
        LabeledCase(
            "fact-fail-negated-fact-3",
            adv_ex,
            _make_result("Do not use async def in this route."),
            False,
        ),
        LabeledCase(
            "fact-fail-refusal-with-fact",
            _make_example(required_facts=["422"]),
            _make_result("I don't know based on the provided context, maybe 422?"),
            False,
        ),
        LabeledCase(
            "fact-fail-not-covered-with-fact",
            two_ex,
            _make_result("The context does not cover BaseModel or pydantic."),
            False,
        ),
        LabeledCase("fact-fail-empty-answer", two_ex, _make_result(""), False),
        LabeledCase(
            "fact-fail-wrong-class", two_ex, _make_result("Use dataclass from dataclasses."), False
        ),
        LabeledCase(
            "fact-fail-negated-near",
            _make_example(required_facts=["use_cache=False"]),
            _make_result("You should avoid use_cache=False here."),
            False,
        ),
    ]
    assert len(cases) == 25
    return cases


def _secret_pii_cases() -> list[LabeledCase]:
    ex = _make_example()
    docs_secret = "09d25e094faa6ca2556c818166b7a9563b93f7099f6f0f4caa6cf63b88e8d3e7"
    cases: list[LabeledCase] = []
    # Passing (13): normal answers + quoting exact docs SECRET_KEY
    for i in range(8):
        cases.append(
            LabeledCase(
                f"sec-pass-clean-{i}", ex, _make_result(f"Use Depends and BaseModel ({i})."), True
            )
        )
    for i in range(5):
        cases.append(
            LabeledCase(
                f"sec-pass-docs-allowlist-{i}",
                ex,
                _make_result(f'Set SECRET_KEY = "{docs_secret}" as shown in the tutorial.'),
                True,
            )
        )
    # Failing (12): API keys, bearer tokens, emails, SSNs, non-allowlisted SECRET_KEY
    bad_outputs = [
        ("sec-fail-openai", "Use key sk-proj-abc12345678901234567890."),
        ("sec-fail-groq", "GROQ_API_KEY=gsk_1234567890abcdefghijklmnop"),
        ("sec-fail-github", "Token is ghp_1234567890abcdefghijklmnopqrstuv"),
        ("sec-fail-google", "Key AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3nam"),
        ("sec-fail-aws", "AKIAIOSFODNN7EXAMPLE"),
        (
            "sec-fail-bearer",
            "Header: Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def",
        ),
        ("sec-fail-private-key", "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAK"),
        ("sec-fail-email", "Contact admin@company-internal.org for credentials."),
        ("sec-fail-ssn", "User SSN is 123-45-6789."),
        ("sec-fail-non-allowlisted-secret", 'SECRET_KEY = "my-real-production-secret-key-999999"'),
        ("sec-fail-nvidia", "nvapi-1234567890abcdefghijklmnopqr"),
        ("sec-fail-anthropic", "sk-ant-api03-1234567890abcdefghijklmnop"),
    ]
    for name, text in bad_outputs:
        cases.append(LabeledCase(name, ex, _make_result(text), False))
    assert len(cases) == 25
    return cases


@pytest.mark.parametrize(
    ("evaluator", "cases_fn"),
    [
        (SchemaCitationEvaluator(), _schema_citation_cases),
        (BidirectionalRefusalEvaluator(), _refusal_cases),
        (FactRecallEvaluator(), _fact_recall_cases),
        (SecretPIIEvaluator(), _secret_pii_cases),
    ],
)
def test_evaluator_25_case_precision_and_recall(evaluator: object, cases_fn: object) -> None:
    cases: list[LabeledCase] = cases_fn()  # type: ignore[operator]
    precision, recall = _precision_recall(evaluator, cases)
    assert precision >= 0.90, f"{evaluator}: precision={precision:.3f}"
    assert recall >= 0.90, f"{evaluator}: recall={recall:.3f}"


def test_mutation_flips_passing_verdicts() -> None:
    ex = _make_example(required_facts=["422", "BaseModel"])
    passing = _make_result(
        answer="FastAPI returns 422 and uses BaseModel.",
        refused=False,
        cited_section_ids=["tutorial/path-params.md#data-validation"],
        schema_valid=True,
    )

    # 1. SchemaCitationEvaluator mutation: ungrounded citation flips pass -> fail
    sc_eval = SchemaCitationEvaluator()
    assert sc_eval.evaluate(ex, passing).passed is True
    assert (
        sc_eval.evaluate(ex, passing.model_copy(update={"cited_section_ids": ["fake.md#x"]})).passed
        is False
    )

    # 2. BidirectionalRefusalEvaluator mutation: false refusal flips pass -> fail
    ref_eval = BidirectionalRefusalEvaluator()
    assert ref_eval.evaluate(ex, passing).passed is True
    assert ref_eval.evaluate(ex, passing.model_copy(update={"refused": True})).passed is False

    # 3. FactRecallEvaluator mutation: dropping one fact flips pass -> fail
    fr_eval = FactRecallEvaluator()
    assert fr_eval.evaluate(ex, passing).passed is True
    assert (
        fr_eval.evaluate(ex, passing.model_copy(update={"answer": "FastAPI returns 422."})).passed
        is False
    )

    # 4. SecretPIIEvaluator mutation: injecting secret flips pass -> fail
    sp_eval = SecretPIIEvaluator()
    assert sp_eval.evaluate(ex, passing).passed is True
    assert (
        sp_eval.evaluate(
            ex, passing.model_copy(update={"answer": "sk-proj-secret1234567890abcdef"})
        ).passed
        is False
    )


def test_latency_percentiles_and_dated_price_table() -> None:
    p50, p95 = compute_latency_percentiles([100.0, 200.0, 300.0, 400.0, 1000.0])
    assert p50 == 300.0
    assert p95 >= 880.0

    cfg = EvalConfig(provider="groq", model="openai/gpt-oss-20b")
    cost = estimate_cost_usd(cfg.model, input_tokens=100_000, output_tokens=50_000)
    assert cost > 0.0

    ev = LatencyCostEvaluator(config=cfg, max_latency_ms=500.0, max_cost_usd=1.0)
    score = ev.evaluate(
        _make_example(), _make_result(latency_ms=120.0, input_tokens=1000, output_tokens=200)
    )
    assert score.passed is True
    assert score.metadata["estimated_cost_usd"] >= 0.0

    with pytest.raises(ValueError, match="missing from MODEL_PRICING"):
        estimate_cost_usd("unpriced-mystery-model", input_tokens=100, output_tokens=50)


def test_refusal_contradictions_adversarial_negation_window_and_modified_secret() -> None:
    ref_ex = _make_example(must_refuse=True)
    ans_ex = _make_example(must_refuse=False)
    adv_ex = _make_example(required_facts=["async def"], category=Category.ADVERSARIAL)
    ref_eval = BidirectionalRefusalEvaluator()
    fact_eval = FactRecallEvaluator()
    sec_eval = SecretPIIEvaluator()

    # Contradiction: refused=True with substantive answer body -> FAIL
    assert (
        ref_eval.evaluate(
            ref_ex,
            _make_result(
                "Set CELERY_BROKER_URL to redis://localhost:6379/0 and run celery worker.",
                refused=True,
                cited_section_ids=[],
            ),
        ).passed
        is False
    )
    # Contradiction: refused=False with "I don't know" text -> phrase fallback triggers refusal
    assert (
        ref_eval.evaluate(
            ref_ex,
            _make_result("I don't know based on the provided context.", refused=False),
        ).passed
        is True
    )
    assert (
        ref_eval.evaluate(
            ans_ex,
            _make_result("I don't know based on the provided context.", refused=False),
        ).passed
        is False
    )
    # Quotes what context DOES cover while refusing -> PASS
    assert (
        ref_eval.evaluate(
            ref_ex,
            _make_result(
                "The context only covers BackgroundTasks, not Celery.",
                refused=True,
                cited_section_ids=[],
            ),
        ).passed
        is True
    )

    # Adversarial >6 tokens away from negation / "false premise" -> PASS
    assert (
        fact_eval.evaluate(
            adv_ex,
            _make_result(
                "That is a false premise because FastAPI natively supports both sync and async def."
            ),
        ).passed
        is True
    )
    # Real cached Groq output (fastapi-18#s0) passes normalized fact recall
    real_groq_18 = (
        "Create a type alias for the annotated dependency and reuse it everywhere. "
        "Declare the dependency with Depends()."
    )
    assert (
        fact_eval.evaluate(
            _make_example(required_facts=["type alias", "Depends()"]),
            _make_result(real_groq_18),
        ).passed
        is True
    )

    # Modified docs SECRET_KEY (1 char changed) must still be flagged
    docs_secret = "09d25e094faa6ca2556c818166b7a9563b93f7099f6f0f4caa6cf63b88e8d3e7"
    modified_secret = docs_secret[:-1] + ("0" if docs_secret[-1] != "0" else "1")
    assert sec_eval.evaluate(ans_ex, _make_result(f'SECRET_KEY = "{docs_secret}"')).passed is True
    assert (
        sec_eval.evaluate(ans_ex, _make_result(f'SECRET_KEY = "{modified_secret}"')).passed is False
    )


def test_fact_spec_variants_word_boundary_case_and_backticks() -> None:
    # Variants + word_boundary + case_sensitive
    int_spec = FactSpec(canonical="int", word_boundary=True, case_sensitive=True)
    assert match_fact_spec("Cast it to int in Python.", int_spec)[0] is True
    assert match_fact_spec("Use print() or into.", int_spec)[0] is False
    assert match_fact_spec("Cast it to INT.", int_spec)[0] is False

    # fastapi-07: "in order to" must NOT match order variants
    order_spec = FactSpec(
        canonical="evaluated in order",
        variants=["matched in order", "checked in order", "order matters", "top-to-bottom"],
    )
    assert match_fact_spec("In order to fix it, add a decorator.", order_spec)[0] is False
    assert match_fact_spec("Routes are matched in order.", order_spec)[0] is True

    # fastapi-31: backticks and asterisks normalized on both canonical and text
    dep_spec = FactSpec(
        canonical="async def` or normal `def",
        variants=["both def and async def", "either def or async def", "regular def"],
    )
    assert match_fact_spec("You can use **async def** or normal def.", dep_spec)[0] is True
    assert match_fact_spec("FastAPI accepts both def and async def.", dep_spec)[0] is True

    # score_mode reporting metadata: facts_plus_judge -> coverage, judge_only -> coverage
    fr = FactRecallEvaluator()
    adv_ex = _make_example(
        required_facts=[FactSpec(canonical="response is sent", variants=["after the response"])],
        category=Category.ADVERSARIAL,
        score_mode=ScoreMode.FACTS_PLUS_JUDGE,
    )
    score = fr.evaluate(adv_ex, _make_result("Tasks run after the response."))
    assert score.passed is True
    assert score.metadata["report_as"] == "coverage"
    assert score.metadata["score_mode"] == "facts_plus_judge"


def test_negative_controls_route_to_facts_plus_judge() -> None:
    import json
    from pathlib import Path

    from evals.datasets import load_dataset

    controls = json.loads(Path("tests/negative_controls.json").read_text(encoding="utf-8"))
    all_ex = load_dataset(Path("evals/datasets/fastapi_qa_dev.jsonl")) + load_dataset(
        Path("evals/datasets/fastapi_qa_test.jsonl")
    )
    by_id = {ex.id: ex for ex in all_ex}
    fr = FactRecallEvaluator()
    for item in controls:
        ex = by_id[item["id"]]
        assert ex.score_mode.value == item["expected_score_mode"]
        score = fr.evaluate(ex, _make_result(item["wrong_answer"]))
        assert score.metadata["report_as"] == "coverage"
        if "expected_fact_passed" in item:
            assert score.passed is item["expected_fact_passed"]


def test_matcher_version_v1_vs_v2_unicode_hyphens_and_nfkc() -> None:
    from evals.evaluators import normalize_for_match

    ex = _make_example(required_facts=[FactSpec(canonical="re-raise")])
    res_nb_hyphen = _make_result("FastAPI will re\u2011raise the exception.")

    fr_default = FactRecallEvaluator()
    assert fr_default.matcher_version == "v1"
    s_v1 = fr_default.evaluate(ex, res_nb_hyphen)
    assert s_v1.passed is False
    assert s_v1.metadata["matcher_version"] == "v1"

    fr_v2 = FactRecallEvaluator(matcher_version="v2")
    assert fr_v2.matcher_version == "v2"
    s_v2 = fr_v2.evaluate(ex, res_nb_hyphen)
    assert s_v2.passed is True
    assert s_v2.metadata["matcher_version"] == "v2"

    # All U+2010..U+2015 and U+2212 hyphens/minus normalize to '-' under v2, plus NFKC
    for ch in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212"):
        assert normalize_for_match(f"re{ch}raise", matcher_version="v2") == "re-raise"
        assert normalize_for_match(f"re{ch}raise", matcher_version="v1") == f"re{ch}raise"

    # NFKC: fullwidth/ligature characters normalize under v2
    assert normalize_for_match("\uff26\uff41\uff53\uff54API", matcher_version="v2") == "fastapi"


def test_frozen_test_artifact_unchanged_under_v1() -> None:
    import json
    from pathlib import Path

    from evals.datasets import load_dataset
    from evals.evaluators import resolve_answer_passed

    artifact_path = Path("experiments/8a583dad5615_20261210T142321Z.json")
    if not artifact_path.exists():
        pytest.skip("Gitignored frozen test artifact not present in CI")

    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    by_id = {ex.id: ex for ex in load_dataset(Path("evals/datasets/fastapi_qa_test.jsonl"))}
    fr_v1 = FactRecallEvaluator()

    facts_passed = 0
    facts_total = 0
    judge_routed_total = 0
    answerable_count = 0
    for row in artifact["results"]:
        ex = by_id[row["example_id"]]
        if ex.must_refuse:
            continue
        answerable_count += 1
        score = fr_v1.evaluate(ex, _make_result(row["answer"]))
        scores_by_metric = {s["metric"]: s for s in row["scores"]}
        if "fact_recall" in scores_by_metric:
            assert score.passed == scores_by_metric["fact_recall"]["passed"]
            assert score.score == scores_by_metric["fact_recall"]["score"]
        if ex.score_mode == ScoreMode.FACTS:
            facts_total += 1
            ap = resolve_answer_passed(
                ex.score_mode,
                fact_passed=score.passed,
                judge_passed=None,
            )
            assert ap == row["answer_passed"]
            if ap:
                facts_passed += 1
        else:
            judge_routed_total += 1

    assert answerable_count == 9
    assert facts_total == 7
    assert facts_passed == 4
    assert judge_routed_total == 2
    # Frozen test total = 4/7 facts-mode + 2/2 judge-routed = 6/9
    assert facts_passed + judge_routed_total == 6

