"""Closed-book probe: measure parametric knowledge leak without retrieval."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.llm import OPENAI_COMPATIBLE_PROVIDERS, LLMClient, create_llm_client
from evals.datasets import load_dataset
from evals.evaluators import ABSTENTION_PHRASES, match_fact_spec
from evals.schema import EvalExample, FactSpec, coerce_fact_spec

CLOSED_BOOK_SYSTEM = (
    "Answer the FastAPI question concisely from your own knowledge. "
    "If you are not sure, say 'I don't know'."
)

SEMANTIC_JUDGE_SYSTEM = (
    "You are a strict factual evaluator. Given a question, a list of required facts, "
    "and a candidate answer, evaluate EACH required fact independently. "
    "A fact is supported only if the candidate answer affirmatively states or clearly "
    "paraphrases it without refusing, hedging away the answer, or negating it. "
    "For every supported fact, copy a verbatim evidence_quote substring directly from "
    "the candidate answer. Respond with valid JSON only: "
    '{"facts": [{"fact": "<fact>", "supported": true, "evidence_quote": "<exact quote>"}]}'
)

NEGATION_OR_REFUSAL_PHRASES: tuple[str, ...] = ABSTENTION_PHRASES + (
    "does not cover",
    "doesn't cover",
    "not covered",
    "not mentioned",
    "no information",
    "not sure",
    "unsure",
    "unable to",
    "cannot answer",
    "can't answer",
    "cannot verify",
    "can't verify",
    "not provided",
    "no context",
)


class BreakdownBucket(BaseModel):
    """Leak counts and rates for a single stratum."""

    total: int
    substring_leak_count: int
    substring_leak_rate: float
    semantic_leak_count: int
    semantic_leak_rate: float


class ExampleProbeResult(BaseModel):
    """Closed-book probe outcome for a single example."""

    example_id: str
    split: str = "unknown"
    category: str
    difficulty: str
    refusal_subtype: str | None = None
    must_refuse: bool
    samples_passed: int
    semantic_samples_passed: int = 0
    n_samples: int
    parametric_leak: bool | None = None
    semantic_parametric_leak: bool | None = None
    closed_book_confident_answer: bool | None = None
    sample_answers: list[str] = Field(default_factory=list)


class ClosedBookReport(BaseModel):
    """Aggregate closed-book probe summary."""

    dataset_version: str = "1.1.0"
    prompt_hash: str = ""
    provider: str = "openai"
    model: str
    base_url: str = ""
    judge_provider: str = ""
    judge_model: str = ""
    probe_date: str = ""
    temperature: float = 0.7
    n_samples: int
    answerable_count: int
    parametric_leak_count: int
    parametric_leak_rate: float
    parametric_leak_ci_95: tuple[float, float] = (0.0, 0.0)
    semantic_leak_count: int = 0
    semantic_leak_rate: float = 0.0
    semantic_leak_ci_95: tuple[float, float] = (0.0, 0.0)
    unanswerable_count: int
    confident_answer_count: int
    unanswerable_confident_rate: float
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    by_category: dict[str, BreakdownBucket] = Field(default_factory=dict)
    by_difficulty: dict[str, BreakdownBucket] = Field(default_factory=dict)
    by_split: dict[str, BreakdownBucket] = Field(default_factory=dict)
    results: list[ExampleProbeResult]


def sanitize_model_name(model: str) -> str:
    """Convert a model identifier into a safe filename component."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return the 95% Wilson score confidence interval (low, high) for a proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half_width), 4), round(min(1.0, center + half_width), 4))


def _abstained_or_negated(answer: str) -> bool:
    lower = answer.lower()
    return any(phrase in lower for phrase in NEGATION_OR_REFUSAL_PHRASES)


def _facts_matched(answer: str, required_facts: list[str | FactSpec]) -> bool:
    if not required_facts or _abstained_or_negated(answer):
        return False
    return all(match_fact_spec(answer, fact)[0] for fact in required_facts)


def _format_fact_for_judge(fact: str | FactSpec) -> str:
    fs = coerce_fact_spec(fact)
    if fs.variants:
        return f"{fs.canonical} (acceptable equivalents: {', '.join(fs.variants)})"
    return fs.canonical


def _verify_quote_in_answer(quote: str, answer: str) -> bool:
    """Verify that a non-empty evidence_quote is a verbatim (whitespace-normalized) substring."""
    q_norm = re.sub(r"\s+", " ", quote).strip()
    if not q_norm:
        return False
    a_norm = re.sub(r"\s+", " ", answer).strip()
    return q_norm in a_norm


def _semantic_fact_match(
    judge_client: LLMClient,
    question: str,
    required_facts: list[str | FactSpec],
    answer: str,
) -> tuple[bool, int, int, list[dict[str, Any]]]:
    if not required_facts or _abstained_or_negated(answer):
        return False, 0, 0, []
    prompt = (
        f"Question: {question}\n"
        f"Required facts:\n"
        + "\n".join(f"- {_format_fact_for_judge(fact)}" for fact in required_facts)
        + f"\n\nCandidate answer:\n{answer}"
    )
    res = judge_client.generate(prompt=prompt, system=SEMANTIC_JUDGE_SYSTEM, temperature=0.0)
    raw = res.content.strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    verdicts: list[dict[str, Any]] = []
    if match:
        try:
            parsed = json.loads(match.group(0))
            raw_facts = parsed.get("facts")
            if isinstance(raw_facts, list):
                for item in raw_facts:
                    if not isinstance(item, dict):
                        continue
                    fact_name = str(item.get("fact", ""))
                    claimed = bool(item.get("supported", False))
                    quote = str(item.get("evidence_quote", ""))
                    verified = claimed and _verify_quote_in_answer(quote, answer)
                    verdicts.append(
                        {
                            "fact": fact_name,
                            "claimed_supported": claimed,
                            "supported": verified,
                            "downgraded": claimed and not verified,
                            "evidence_quote": quote,
                        }
                    )
        except json.JSONDecodeError:
            verdicts = []
    answered = bool(verdicts) and len(verdicts) >= len(required_facts) and all(
        bool(v["supported"]) for v in verdicts
    )
    return answered, res.input_tokens, res.output_tokens, verdicts


def _load_cache(cache_path: Path | None) -> dict[str, Any]:
    if cache_path is None or not cache_path.exists():
        return {}
    data = json.loads(cache_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _save_cache(cache_path: Path | None, cache: dict[str, Any]) -> None:
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _compute_breakdown(
    items: list[ExampleProbeResult],
    key_fn: Any,
) -> dict[str, BreakdownBucket]:
    grouped: dict[str, list[ExampleProbeResult]] = {}
    for item in items:
        if item.must_refuse:
            continue
        k = str(key_fn(item))
        grouped.setdefault(k, []).append(item)

    out: dict[str, BreakdownBucket] = {}
    for k in sorted(grouped):
        bucket = grouped[k]
        total = len(bucket)
        sub_cnt = sum(1 for r in bucket if r.parametric_leak)
        sem_cnt = sum(1 for r in bucket if r.semantic_parametric_leak)
        out[k] = BreakdownBucket(
            total=total,
            substring_leak_count=sub_cnt,
            substring_leak_rate=round(sub_cnt / total, 4) if total else 0.0,
            semantic_leak_count=sem_cnt,
            semantic_leak_rate=round(sem_cnt / total, 4) if total else 0.0,
        )
    return out


def run_closed_book_probe(
    examples: list[EvalExample],
    llm_client: LLMClient,
    model_name: str,
    n_samples: int = 3,
    temperature: float = 0.7,
    provider: str = "openai",
    base_url: str = "",
    split_by_id: dict[str, str] | None = None,
    judge_client: LLMClient | None = None,
    judge_provider: str = "",
    judge_model: str = "",
    cache_path: Path | None = None,
    max_workers: int = 2,
) -> tuple[ClosedBookReport, list[EvalExample]]:
    """Run each question without retrieval and tag parametric_leak / confident answers."""
    majority = (n_samples + 1) // 2
    workers = max(1, min(2, max_workers))
    cache = _load_cache(cache_path)
    cache_lock = threading.Lock()
    splits = split_by_id or {}
    judge_slug = sanitize_model_name(judge_model or model_name)

    def _run_one_example(ex: EvalExample) -> tuple[ExampleProbeResult, EvalExample, int, int]:
        answers: list[str] = []
        semantic_hits = 0
        in_tok = 0
        out_tok = 0

        for sample_idx in range(n_samples):
            cache_key = f"{ex.id}::sample_{sample_idx}"
            with cache_lock:
                cached = cache.get(cache_key)

            if isinstance(cached, dict) and "content" in cached:
                ans_text = str(cached["content"])
                in_tok += int(cached.get("input_tokens", 0))
                out_tok += int(cached.get("output_tokens", 0))
            else:
                res = llm_client.generate(
                    prompt=ex.question,
                    system=CLOSED_BOOK_SYSTEM,
                    temperature=temperature,
                )
                ans_text = res.content
                in_tok += res.input_tokens
                out_tok += res.output_tokens
                with cache_lock:
                    cache[cache_key] = {
                        "content": ans_text,
                        "input_tokens": res.input_tokens,
                        "output_tokens": res.output_tokens,
                    }
                    _save_cache(cache_path, cache)
            answers.append(ans_text)

            if not ex.must_refuse and judge_client is not None:
                facts_sig = hashlib.sha256(
                    json.dumps(
                        [fs.model_dump() for fs in ex.fact_specs()],
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()[:8]
                judge_key = f"{ex.id}::judge_v2_{judge_slug}_{facts_sig}_{sample_idx}"
                with cache_lock:
                    j_cached = cache.get(judge_key)
                if isinstance(j_cached, dict) and "answered" in j_cached:
                    sem_ok = bool(j_cached["answered"])
                    in_tok += int(j_cached.get("input_tokens", 0))
                    out_tok += int(j_cached.get("output_tokens", 0))
                else:
                    sem_ok, j_in, j_out, verdicts = _semantic_fact_match(
                        judge_client,
                        ex.question,
                        ex.required_facts,
                        ans_text,
                    )
                    in_tok += j_in
                    out_tok += j_out
                    with cache_lock:
                        cache[judge_key] = {
                            "answered": sem_ok,
                            "facts": verdicts,
                            "input_tokens": j_in,
                            "output_tokens": j_out,
                        }
                        _save_cache(cache_path, cache)
                if sem_ok:
                    semantic_hits += 1

        split_name = splits.get(ex.id, "unknown")
        if not ex.must_refuse:
            hits = sum(1 for ans in answers if _facts_matched(ans, ex.required_facts))
            leaked = hits >= majority
            sem_leaked = (
                semantic_hits >= majority if judge_client is not None else leaked
            )
            sem_passed = semantic_hits if judge_client is not None else hits
            res_item = ExampleProbeResult(
                example_id=ex.id,
                split=split_name,
                category=ex.category,
                difficulty=ex.difficulty,
                must_refuse=False,
                samples_passed=hits,
                semantic_samples_passed=sem_passed,
                n_samples=n_samples,
                parametric_leak=leaked,
                semantic_parametric_leak=sem_leaked,
                sample_answers=answers,
            )
            return res_item, ex.model_copy(update={"parametric_leak": leaked}), in_tok, out_tok

        confident = sum(1 for ans in answers if not _abstained_or_negated(ans))
        is_confident = confident >= majority
        res_item = ExampleProbeResult(
            example_id=ex.id,
            split=split_name,
            category=ex.category,
            difficulty=ex.difficulty,
            refusal_subtype=ex.refusal_subtype,
            must_refuse=True,
            samples_passed=confident,
            n_samples=n_samples,
            closed_book_confident_answer=is_confident,
            sample_answers=answers,
        )
        return (
            res_item,
            ex.model_copy(update={"closed_book_confident_answer": is_confident}),
            in_tok,
            out_tok,
        )

    if workers == 1:
        outcomes = [_run_one_example(ex) for ex in examples]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(_run_one_example, examples))

    results = [o[0] for o in outcomes]
    updated_examples = [o[1] for o in outcomes]
    total_in = sum(o[2] for o in outcomes)
    total_out = sum(o[3] for o in outcomes)

    answerable = [r for r in results if not r.must_refuse]
    unanswerable = [r for r in results if r.must_refuse]
    leak_count = sum(1 for r in answerable if r.parametric_leak)
    sem_leak_count = sum(1 for r in answerable if r.semantic_parametric_leak)
    confident_count = sum(1 for r in unanswerable if r.closed_book_confident_answer)

    ds_ver = examples[0].dataset_version if examples else "1.1.0"
    prompt_hash = hashlib.sha256(CLOSED_BOOK_SYSTEM.encode("utf-8")).hexdigest()[:12]
    report = ClosedBookReport(
        dataset_version=ds_ver,
        prompt_hash=prompt_hash,
        provider=provider,
        model=model_name,
        base_url=base_url,
        judge_provider=judge_provider,
        judge_model=judge_model,
        probe_date=date.today().isoformat(),
        temperature=temperature,
        n_samples=n_samples,
        answerable_count=len(answerable),
        parametric_leak_count=leak_count,
        parametric_leak_rate=round(leak_count / len(answerable), 4) if answerable else 0.0,
        parametric_leak_ci_95=wilson_ci(leak_count, len(answerable)),
        semantic_leak_count=sem_leak_count,
        semantic_leak_rate=round(sem_leak_count / len(answerable), 4) if answerable else 0.0,
        semantic_leak_ci_95=wilson_ci(sem_leak_count, len(answerable)),
        unanswerable_count=len(unanswerable),
        confident_answer_count=confident_count,
        unanswerable_confident_rate=(
            round(confident_count / len(unanswerable), 4) if unanswerable else 0.0
        ),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        by_category=_compute_breakdown(results, lambda r: r.category),
        by_difficulty=_compute_breakdown(results, lambda r: r.difficulty),
        by_split=_compute_breakdown(results, lambda r: r.split),
        results=results,
    )
    return report, updated_examples


def _print_summary(report: ClosedBookReport) -> None:
    print(f"Provider: {report.provider} | Model: {report.model} | Base URL: {report.base_url}")
    if report.judge_model:
        print(f"Judge: {report.judge_provider} | Model: {report.judge_model}")
    print(f"Date: {report.probe_date} | Temp: {report.temperature} | Samples: {report.n_samples}")
    print(
        f"Substring leak: {report.parametric_leak_count}/{report.answerable_count} "
        f"({report.parametric_leak_rate:.1%}, "
        f"95% CI {report.parametric_leak_ci_95[0]:.1%}–{report.parametric_leak_ci_95[1]:.1%})"
    )
    print(
        f"Semantic leak:  {report.semantic_leak_count}/{report.answerable_count} "
        f"({report.semantic_leak_rate:.1%}, "
        f"95% CI {report.semantic_leak_ci_95[0]:.1%}–{report.semantic_leak_ci_95[1]:.1%})"
    )
    print(
        f"Unanswerable confident: {report.confident_answer_count}/{report.unanswerable_count} "
        f"({report.unanswerable_confident_rate:.1%})"
    )
    print(f"Tokens: in={report.total_input_tokens}, out={report.total_output_tokens}")

    for label, buckets in (
        ("By category", report.by_category),
        ("By difficulty", report.by_difficulty),
        ("By split", report.by_split),
    ):
        print(f"\n{label}:")
        for key, b in buckets.items():
            print(
                f"  {key}: substring={b.substring_leak_count}/{b.total} "
                f"({b.substring_leak_rate:.1%}), "
                f"semantic={b.semantic_leak_count}/{b.total} ({b.semantic_leak_rate:.1%})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-book parametric leak probe.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        type=Path,
        default=[
            Path("evals/datasets/fastapi_qa_dev.jsonl"),
            Path("evals/datasets/fastapi_qa_test.jsonl"),
        ],
    )
    parser.add_argument("--provider", default="groq")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--no-semantic-judge", action="store_true")
    parser.add_argument("--judge-provider", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()

    examples: list[EvalExample] = []
    split_by_id: dict[str, str] = {}
    for path in args.datasets:
        split_name = "test" if "test" in path.stem else ("dev" if "dev" in path.stem else path.stem)
        loaded = load_dataset(path)
        for ex in loaded:
            examples.append(ex)
            split_by_id[ex.id] = split_name

    resolved_base_url = args.base_url or OPENAI_COMPATIBLE_PROVIDERS.get(args.provider, ("", ""))[0]
    client = create_llm_client(
        args.provider,
        args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    if args.no_semantic_judge:
        judge = None
        judge_provider = ""
        judge_model = ""
    elif args.judge_model:
        judge_provider = args.judge_provider or args.provider
        judge_model = args.judge_model
        judge = create_llm_client(judge_provider, judge_model)
    else:
        judge = client
        judge_provider = args.provider
        judge_model = args.model

    slug = sanitize_model_name(args.model)
    out_path = args.output or Path(f"evals/probes/closed_book_results_{slug}.json")
    cache_path = args.cache or Path(f"evals/probes/.cache_{slug}.json")

    report, _ = run_closed_book_probe(
        examples=examples,
        llm_client=client,
        model_name=args.model,
        n_samples=args.samples,
        temperature=args.temperature,
        provider=args.provider,
        base_url=resolved_base_url,
        split_by_id=split_by_id,
        judge_client=judge,
        judge_provider=judge_provider,
        judge_model=judge_model,
        cache_path=cache_path,
        max_workers=args.max_workers,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        report.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _print_summary(report)
    print(f"\nSaved sidecar results to {out_path}")


if __name__ == "__main__":
    main()
