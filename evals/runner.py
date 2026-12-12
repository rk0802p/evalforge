"""Reproducible evaluation runner with test-split guard and config-hashed reports."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import EvalConfig, compute_corpus_sha256, estimate_cost_usd, load_config
from app.corpus import DEFAULT_DOCS_DIR, chunk_corpus
from app.llm import LLMClient, create_llm_client
from app.rag import DEFAULT_PROMPTS_DIR, RAGPipeline
from app.vector_store import FAISSVectorStore, create_embedder
from evals.datasets import load_dataset
from evals.evaluators import (
    BidirectionalRefusalEvaluator,
    EvalScore,
    Evaluator,
    FactRecallEvaluator,
    LatencyCostEvaluator,
    SchemaCitationEvaluator,
    SecretPIIEvaluator,
    compute_latency_percentiles,
    match_fact_spec,
    resolve_answer_passed,
)
from evals.faithfulness import score_faithfulness
from evals.judge import PINNED_JUDGE_MODEL, PINNED_JUDGE_PROVIDER, AnswerJudgeEvaluator
from evals.schema import EvalExample, ScoreMode, Split


class ExampleRunResult(BaseModel):
    """Per-example output and evaluator scores."""

    example_id: str
    query: str
    answer: str
    refused: bool = False
    cited_section_ids: list[str] = Field(default_factory=list)
    retrieved_section_ids: list[str] = Field(default_factory=list)
    retrieved_contexts: list[str] = Field(default_factory=list)
    schema_valid: bool = True
    answer_passed: bool | None = None
    judge_passed: bool | None = None
    fact_passed: bool | None = None
    judge_fact_agree: bool | None = None
    page_recall_in_context_at_5: float | None = None
    context_support: bool | None = None
    faithfulness_score: float | None = None
    faithfulness_status: str | None = None
    faithfulness_claims_count: int | None = None
    faithfulness_supported_count: int | None = None
    faithfulness_downgraded_count: int | None = None
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    judge_cost_usd: float = 0.0
    scores: list[EvalScore]
    latency_ms: float
    retry_count: int = 0
    backoff_wait_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class ExperimentReport(BaseModel):
    """Full reproducible experiment artifact saved to /experiments."""

    dataset_version: str = "1.1.0"
    prompt_hash: str = ""
    corpus_sha256: str = ""
    git_sha: str = ""
    config_hash: str
    run_hash: str
    config: EvalConfig
    chunking_strategy: str = ""
    chunker_params: dict[str, int | str] = Field(default_factory=dict)
    split: Split
    test_split_warning: bool = False
    dataset_path: str
    timestamp_utc: str
    judge_provider: str | None = None
    judge_model: str | None = None
    matcher_version: str = "v1"
    summary: dict[str, float]
    results: list[ExampleRunResult]


def get_git_sha() -> str:
    """Return current HEAD commit SHA, or empty string if unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def enforce_split_guard(examples: list[EvalExample], requested_split: Split) -> bool:
    """Refuse to run on test examples unless requested_split == Split.TEST."""
    has_test_examples = any(ex.split == Split.TEST for ex in examples)
    if has_test_examples and requested_split != Split.TEST:
        raise PermissionError(
            "Refusing to evaluate on test-split examples without explicit '--split test'. "
            "Use the dev split for iteration to prevent test-set leakage."
        )
    return requested_split == Split.TEST and has_test_examples


def run_evaluation(
    config: EvalConfig,
    examples: list[EvalExample],
    pipeline: RAGPipeline,
    evaluators: list[Evaluator],
    dataset_path: str,
    requested_split: Split = Split.DEV,
    prompt_bytes: bytes = b"",
    dataset_bytes: bytes = b"",
    experiments_dir: Path = Path("experiments"),
    *,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    faithfulness_client: LLMClient | None = None,
    judge_provider: str | None = None,
    judge_model: str | None = None,
    matcher_version: str | None = None,
) -> tuple[ExperimentReport, Path]:
    """Run the RAG pipeline on all examples, score outputs, and save JSON artifact."""
    test_warning = enforce_split_guard(examples, requested_split)
    if test_warning:
        print(
            "WARNING: Running evaluation on LOCKED TEST SPLIT. "
            "Record this run and do not iterate on test failures.",
            file=sys.stderr,
        )

    results: list[ExampleRunResult] = []
    metric_totals: dict[str, list[float]] = {
        ev.name: [] for ev in evaluators if ev.name != "latency_cost"
    }
    fact_scores_strict: list[float] = []
    fact_passes_strict: list[bool] = []
    fact_coverage_vals: list[float] = []
    must_refuse_passes: list[bool] = []
    answerable_false_refusals: list[bool] = []
    schema_invalid_json = 0
    schema_empty_answer = 0
    schema_ungrounded_citation = 0
    schema_other_failure = 0
    latencies: list[float] = []
    total_retries = 0
    total_backoff_ms = 0.0
    total_in = 0
    total_out = 0
    total_judge_in = 0
    total_judge_out = 0
    total_judge_cost = 0.0
    eff_judge_provider = judge_provider or ""
    eff_judge_model = judge_model or ""
    answer_passed_vals: list[bool] = []
    judge_fact_agreements: list[bool] = []
    faithfulness_scores: list[float] = []
    faithfulness_errors = 0
    has_judge_evaluator = any(ev.name == "answer_judge" for ev in evaluators)
    page_recalls: list[float] = []
    context_supports: list[bool] = []

    for example in examples:
        rag_result = pipeline.answer(example.question)
        scores = [ev.evaluate(example, rag_result) for ev in evaluators]
        fact_passed_val: bool | None = None
        judge_passed_val: bool | None = None
        ex_judge_in = 0
        ex_judge_out = 0
        ex_judge_cost = 0.0
        for s in scores:
            if s.metric == "latency_cost":
                continue
            if s.metric == "answer_judge":
                if s.status == "scored":
                    judge_passed_val = s.passed
                if s.score is not None:
                    metric_totals[s.metric].append(s.score)
                ex_judge_in += int(s.metadata.get("input_tokens", 0))
                ex_judge_out += int(s.metadata.get("output_tokens", 0))
                ex_judge_cost += float(s.metadata.get("estimated_cost_usd", 0.0))
                if not eff_judge_model and s.metadata.get("judge_model"):
                    eff_judge_model = str(s.metadata["judge_model"])
                if not eff_judge_provider and s.metadata.get("judge_provider"):
                    eff_judge_provider = str(s.metadata["judge_provider"])
                continue
            if s.metric == "fact_recall":
                fact_passed_val = s.passed
                if example.must_refuse or s.status == "na":
                    if (
                        not example.must_refuse
                        and "interpretation_coverage" in s.metadata
                    ):
                        fact_coverage_vals.append(float(s.metadata["interpretation_coverage"]))
                    continue
                if (
                    example.score_mode == ScoreMode.FACTS
                    and s.score is not None
                    and s.passed is not None
                ):
                    fact_scores_strict.append(s.score)
                    fact_passes_strict.append(s.passed)
                    metric_totals[s.metric].append(s.score)
                elif s.score is not None:
                    fact_coverage_vals.append(s.score)
                continue
            if s.score is not None:
                metric_totals[s.metric].append(s.score)
            if s.metric == "schema_citation" and s.passed is False:
                reason_low = s.reason.lower()
                if not rag_result.schema_valid:
                    schema_invalid_json += 1
                elif not rag_result.answer.strip():
                    schema_empty_answer += 1
                elif "ungrounded citations" in reason_low:
                    schema_ungrounded_citation += 1
                else:
                    schema_other_failure += 1
            elif s.metric == "abstention_accuracy":
                if example.must_refuse:
                    must_refuse_passes.append(bool(s.passed))
                else:
                    answerable_false_refusals.append(bool(s.metadata.get("false_refusal", False)))

        answer_passed = resolve_answer_passed(
            example.score_mode,
            fact_passed=fact_passed_val,
            judge_passed=judge_passed_val,
        )
        if not example.must_refuse and answer_passed is not None:
            answer_passed_vals.append(answer_passed)
        strict_fact_passed = (
            fact_passed_val
            if not example.must_refuse and example.score_mode != ScoreMode.JUDGE_ONLY
            else None
        )
        judge_fact_agree_val = (
            (judge_passed_val == strict_fact_passed)
            if judge_passed_val is not None and strict_fact_passed is not None
            else None
        )
        if judge_fact_agree_val is not None:
            judge_fact_agreements.append(judge_fact_agree_val)

        faith_score_val: float | None = None
        faith_status_val: str | None = None
        faith_claims_cnt: int | None = None
        faith_supp_cnt: int | None = None
        faith_dg_cnt: int | None = None
        if faithfulness_client is not None:
            f_res = score_faithfulness(
                faithfulness_client,
                example.question,
                rag_result.answer,
                [item.chunk.text for item in rag_result.retrieved_chunks],
                refused=rag_result.refused,
                example_id=example.id,
            )
            faith_score_val = f_res.score
            faith_status_val = f_res.status
            faith_claims_cnt = f_res.claim_count
            faith_supp_cnt = f_res.supported_count
            faith_dg_cnt = f_res.downgraded_count
            ex_judge_in += f_res.input_tokens
            ex_judge_out += f_res.output_tokens
            if eff_judge_model:
                ex_judge_cost += estimate_cost_usd(
                    eff_judge_model, f_res.input_tokens, f_res.output_tokens
                )
            if f_res.status == "scored" and f_res.score is not None:
                faithfulness_scores.append(f_res.score)
            elif f_res.status == "error":
                faithfulness_errors += 1

        total_judge_in += ex_judge_in
        total_judge_out += ex_judge_out
        total_judge_cost += ex_judge_cost
        page_recall_val: float | None = None
        ctx_support_val: bool | None = None
        if not example.must_refuse:
            gold_pages = {sid.split("#", 1)[0] for sid in example.gold_section_ids}
            if gold_pages:
                seen_pages: list[str] = []
                for item in rag_result.retrieved_chunks:
                    for sid in item.chunk.section_ids:
                        p = sid.split("#", 1)[0]
                        if p not in seen_pages:
                            seen_pages.append(p)
                page_recall_val = round(
                    len(gold_pages & set(seen_pages[:5])) / len(gold_pages), 4
                )
                page_recalls.append(page_recall_val)
            specs = example.fact_specs()
            if specs:
                combined_ctx = "\n\n".join(c.chunk.text for c in rag_result.retrieved_chunks)
                ctx_support_val = all(match_fact_spec(combined_ctx, fs)[0] for fs in specs)
                context_supports.append(ctx_support_val)
        latencies.append(rag_result.latency_ms)
        total_retries += rag_result.retry_count
        total_backoff_ms += rag_result.backoff_wait_ms
        total_in += rag_result.input_tokens
        total_out += rag_result.output_tokens
        results.append(
            ExampleRunResult(
                example_id=example.id,
                query=example.question,
                answer=rag_result.answer,
                refused=rag_result.refused,
                cited_section_ids=rag_result.cited_section_ids,
                retrieved_section_ids=[
                    sid for item in rag_result.retrieved_chunks for sid in item.chunk.section_ids
                ],
                retrieved_contexts=[item.chunk.text for item in rag_result.retrieved_chunks],
                schema_valid=rag_result.schema_valid,
                answer_passed=answer_passed,
                judge_passed=judge_passed_val,
                fact_passed=strict_fact_passed,
                judge_fact_agree=judge_fact_agree_val,
                page_recall_in_context_at_5=page_recall_val,
                context_support=ctx_support_val,
                faithfulness_score=faith_score_val,
                faithfulness_status=faith_status_val,
                faithfulness_claims_count=faith_claims_cnt,
                faithfulness_supported_count=faith_supp_cnt,
                faithfulness_downgraded_count=faith_dg_cnt,
                judge_input_tokens=ex_judge_in,
                judge_output_tokens=ex_judge_out,
                judge_cost_usd=round(ex_judge_cost, 8),
                scores=scores,
                latency_ms=rag_result.latency_ms,
                retry_count=rag_result.retry_count,
                backoff_wait_ms=rag_result.backoff_wait_ms,
                input_tokens=rag_result.input_tokens,
                output_tokens=rag_result.output_tokens,
            )
        )

    p50_ms, p95_ms = compute_latency_percentiles(latencies)
    summary: dict[str, float] = {
        metric: round(sum(vals) / len(vals), 4) if vals else 0.0
        for metric, vals in metric_totals.items()
    }
    if fact_passes_strict:
        summary["fact_recall_all_facts_pass_rate"] = round(
            sum(1 for p in fact_passes_strict if p) / len(fact_passes_strict), 4
        )
    if fact_coverage_vals:
        summary["fact_coverage_avg"] = round(
            sum(fact_coverage_vals) / len(fact_coverage_vals), 4
        )
    if must_refuse_passes:
        summary["refusal_recall"] = round(
            sum(1 for p in must_refuse_passes if p) / len(must_refuse_passes), 4
        )
    if answerable_false_refusals:
        summary["false_refusal_rate"] = round(
            sum(1 for fr in answerable_false_refusals if fr) / len(answerable_false_refusals), 4
        )
    if page_recalls:
        summary["page_recall_in_context@5"] = round(sum(page_recalls) / len(page_recalls), 4)
    if context_supports:
        summary["context_support_rate"] = round(
            sum(1 for cs in context_supports if cs) / len(context_supports), 4
        )
    summary["schema_invalid_json_count"] = float(schema_invalid_json)
    summary["schema_empty_answer_count"] = float(schema_empty_answer)
    summary["schema_ungrounded_citation_count"] = float(schema_ungrounded_citation)
    summary["schema_other_failure_count"] = float(schema_other_failure)
    summary["latency_p50_ms"] = p50_ms
    summary["latency_p95_ms"] = p95_ms
    summary["total_retry_count"] = float(total_retries)
    summary["total_backoff_wait_ms"] = round(total_backoff_ms, 2)
    summary["total_input_tokens"] = float(total_in)
    summary["total_output_tokens"] = float(total_out)
    summary["total_cost_usd"] = estimate_cost_usd(config.model, total_in, total_out)
    if answer_passed_vals:
        passed_cnt = sum(1 for p in answer_passed_vals if p)
        summary["answer_passed_count"] = float(passed_cnt)
        summary["answer_eligible_count"] = float(len(answer_passed_vals))
        summary["answer_passed_rate"] = round(passed_cnt / len(answer_passed_vals), 4)
    if judge_fact_agreements:
        agreed_cnt = sum(1 for a in judge_fact_agreements if a)
        summary["judge_fact_agreed_count"] = float(agreed_cnt)
        summary["judge_fact_compared_count"] = float(len(judge_fact_agreements))
        summary["judge_fact_agreement_rate"] = round(
            agreed_cnt / len(judge_fact_agreements), 4
        )
    if faithfulness_client is not None:
        summary["faithfulness"] = (
            round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
            if faithfulness_scores
            else 0.0
        )
        summary["faithfulness_scored_count"] = float(len(faithfulness_scores))
        summary["faithfulness_error_count"] = float(faithfulness_errors)
    if (
        has_judge_evaluator
        or faithfulness_client is not None
        or total_judge_in > 0
        or total_judge_out > 0
    ):
        rounded_judge_cost = round(total_judge_cost, 8)
        summary["judge_input_tokens"] = float(total_judge_in)
        summary["judge_output_tokens"] = float(total_judge_out)
        summary["judge_cost_usd"] = rounded_judge_cost
        summary["total_cost_with_judge_usd"] = round(
            summary["total_cost_usd"] + rounded_judge_cost, 8
        )
    import hashlib

    now = datetime.now(UTC)
    norm_prompt_bytes = prompt_bytes.replace(b"\r\n", b"\n")
    norm_dataset_bytes = dataset_bytes.replace(b"\r\n", b"\n")
    corpus_sha = compute_corpus_sha256(docs_dir)
    run_hash = config.run_hash(norm_prompt_bytes, norm_dataset_bytes, corpus_sha256=corpus_sha)
    ds_ver = examples[0].dataset_version if examples else "1.1.0"
    prompt_hash = hashlib.sha256(norm_prompt_bytes).hexdigest()[:12] if norm_prompt_bytes else ""
    eff_matcher_version = matcher_version
    if eff_matcher_version is None:
        for ev in evaluators:
            mv = getattr(ev, "matcher_version", None)
            if isinstance(mv, str):
                eff_matcher_version = mv
                break
    if eff_matcher_version is None:
        eff_matcher_version = "v1"

    report = ExperimentReport(
        dataset_version=ds_ver,
        prompt_hash=prompt_hash,
        corpus_sha256=corpus_sha,
        git_sha=get_git_sha(),
        config_hash=config.config_hash,
        run_hash=run_hash,
        config=config,
        chunking_strategy=config.chunking_strategy,
        chunker_params={
            "strategy": config.chunking_strategy,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "retriever_k": config.retriever_k,
        },
        split=requested_split,
        test_split_warning=test_warning,
        dataset_path=dataset_path,
        timestamp_utc=now.isoformat(),
        judge_provider=eff_judge_provider or None,
        judge_model=eff_judge_model or None,
        matcher_version=eff_matcher_version,
        summary=summary,
        results=results,
    )

    experiments_dir.mkdir(parents=True, exist_ok=True)
    slug = now.strftime("%Y%m%dT%H%M%SZ")
    out_path = experiments_dir / f"{run_hash}_{slug}.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8", newline="\n")
    return report, out_path


def compute_noise_floor_summary(report_paths: list[Path]) -> dict[str, Any]:
    """Compute mean/SD of answer_passed, per-example flip frequencies, and hash checks."""
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in report_paths]
    config_hashes = list(dict.fromkeys(str(r.get("config_hash", "")) for r in reports))
    run_hashes = list(dict.fromkeys(str(r.get("run_hash", "")) for r in reports))

    run_summaries: list[dict[str, Any]] = []
    rates: list[float] = []
    counts: list[int] = []
    per_ex_verdicts: dict[str, list[bool]] = {}
    per_ex_answers: dict[str, list[str]] = {}

    for p, rep in zip(report_paths, reports, strict=True):
        summary = rep.get("summary", {})
        eligible = int(summary.get("answer_eligible_count", 0))
        passed_cnt = int(summary.get("answer_passed_count", 0))
        rate = float(
            summary.get(
                "answer_passed_rate",
                (passed_cnt / eligible) if eligible else 0.0,
            )
        )
        rates.append(rate)
        counts.append(passed_cnt)
        run_summaries.append(
            {
                "path": str(p),
                "config_hash": rep.get("config_hash", ""),
                "run_hash": rep.get("run_hash", ""),
                "answer_passed_count": passed_cnt,
                "answer_eligible_count": eligible,
                "answer_passed_rate": round(rate, 4),
                "faithfulness": summary.get("faithfulness"),
                "total_cost_with_judge_usd": summary.get("total_cost_with_judge_usd"),
            }
        )
        for row in rep.get("results", []):
            eid = str(row["example_id"])
            per_ex_answers.setdefault(eid, []).append(str(row.get("answer", "")))
            ap = row.get("answer_passed")
            if ap is not None:
                per_ex_verdicts.setdefault(eid, []).append(bool(ap))

    n_runs = len(reports)
    per_example_flips: dict[str, dict[str, Any]] = {}
    flaky_ids: list[str] = []
    for eid, verdicts in per_ex_verdicts.items():
        p_cnt = sum(1 for v in verdicts if v)
        f_cnt = len(verdicts) - p_cnt
        is_flaky = len(set(verdicts)) > 1
        if is_flaky:
            flaky_ids.append(eid)
        per_example_flips[eid] = {
            "pass_count": p_cnt,
            "fail_count": f_cnt,
            "total_runs": len(verdicts),
            "flaky": is_flaky,
            "pass_rate": round(p_cnt / len(verdicts), 4) if verdicts else 0.0,
        }

    exact_stable_cnt = sum(
        1 for answers in per_ex_answers.values() if len(set(answers)) == 1
    )
    rate_mean = round(statistics.mean(rates), 4) if rates else 0.0
    rate_sd = round(statistics.stdev(rates), 4) if len(rates) > 1 else 0.0
    count_mean = round(statistics.mean(counts), 4) if counts else 0.0
    count_sd = round(statistics.stdev(counts), 4) if len(counts) > 1 else 0.0

    return {
        "n_runs": n_runs,
        "config_hashes": config_hashes,
        "config_hash_identical": len(config_hashes) == 1 and n_runs > 0,
        "run_hashes": run_hashes,
        "run_hash_identical": len(run_hashes) == 1 and n_runs > 0,
        "answer_passed_rate_mean": rate_mean,
        "answer_passed_rate_sd": rate_sd,
        "answer_passed_count_mean": count_mean,
        "answer_passed_count_sd": count_sd,
        "flaky_count": len(flaky_ids),
        "answerable_count": len(per_ex_verdicts),
        "flaky_ids": sorted(flaky_ids),
        "exact_text_stability_count": exact_stable_cnt,
        "total_examples": len(per_ex_answers),
        "per_example_flips": per_example_flips,
        "run_summaries": run_summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run evalforge evaluation pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/groq_dev_v3.yaml"))
    parser.add_argument(
        "--split",
        type=Split,
        choices=list(Split),
        default=Split.DEV,
        help="Dataset split to evaluate (must explicitly pass '--split test' for test set).",
    )
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    parser.add_argument(
        "--with-judge",
        action="store_true",
        help="Enable pinned AnswerJudgeEvaluator on judge_only / facts_plus_judge examples.",
    )
    parser.add_argument(
        "--judge-all-answerable",
        action="store_true",
        help="Score every answerable example with AnswerJudgeEvaluator (implies --with-judge).",
    )
    parser.add_argument(
        "--with-faithfulness",
        action="store_true",
        help="Enable atomic-claim score_faithfulness on non-refused answers.",
    )
    parser.add_argument("--judge-provider", default=PINNED_JUDGE_PROVIDER)
    parser.add_argument("--judge-model", default=PINNED_JUDGE_MODEL)
    parser.add_argument(
        "--matcher-version",
        choices=["v1", "v2"],
        default="v1",
        help="Fact matcher normalization version (default: v1 frozen).",
    )
    args = parser.parse_args()

    dataset_path = args.dataset or (
        Path("evals/datasets/fastapi_qa_test.jsonl")
        if args.split == Split.TEST
        else Path("evals/datasets/fastapi_qa_dev.jsonl")
    )

    config = load_config(args.config)
    examples = load_dataset(dataset_path)
    chunks = chunk_corpus(
        docs_dir=args.docs_dir,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        strategy=config.chunking_strategy,
    )

    embedder = create_embedder(
        provider=config.embedding_provider,
        model=config.embedding_model,
    )
    store = FAISSVectorStore(embedder=embedder)
    store.add(chunks)
    llm_client = create_llm_client(
        config.provider,
        config.model,
        base_url=config.base_url,
        api_key_env=config.api_key_env,
    )
    pipeline = RAGPipeline(config=config, vector_store=store, llm_client=llm_client)
    evaluators: list[Evaluator] = [
        SchemaCitationEvaluator(),
        SecretPIIEvaluator(),
        BidirectionalRefusalEvaluator(),
        FactRecallEvaluator(matcher_version=args.matcher_version),
        LatencyCostEvaluator(config=config),
    ]
    faithfulness_client: LLMClient | None = None
    judge_provider_used: str | None = None
    judge_model_used: str | None = None
    use_judge = args.with_judge or args.judge_all_answerable
    if use_judge or args.with_faithfulness:
        judge_client = create_llm_client(args.judge_provider, args.judge_model)
        judge_provider_used = args.judge_provider
        judge_model_used = args.judge_model
        if use_judge:
            evaluators.append(
                AnswerJudgeEvaluator(
                    judge_client=judge_client,
                    judge_model=args.judge_model,
                    judge_provider=args.judge_provider,
                    score_all_answerable=args.judge_all_answerable,
                )
            )
        if args.with_faithfulness:
            faithfulness_client = judge_client

    prompt_path = DEFAULT_PROMPTS_DIR / f"{config.prompt_version}.txt"
    report, out_path = run_evaluation(
        config=config,
        examples=examples,
        pipeline=pipeline,
        evaluators=evaluators,
        dataset_path=str(dataset_path),
        requested_split=args.split,
        prompt_bytes=prompt_path.read_bytes(),
        dataset_bytes=dataset_path.read_bytes(),
        experiments_dir=args.experiments_dir,
        docs_dir=args.docs_dir,
        faithfulness_client=faithfulness_client,
        judge_provider=judge_provider_used,
        judge_model=judge_model_used,
    )
    print(f"Saved report [{report.run_hash}] -> {out_path}")
    print(f"Summary: {report.summary}")


if __name__ == "__main__":
    main()
