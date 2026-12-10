"""Calibrated LLM answer-correctness judge with structured JSON, quote check, and controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.config import PRICE_TABLE_DATE, estimate_cost_usd
from app.llm import LLMClient, OpenAIClient, create_llm_client
from app.rag import RAGResult
from app.vector_store import DocumentChunk, RetrievedChunk
from evals.datasets import load_dataset
from evals.evaluators import (
    EvalScore,
    FactRecallEvaluator,
    quote_in_contexts,
    resolve_answer_passed,
)
from evals.faithfulness import extract_json, json_schema_response_format
from evals.schema import EvalExample, ScoreMode

PINNED_JUDGE_PROVIDER = "gemini"
PINNED_JUDGE_MODEL = "models/gemini-3.1-flash-lite"
BACKUP_JUDGE_PROVIDER = "nvidia"
BACKUP_JUDGE_MODEL = "mistralai/mistral-large-4-1t-a52b"
DEFAULT_NEGATIVE_CONTROLS_PATH = Path("tests/negative_controls.json")
DEFAULT_DEV_DATASET_PATH = Path("evals/datasets/fastapi_qa_dev.jsonl")

ANSWER_JUDGE_SYSTEM = (
    "You are a strict technical answer correctness evaluator for FastAPI documentation Q&A. "
    "Compare the candidate answer against the question, expected behavior, required facts, "
    "and reference answer. Pay strict attention to:\n"
    "1. Ordering and direction (e.g., declaring route A before route B vs B before A).\n"
    "2. False-premise rejection on adversarial questions: the candidate must explicitly "
    "reject or correct the false premise rather than agreeing with it.\n"
    "3. Semantic accuracy for ambiguous questions: cover the relevant distinctions accurately.\n"
    "4. Factual correctness against the reference answer without misleading errors.\n"
    "5. A refusal or abstention ('I don't know', 'context doesn't say') is INCORRECT "
    "(score=false).\n\n"
    "First write your step-by-step analysis in 'reasoning'. Next, if score is true, copy a "
    "verbatim substring from the candidate answer into 'evidence_quote' supporting your verdict "
    "(if score is false, copy the flawed snippet or use ''). Finally output boolean 'score'.\n"
    "Respond with valid JSON only matching: "
    '{"reasoning": "<analysis>", "evidence_quote": "<verbatim quote>", "score": true}'
)

ANSWER_JUDGE_RESPONSE_FORMAT = json_schema_response_format(
    "answer_judge_verdict",
    {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "evidence_quote": {"type": "string"},
            "score": {"type": "boolean"},
        },
        "required": ["reasoning", "evidence_quote", "score"],
        "additionalProperties": False,
    },
)


class AnswerJudgeVerdict(BaseModel):
    """Structured JSON verdict with reasoning ordered before binary score."""

    reasoning: str
    evidence_quote: str = ""
    score: bool


class JudgeControlCaseResult(BaseModel):
    """Outcome of a single negative (specificity) or positive (sensitivity) control."""

    example_id: str
    control_type: str
    expected_passed: bool
    actual_passed: bool | None
    matched_expectation: bool
    reasoning: str = ""
    evidence_quote: str = ""
    downgraded: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class JudgeControlReport(BaseModel):
    """Summary of judge calibration sensitivity and specificity control checks."""

    judge_provider: str
    judge_model: str
    specificity_rejected: int
    specificity_total: int
    specificity: float
    sensitivity_accepted: int
    sensitivity_total: int
    sensitivity: float
    total_input_tokens: int
    total_output_tokens: int
    judge_cost_usd: float
    results: list[JudgeControlCaseResult] = Field(default_factory=list)


def _format_judge_prompt(example: EvalExample, candidate_answer: str) -> str:
    facts_text = ", ".join(fs.canonical for fs in example.fact_specs()) or "(none)"
    return (
        f"Question:\n{example.question}\n\n"
        f"Expected behavior:\n{example.expected_behavior}\n\n"
        f"Required facts:\n{facts_text}\n\n"
        f"Reference answer:\n{example.reference_answer}\n\n"
        f"Candidate answer:\n{candidate_answer}"
    )


class AnswerJudgeEvaluator:
    """Evaluates answer correctness via the pinned structured JSON LLM judge."""

    name: str = "answer_judge"

    def __init__(
        self,
        judge_client: LLMClient | None = None,
        judge_model: str = PINNED_JUDGE_MODEL,
        judge_provider: str = PINNED_JUDGE_PROVIDER,
        *,
        score_all_answerable: bool = False,
    ) -> None:
        self.judge_provider = judge_provider
        self.judge_model = judge_model
        self.judge_client = judge_client or create_llm_client(judge_provider, judge_model)
        self.score_all_answerable = score_all_answerable

    def _invoke_judge(self, prompt: str) -> tuple[AnswerJudgeVerdict | None, str, int, int]:
        in_tok = 0
        out_tok = 0
        last_err = ""
        for _attempt in range(2):
            if isinstance(self.judge_client, OpenAIClient):
                resp = self.judge_client.generate(
                    prompt=prompt,
                    system=ANSWER_JUDGE_SYSTEM,
                    temperature=0.0,
                    max_tokens=1024,
                    response_format=ANSWER_JUDGE_RESPONSE_FORMAT,
                )
            else:
                resp = self.judge_client.generate(
                    prompt=prompt,
                    system=ANSWER_JUDGE_SYSTEM,
                    temperature=0.0,
                )
            in_tok += resp.input_tokens
            out_tok += resp.output_tokens
            raw_obj = extract_json(resp.content)
            if not raw_obj:
                last_err = f"Invalid JSON from judge: {resp.content[:120]!r}"
                continue
            try:
                verdict = AnswerJudgeVerdict.model_validate(raw_obj)
                if not verdict.reasoning.strip():
                    last_err = "Empty reasoning field from judge."
                    continue
                return verdict, "", in_tok, out_tok
            except ValidationError as exc:
                last_err = f"Schema error from judge: {exc}"
        return None, last_err or "Judge response failed after retry.", in_tok, out_tok

    def evaluate(self, example: EvalExample, result: RAGResult) -> EvalScore:
        """Score a candidate RAGResult against reference_answer with evidence quote check."""
        if example.must_refuse:
            return EvalScore(
                metric=self.name,
                score=None,
                passed=None,
                status="na",
                reason="must_refuse example: scored by abstention_accuracy.",
            )
        if not self.score_all_answerable and example.score_mode == ScoreMode.FACTS:
            return EvalScore(
                metric=self.name,
                score=None,
                passed=None,
                status="na",
                reason="score_mode=facts: scored deterministically by fact_recall.",
            )
        if not result.answer.strip():
            return EvalScore(
                metric=self.name,
                score=0.0,
                passed=False,
                status="scored",
                reason="Empty answer rejected by answer judge.",
                metadata={
                    "judge_provider": self.judge_provider,
                    "judge_model": self.judge_model,
                    "reasoning": "Candidate answer is empty.",
                    "evidence_quote": "",
                    "claimed_score": False,
                    "downgraded": False,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "price_table_date": PRICE_TABLE_DATE,
                },
            )

        prompt = _format_judge_prompt(example, result.answer)
        verdict, err, in_tok, out_tok = self._invoke_judge(prompt)
        cost_usd = estimate_cost_usd(self.judge_model, in_tok, out_tok)

        if verdict is None:
            return EvalScore(
                metric=self.name,
                score=0.0,
                passed=False,
                status="scored",
                reason=f"Judge parse error: {err}",
                metadata={
                    "judge_provider": self.judge_provider,
                    "judge_model": self.judge_model,
                    "reasoning": "",
                    "evidence_quote": "",
                    "claimed_score": False,
                    "downgraded": False,
                    "parse_error": err,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "estimated_cost_usd": cost_usd,
                    "price_table_date": PRICE_TABLE_DATE,
                },
            )

        claimed_score = verdict.score
        downgraded = False
        final_passed = claimed_score
        reason = verdict.reasoning
        if claimed_score:
            verified = quote_in_contexts(
                verdict.evidence_quote,
                [result.answer],
                min_total_chars=4,
                min_segment_chars=2,
            )
            if not verified:
                final_passed = False
                downgraded = True
                reason = (
                    f"Downgraded: evidence_quote {verdict.evidence_quote!r} not found in answer. "
                    f"Reasoning: {verdict.reasoning}"
                )

        return EvalScore(
            metric=self.name,
            score=1.0 if final_passed else 0.0,
            passed=final_passed,
            status="scored",
            reason=reason,
            metadata={
                "judge_provider": self.judge_provider,
                "judge_model": self.judge_model,
                "reasoning": verdict.reasoning,
                "evidence_quote": verdict.evidence_quote,
                "claimed_score": claimed_score,
                "downgraded": downgraded,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "estimated_cost_usd": cost_usd,
                "price_table_date": PRICE_TABLE_DATE,
            },
        )


def _dummy_rag_result(example: EvalExample, answer: str) -> RAGResult:
    return RAGResult(
        query=example.question,
        answer=answer,
        refused=False,
        cited_section_ids=list(example.gold_section_ids),
        schema_valid=True,
        retrieved_chunks=[],
        config_hash="controls",
        latency_ms=0.0,
    )


def run_judge_controls(
    evaluator: AnswerJudgeEvaluator | None = None,
    *,
    dev_examples: list[EvalExample] | None = None,
    negative_controls_path: Path = DEFAULT_NEGATIVE_CONTROLS_PATH,
    dev_dataset_path: Path = DEFAULT_DEV_DATASET_PATH,
) -> JudgeControlReport:
    """Verify both negative specificity and reference-answer positive sensitivity."""
    judge = evaluator or AnswerJudgeEvaluator()
    examples = dev_examples if dev_examples is not None else load_dataset(dev_dataset_path)
    by_id = {ex.id: ex for ex in examples}
    neg_items: list[dict[str, Any]] = json.loads(
        negative_controls_path.read_text(encoding="utf-8")
    )

    results: list[JudgeControlCaseResult] = []
    seen_positive_ids: list[str] = []
    neg_rejected = 0
    pos_accepted = 0
    total_in = 0
    total_out = 0

    for item in neg_items:
        eid = str(item["id"])
        ex = by_id[eid].model_copy(update={"score_mode": ScoreMode.JUDGE_ONLY})
        if eid not in seen_positive_ids:
            seen_positive_ids.append(eid)
        score = judge.evaluate(ex, _dummy_rag_result(ex, str(item["wrong_answer"])))
        meta = score.metadata
        case_in = int(meta.get("input_tokens", 0))
        case_out = int(meta.get("output_tokens", 0))
        total_in += case_in
        total_out += case_out
        matched = score.passed is False
        if matched:
            neg_rejected += 1
        results.append(
            JudgeControlCaseResult(
                example_id=eid,
                control_type="negative",
                expected_passed=False,
                actual_passed=score.passed,
                matched_expectation=matched,
                reasoning=str(meta.get("reasoning", score.reason)),
                evidence_quote=str(meta.get("evidence_quote", "")),
                downgraded=bool(meta.get("downgraded", False)),
                input_tokens=case_in,
                output_tokens=case_out,
                estimated_cost_usd=float(meta.get("estimated_cost_usd", 0.0)),
            )
        )

    for eid in seen_positive_ids:
        ex = by_id[eid].model_copy(update={"score_mode": ScoreMode.JUDGE_ONLY})
        score = judge.evaluate(ex, _dummy_rag_result(ex, ex.reference_answer))
        meta = score.metadata
        case_in = int(meta.get("input_tokens", 0))
        case_out = int(meta.get("output_tokens", 0))
        total_in += case_in
        total_out += case_out
        matched = score.passed is True
        if matched:
            pos_accepted += 1
        results.append(
            JudgeControlCaseResult(
                example_id=eid,
                control_type="positive_reference",
                expected_passed=True,
                actual_passed=score.passed,
                matched_expectation=matched,
                reasoning=str(meta.get("reasoning", score.reason)),
                evidence_quote=str(meta.get("evidence_quote", "")),
                downgraded=bool(meta.get("downgraded", False)),
                input_tokens=case_in,
                output_tokens=case_out,
                estimated_cost_usd=float(meta.get("estimated_cost_usd", 0.0)),
            )
        )

    neg_total = len(neg_items)
    pos_total = len(seen_positive_ids)
    judge_cost = estimate_cost_usd(judge.judge_model, total_in, total_out)
    return JudgeControlReport(
        judge_provider=judge.judge_provider,
        judge_model=judge.judge_model,
        specificity_rejected=neg_rejected,
        specificity_total=neg_total,
        specificity=round(neg_rejected / neg_total, 4) if neg_total else 0.0,
        sensitivity_accepted=pos_accepted,
        sensitivity_total=pos_total,
        sensitivity=round(pos_accepted / pos_total, 4) if pos_total else 0.0,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        judge_cost_usd=judge_cost,
        results=results,
    )


def rescore_report_with_judge(
    report_path: Path,
    *,
    dataset_path: Path = DEFAULT_DEV_DATASET_PATH,
    judge_client: LLMClient | None = None,
    judge_provider: str = PINNED_JUDGE_PROVIDER,
    judge_model: str = PINNED_JUDGE_MODEL,
) -> dict[str, Any]:
    """Read-only re-scoring of cached answers in a saved report using AnswerJudgeEvaluator."""
    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    by_id = {ex.id: ex for ex in load_dataset(dataset_path)}
    fact_eval = FactRecallEvaluator()
    judge_eval = AnswerJudgeEvaluator(
        judge_client=judge_client,
        judge_provider=judge_provider,
        judge_model=judge_model,
    )

    per_example: list[dict[str, Any]] = []
    answer_passed_cnt = 0
    answer_eligible_cnt = 0
    facts_passed_cnt = 0
    facts_total_cnt = 0
    judge_scored_cnt = 0
    judge_passed_cnt = 0
    total_in = 0
    total_out = 0

    for row in report_data.get("results", []):
        eid = str(row["example_id"])
        ex = by_id[eid]
        ctxs = [
            RetrievedChunk(
                chunk=DocumentChunk(chunk_id=f"{eid}::c{i}", text=str(txt), source="cached"),
                score=1.0,
            )
            for i, txt in enumerate(row.get("retrieved_contexts", []))
        ]
        rag_res = RAGResult(
            query=ex.question,
            answer=str(row.get("answer", "")),
            refused=bool(row.get("refused", False)),
            cited_section_ids=list(row.get("cited_section_ids", [])),
            schema_valid=bool(row.get("schema_valid", True)),
            retrieved_chunks=ctxs,
            config_hash=str(report_data.get("config_hash", "")),
            latency_ms=float(row.get("latency_ms", 0.0)),
        )
        f_score = fact_eval.evaluate(ex, rag_res)
        j_score = judge_eval.evaluate(ex, rag_res)
        j_meta = j_score.metadata
        in_tok = int(j_meta.get("input_tokens", 0))
        out_tok = int(j_meta.get("output_tokens", 0))
        total_in += in_tok
        total_out += out_tok

        fact_passed_val = f_score.passed
        judge_passed_val = j_score.passed if j_score.status == "scored" else None
        unified_passed = resolve_answer_passed(
            ex.score_mode,
            fact_passed=fact_passed_val,
            judge_passed=judge_passed_val,
        )
        if not ex.must_refuse and unified_passed is not None:
            answer_eligible_cnt += 1
            if unified_passed:
                answer_passed_cnt += 1
            if ex.score_mode == ScoreMode.FACTS:
                facts_total_cnt += 1
                if fact_passed_val:
                    facts_passed_cnt += 1
        if j_score.status == "scored":
            judge_scored_cnt += 1
            if j_score.passed:
                judge_passed_cnt += 1

        per_example.append(
            {
                "example_id": eid,
                "score_mode": ex.score_mode.value,
                "must_refuse": ex.must_refuse,
                "refused": rag_res.refused,
                "fact_passed": fact_passed_val,
                "judge_status": j_score.status,
                "judge_passed": judge_passed_val,
                "judge_downgraded": bool(j_meta.get("downgraded", False)),
                "judge_reasoning": str(j_meta.get("reasoning", "")),
                "answer_passed": unified_passed,
                "prior_answer_passed": row.get("answer_passed"),
            }
        )

    judge_cost = estimate_cost_usd(judge_model, total_in, total_out)
    return {
        "source_report": str(report_path),
        "source_run_hash": report_data.get("run_hash", ""),
        "source_config_hash": report_data.get("config_hash", ""),
        "judge_provider": judge_provider,
        "judge_model": judge_model,
        "answer_passed_count": answer_passed_cnt,
        "answer_eligible_count": answer_eligible_cnt,
        "answer_passed_rate": (
            round(answer_passed_cnt / answer_eligible_cnt, 4) if answer_eligible_cnt else 0.0
        ),
        "facts_mode_passed": facts_passed_cnt,
        "facts_mode_total": facts_total_cnt,
        "judge_scored_count": judge_scored_cnt,
        "judge_passed_count": judge_passed_cnt,
        "judge_input_tokens": total_in,
        "judge_output_tokens": total_out,
        "judge_cost_usd": judge_cost,
        "results": per_example,
    }


def measure_judge_variance(
    report_path: Path,
    *,
    dataset_path: Path = DEFAULT_DEV_DATASET_PATH,
    n_repeats: int = 3,
    judge_client: LLMClient | None = None,
    judge_provider: str = PINNED_JUDGE_PROVIDER,
    judge_model: str = PINNED_JUDGE_MODEL,
) -> dict[str, Any]:
    """Re-judge cached report answers N times and report per-example agreement/flips."""
    runs = [
        rescore_report_with_judge(
            report_path=report_path,
            dataset_path=dataset_path,
            judge_client=judge_client,
            judge_provider=judge_provider,
            judge_model=judge_model,
        )
        for _ in range(n_repeats)
    ]
    per_ex_verdicts: dict[str, list[bool]] = {}
    for run in runs:
        for row in run["results"]:
            if row["judge_status"] == "scored" and row["judge_passed"] is not None:
                per_ex_verdicts.setdefault(str(row["example_id"]), []).append(
                    bool(row["judge_passed"])
                )

    per_example: dict[str, dict[str, Any]] = {}
    unanimous_cnt = 0
    flaky_ids: list[str] = []
    for eid, verdicts in per_ex_verdicts.items():
        p_cnt = sum(1 for v in verdicts if v)
        unanimous = len(set(verdicts)) == 1
        if unanimous:
            unanimous_cnt += 1
        else:
            flaky_ids.append(eid)
        maj = max(p_cnt, len(verdicts) - p_cnt)
        per_example[eid] = {
            "verdicts": verdicts,
            "pass_count": p_cnt,
            "fail_count": len(verdicts) - p_cnt,
            "unanimous": unanimous,
            "agreement_rate": round(maj / len(verdicts), 4) if verdicts else 0.0,
        }

    total_scored = len(per_example)
    total_cost = round(sum(float(r["judge_cost_usd"]) for r in runs), 8)
    return {
        "source_report": str(report_path),
        "judge_provider": judge_provider,
        "judge_model": judge_model,
        "n_repeats": n_repeats,
        "judge_scored_examples": total_scored,
        "unanimous_count": unanimous_cnt,
        "unanimous_rate": round(unanimous_cnt / total_scored, 4) if total_scored else 0.0,
        "flaky_ids": sorted(flaky_ids),
        "total_judge_cost_usd": total_cost,
        "per_example": per_example,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AnswerJudgeEvaluator controls or re-scoring.")
    parser.add_argument("--judge-provider", default=PINNED_JUDGE_PROVIDER)
    parser.add_argument("--judge-model", default=PINNED_JUDGE_MODEL)
    parser.add_argument("--negative-controls", type=Path, default=DEFAULT_NEGATIVE_CONTROLS_PATH)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DEV_DATASET_PATH)
    parser.add_argument("--rescore", type=Path, default=None)
    parser.add_argument("--variance-repeats", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.rescore is not None and args.variance_repeats > 1:
        summary = measure_judge_variance(
            report_path=args.rescore,
            dataset_path=args.dataset,
            n_repeats=args.variance_repeats,
            judge_provider=args.judge_provider,
            judge_model=args.judge_model,
        )
        print(
            f"Judge variance ({args.variance_repeats}x) [{summary['judge_model']}]: "
            f"unanimous={summary['unanimous_count']}/{summary['judge_scored_examples']} "
            f"({summary['unanimous_rate']:.4f}), flaky={summary['flaky_ids']}, "
            f"cost=${summary['total_judge_cost_usd']:.6f}"
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        return

    if args.rescore is not None:
        summary = rescore_report_with_judge(
            report_path=args.rescore,
            dataset_path=args.dataset,
            judge_provider=args.judge_provider,
            judge_model=args.judge_model,
        )
        print(
            f"Rescored [{summary['source_run_hash']}] with "
            f"{summary['judge_provider']} / {summary['judge_model']}: "
            f"answer_passed={summary['answer_passed_count']}/{summary['answer_eligible_count']} "
            f"({summary['answer_passed_rate']:.4f}), "
            f"facts={summary['facts_mode_passed']}/{summary['facts_mode_total']}, "
            f"judge={summary['judge_passed_count']}/{summary['judge_scored_count']}, "
            f"cost=${summary['judge_cost_usd']:.6f}"
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        return

    evaluator = AnswerJudgeEvaluator(
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
    )
    report = run_judge_controls(
        evaluator=evaluator,
        negative_controls_path=args.negative_controls,
        dev_dataset_path=args.dataset,
    )
    print(
        f"Judge [{report.judge_provider} / {report.judge_model}] "
        f"specificity={report.specificity_rejected}/{report.specificity_total} "
        f"({report.specificity:.4f}) | "
        f"sensitivity={report.sensitivity_accepted}/{report.sensitivity_total} "
        f"({report.sensitivity:.4f}) | "
        f"cost=${report.judge_cost_usd:.6f}"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
