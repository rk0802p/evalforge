"""From-scratch atomic-claim faithfulness evaluator with substring quote verification."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.config import estimate_cost_usd
from app.llm import LLMClient, OpenAIClient, create_llm_client
from evals.evaluators import quote_in_contexts

CLAIM_DECOMPOSE_SYSTEM = (
    "Decompose the given answer into a list of short, self-contained atomic factual claims. "
    "Respond with valid JSON only: "
    '{"claims": ["<claim 1>", "<claim 2>"]}'
)

CLAIM_VERIFY_SYSTEM = (
    "You are a strict faithfulness verifier. Given source contexts and a list of atomic claims, "
    "judge each claim strictly against ONLY the source contexts:\n"
    "- 'supported': directly stated in the contexts\n"
    "- 'contradicted': directly contradicted by the contexts\n"
    "- 'unsupported': not stated or cannot be verified from the contexts\n"
    "For every 'supported' claim, copy a verbatim evidence_quote substring (<= 25 words) "
    "directly from the contexts. Respond with valid JSON only: "
    '{"verdicts": [{"claim": "<claim>", "verdict": "supported|unsupported|contradicted", '
    '"evidence_quote": "<verbatim quote <= 25 words>"}]}'
)


class ClaimVerdict(BaseModel):
    """Per-claim faithfulness verdict with code-verified evidence quote."""

    claim: str
    verdict: Literal["supported", "unsupported", "contradicted"]
    claimed_verdict: str
    evidence_quote: str = ""
    downgraded: bool = False


class FaithfulnessResult(BaseModel):
    """Per-example faithfulness score and claim-level breakdown."""

    example_id: str = ""
    status: Literal["scored", "na", "error"] = "scored"
    score: float | None = None
    claim_count: int = 0
    supported_count: int = 0
    claimed_supported_count: int = 0
    downgraded_count: int = 0
    claims: list[ClaimVerdict] = Field(default_factory=list)
    error_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class ClaimListSchema(BaseModel):
    """Structured schema for atomic claim decomposition."""

    claims: list[str]


class ClaimVerdictItemSchema(BaseModel):
    """Structured schema for one verified claim."""

    claim: str
    verdict: Literal["supported", "unsupported", "contradicted"]
    evidence_quote: str


class ClaimVerdictListSchema(BaseModel):
    """Structured schema for claim verification response."""

    verdicts: list[ClaimVerdictItemSchema]


def json_schema_response_format(name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Build an OpenAI-compatible strict json_schema response_format payload."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": schema,
        },
    }


_json_schema_response_format = json_schema_response_format


DECOMPOSE_RESPONSE_FORMAT = _json_schema_response_format(
    "claim_list",
    {
        "type": "object",
        "properties": {"claims": {"type": "array", "items": {"type": "string"}}},
        "required": ["claims"],
        "additionalProperties": False,
    },
)

VERIFY_RESPONSE_FORMAT = _json_schema_response_format(
    "claim_verdicts",
    {
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string"},
                        "verdict": {
                            "type": "string",
                            "enum": ["supported", "unsupported", "contradicted"],
                        },
                        "evidence_quote": {"type": "string"},
                    },
                    "required": ["claim", "verdict", "evidence_quote"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["verdicts"],
        "additionalProperties": False,
    },
)


def _quote_in_contexts(quote: str, contexts: list[str]) -> bool:
    return quote_in_contexts(quote, contexts)


def extract_json(raw: str) -> dict[str, Any]:
    """Extract the first JSON object from a raw LLM response string."""
    match = re.search(r"\{.*\}", raw.strip(), re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


_extract_json = extract_json


def score_faithfulness(
    judge_client: LLMClient,
    query: str,
    answer: str,
    contexts: list[str],
    *,
    refused: bool = False,
    example_id: str = "",
) -> FaithfulnessResult:
    """Decompose answer into atomic claims and verify each against retrieved contexts."""
    if refused or not answer.strip():
        return FaithfulnessResult(example_id=example_id, status="na", score=None)

    in_tok = 0
    out_tok = 0
    claims: list[str] = []
    last_error = ""
    for _attempt in range(2):
        if isinstance(judge_client, OpenAIClient):
            decomp_res = judge_client.generate(
                prompt=f"Question: {query}\n\nAnswer:\n{answer}",
                system=CLAIM_DECOMPOSE_SYSTEM,
                temperature=0.0,
                max_tokens=2048,
                response_format=DECOMPOSE_RESPONSE_FORMAT,
            )
        else:
            decomp_res = judge_client.generate(
                prompt=f"Question: {query}\n\nAnswer:\n{answer}",
                system=CLAIM_DECOMPOSE_SYSTEM,
                temperature=0.0,
            )
        in_tok += decomp_res.input_tokens
        out_tok += decomp_res.output_tokens
        decomp_json = _extract_json(decomp_res.content)
        if not decomp_json:
            last_error = (
                f"Invalid JSON (finish_reason={decomp_res.finish_reason!r}): "
                f"{decomp_res.content[:120]!r}"
            )
            continue
        raw_claims = decomp_json.get("claims", [])
        if isinstance(raw_claims, list):
            claims = [str(c).strip() for c in raw_claims if str(c).strip()]
        if claims:
            break
        last_error = f"Empty claims list (finish_reason={decomp_res.finish_reason!r})."

    if not claims:
        return FaithfulnessResult(
            example_id=example_id,
            status="error",
            score=None,
            error_reason=last_error or "Empty or invalid claim decomposition after retry.",
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    ctx_block = "\n\n---\n\n".join(contexts)
    verify_prompt = (
        f"Source contexts:\n{ctx_block}\n\nClaims to verify:\n"
        + "\n".join(f"- {c}" for c in claims)
    )
    if isinstance(judge_client, OpenAIClient):
        verify_res = judge_client.generate(
            prompt=verify_prompt,
            system=CLAIM_VERIFY_SYSTEM,
            temperature=0.0,
            max_tokens=2048,
            response_format=VERIFY_RESPONSE_FORMAT,
        )
    else:
        verify_res = judge_client.generate(
            prompt=verify_prompt,
            system=CLAIM_VERIFY_SYSTEM,
            temperature=0.0,
        )
    in_tok += verify_res.input_tokens
    out_tok += verify_res.output_tokens
    verify_json = _extract_json(verify_res.content)
    raw_verdicts = verify_json.get("verdicts", [])

    claim_verdicts: list[ClaimVerdict] = []
    if isinstance(raw_verdicts, list):
        for item in raw_verdicts:
            if not isinstance(item, dict):
                continue
            c_text = str(item.get("claim", ""))
            raw_v = str(item.get("verdict", "unsupported")).strip().lower()
            if raw_v not in {"supported", "unsupported", "contradicted"}:
                raw_v = "unsupported"
            quote = str(item.get("evidence_quote", ""))
            downgraded = False
            final_v: Literal["supported", "unsupported", "contradicted"]
            if raw_v == "supported":
                if _quote_in_contexts(quote, contexts):
                    final_v = "supported"
                else:
                    final_v = "unsupported"
                    downgraded = True
            elif raw_v == "contradicted":
                final_v = "contradicted"
            else:
                final_v = "unsupported"
            claim_verdicts.append(
                ClaimVerdict(
                    claim=c_text,
                    verdict=final_v,
                    claimed_verdict=raw_v,
                    evidence_quote=quote,
                    downgraded=downgraded,
                )
            )

    total = len(claim_verdicts)
    if total == 0:
        return FaithfulnessResult(
            example_id=example_id,
            status="error",
            score=None,
            error_reason="Empty or invalid claim verification output.",
            input_tokens=in_tok,
            output_tokens=out_tok,
        )
    supported = sum(1 for cv in claim_verdicts if cv.verdict == "supported")
    claimed_supported = sum(1 for cv in claim_verdicts if cv.claimed_verdict == "supported")
    downgraded_cnt = sum(1 for cv in claim_verdicts if cv.downgraded)
    score = round(supported / total, 4)
    return FaithfulnessResult(
        example_id=example_id,
        status="scored",
        score=score,
        claim_count=total,
        supported_count=supported,
        claimed_supported_count=claimed_supported,
        downgraded_count=downgraded_cnt,
        claims=claim_verdicts,
        input_tokens=in_tok,
        output_tokens=out_tok,
    )


def _rank_with_ties(values: list[float]) -> list[float]:
    """Compute 1-based average ranks with tie handling."""
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def compute_spearman_non_tied(
    ours_vals: list[float],
    ragas_vals: list[float],
) -> dict[str, float | int]:
    """Compute Spearman rho on non-tied rows (excluding pairs where both == 1.0)."""
    non_tied = [
        (o, g)
        for o, g in zip(ours_vals, ragas_vals, strict=True)
        if not (o == 1.0 and g == 1.0)
    ]
    n = len(non_tied)
    if n < 2:
        return {"n_non_tied": n, "rho": 0.0}
    rx = _rank_with_ties([p[0] for p in non_tied])
    ry = _rank_with_ties([p[1] for p in non_tied])
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den_x = sum((a - mx) ** 2 for a in rx) ** 0.5
    den_y = sum((b - my) ** 2 for b in ry) ** 0.5
    rho = (num / (den_x * den_y)) if den_x > 0.0 and den_y > 0.0 else 0.0
    return {"n_non_tied": n, "rho": round(rho, 4)}


def score_saved_report_faithfulness(
    report_path: Path,
    *,
    judge_client: LLMClient | None = None,
    judge_provider: str = "gemini",
    judge_model: str = "models/gemini-3.1-flash-lite",
) -> dict[str, Any]:
    """Read-only faithfulness scoring over saved answers/contexts in an experiment artifact."""
    data = json.loads(report_path.read_text(encoding="utf-8"))
    client = judge_client or create_llm_client(judge_provider, judge_model)
    per_example: list[FaithfulnessResult] = []
    scored_vals: list[float] = []
    n_na = 0
    n_err = 0
    total_claims = 0
    total_supported = 0
    total_downgraded = 0
    in_tok = 0
    out_tok = 0

    for row in data.get("results", []):
        res = score_faithfulness(
            client,
            str(row.get("query", "")),
            str(row.get("answer", "")),
            [str(c) for c in row.get("retrieved_contexts", [])],
            refused=bool(row.get("refused", False)),
            example_id=str(row.get("example_id", "")),
        )
        per_example.append(res)
        in_tok += res.input_tokens
        out_tok += res.output_tokens
        if res.status == "scored" and res.score is not None:
            scored_vals.append(res.score)
            total_claims += res.claim_count
            total_supported += res.supported_count
            total_downgraded += res.downgraded_count
        elif res.status == "na":
            n_na += 1
        else:
            n_err += 1

    mean_score = round(sum(scored_vals) / len(scored_vals), 4) if scored_vals else 0.0
    judge_cost = estimate_cost_usd(judge_model, in_tok, out_tok)
    return {
        "source_report": str(report_path),
        "run_hash": data.get("run_hash", ""),
        "config_hash": data.get("config_hash", ""),
        "split": data.get("split", ""),
        "judge_provider": judge_provider,
        "judge_model": judge_model,
        "n_total": len(per_example),
        "n_scored": len(scored_vals),
        "n_refusal_na": n_na,
        "error_count": n_err,
        "faithfulness_mean": mean_score,
        "claim_count": total_claims,
        "supported_count": total_supported,
        "downgraded_count": total_downgraded,
        "judge_input_tokens": in_tok,
        "judge_output_tokens": out_tok,
        "judge_cost_usd": judge_cost,
        "results": [r.model_dump() for r in per_example],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only atomic-claim faithfulness scoring for a saved experiment artifact."
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--judge-provider", default="gemini")
    parser.add_argument("--judge-model", default="models/gemini-3.1-flash-lite")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    summary = score_saved_report_faithfulness(
        args.report,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(
        f"Faithfulness [{summary['judge_provider']} / {summary['judge_model']}] "
        f"mean={summary['faithfulness_mean']:.4f} (scored={summary['n_scored']}, "
        f"na={summary['n_refusal_na']}, errors={summary['error_count']}, "
        f"claims={summary['supported_count']}/{summary['claim_count']}, "
        f"downgraded={summary['downgraded_count']}, cost=${summary['judge_cost_usd']:.6f})"
    )


if __name__ == "__main__":
    main()
