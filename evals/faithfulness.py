"""From-scratch atomic-claim faithfulness evaluator with substring quote verification."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.llm import LLMClient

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
    "For every 'supported' claim, copy a verbatim evidence_quote substring directly from "
    "the contexts. Respond with valid JSON only: "
    '{"verdicts": [{"claim": "<claim>", "verdict": "supported|unsupported|contradicted", '
    '"evidence_quote": "<verbatim quote from contexts>"}]}'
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
    status: Literal["scored", "na"] = "scored"
    score: float | None = None
    claim_count: int = 0
    supported_count: int = 0
    downgraded_count: int = 0
    claims: list[ClaimVerdict] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


def _quote_in_contexts(quote: str, contexts: list[str]) -> bool:
    q_norm = re.sub(r"\s+", " ", quote).strip()
    if not q_norm:
        return False
    combined = re.sub(r"\s+", " ", "\n\n".join(contexts)).strip()
    return q_norm in combined


def _extract_json(raw: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", raw.strip(), re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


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

    decomp_res = judge_client.generate(
        prompt=f"Question: {query}\n\nAnswer:\n{answer}",
        system=CLAIM_DECOMPOSE_SYSTEM,
        temperature=0.0,
    )
    in_tok = decomp_res.input_tokens
    out_tok = decomp_res.output_tokens
    decomp_json = _extract_json(decomp_res.content)
    raw_claims = decomp_json.get("claims", [])
    claims = (
        [str(c).strip() for c in raw_claims if str(c).strip()]
        if isinstance(raw_claims, list)
        else []
    )

    if not claims:
        return FaithfulnessResult(
            example_id=example_id,
            status="scored",
            score=1.0,
            claim_count=0,
            supported_count=0,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    ctx_block = "\n\n---\n\n".join(contexts)
    verify_prompt = (
        f"Source contexts:\n{ctx_block}\n\nClaims to verify:\n"
        + "\n".join(f"- {c}" for c in claims)
    )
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
    supported = sum(1 for cv in claim_verdicts if cv.verdict == "supported")
    downgraded_cnt = sum(1 for cv in claim_verdicts if cv.downgraded)
    score = round(supported / total, 4) if total > 0 else 0.0
    return FaithfulnessResult(
        example_id=example_id,
        status="scored",
        score=score,
        claim_count=total,
        supported_count=supported,
        downgraded_count=downgraded_cnt,
        claims=claim_verdicts,
        input_tokens=in_tok,
        output_tokens=out_tok,
    )
