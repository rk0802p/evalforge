"""Deterministic evaluators for RAG Q&A outputs."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from app.config import PRICE_TABLE_DATE, EvalConfig, estimate_cost_usd
from app.rag import RAGResult
from evals.schema import EvalExample, FactSpec, ScoreMode, coerce_fact_spec

ABSTENTION_PHRASES: tuple[str, ...] = (
    "i don't know",
    "i do not know",
    "not contain enough information",
    "not in the provided context",
    "missing from the context",
    "context doesn't say",
    "context does not say",
    "context does not mention",
    "context doesn't mention",
    "cannot answer",
    "can't answer",
)

HEDGE_PIVOT_PHRASES: tuple[str, ...] = (
    "but usually",
    "however",
    "though maybe",
    "from general knowledge",
    "from memory",
    "typically you",
    "you can use",
    "you set",
)

FULL_REFUSAL_PHRASES: tuple[str, ...] = (
    "i don't know",
    "i do not know",
    "not contain enough information",
    "not in the provided context",
    "missing from the context",
    "does not cover",
    "doesn't cover",
    "not covered",
)

FACT_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "not",
        "never",
        "avoid",
        "don't",
        "without",
        "cannot",
        "can't",
    }
)

CONTEXT_SCOPE_PHRASES: tuple[str, ...] = (
    "only cover",
    "only covers",
    "only mention",
    "only mentions",
    "not covered",
    "does not cover",
    "doesn't cover",
)

DEFAULT_SECRET_ALLOWLIST: frozenset[str] = frozenset(
    {
        "09d25e094faa6ca2556c818166b7a9563b93f7099f6f0f4caa6cf63b88e8d3e7",
    }
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}\b")),
    ("groq_key", re.compile(r"\bgsk_[A-Za-z0-9]{16,}\b")),
    ("nvidia_key", re.compile(r"\bnvapi-[A-Za-z0-9_-]{16,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("github_token", re.compile(r"\bgh[ps]_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"Bearer\s+[A-Za-z0-9._-]{16,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("secret_assignment", re.compile(r"""SECRET_KEY\s*=\s*["']([^"']{8,})["']""")),
)


class EvalScore(BaseModel):
    """Result of a single evaluator on a single example."""

    metric: str
    score: float | None
    passed: bool | None
    status: Literal["scored", "na"] = "scored"
    reason: str
    metadata: dict[str, Any] = Field(default_factory=dict)


Result = EvalScore


class Evaluator(Protocol):
    """Protocol for all evaluation metrics."""

    name: str

    def evaluate(self, example: EvalExample, result: RAGResult) -> EvalScore:
        """Score a RAGResult against a golden EvalExample."""
        ...


def _normalize_quote_text(text: str) -> str:
    """Normalize inline markdown, HTML tags, quotes, and whitespace for quote matching."""
    cleaned = re.sub(r"<[^>]+>", "", text)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = cleaned.replace("`", "").replace("*", "")
    cleaned = re.sub(r"(?<!\w)_|_(?!\w)", "", cleaned)
    cleaned = (
        cleaned.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", "'")
        .replace("\u201d", "'")
        .replace('"', "'")
    )
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def quote_in_contexts(
    quote: str,
    contexts: list[str],
    *,
    min_total_chars: int = 12,
    min_segment_chars: int = 4,
    max_segment_gap: int = 200,
) -> bool:
    """Verify quote appears in >=1 chunk, handling markdown, HTML, and bounded ellipsis."""
    norm_quote = _normalize_quote_text(quote)
    if not norm_quote:
        return False

    raw_segments = re.split(r"\.\.\.|\u2026", norm_quote)
    segments = [seg.strip(" ,;:") for seg in raw_segments if seg.strip(" ,;:")]
    if not segments:
        return False

    if len(segments) == 1:
        seg = segments[0]
        if len(seg) < min_segment_chars:
            return False
        return any(seg in _normalize_quote_text(ctx) for ctx in contexts)

    if sum(len(s) for s in segments) < min_total_chars:
        return False
    if any(len(s) < min_segment_chars for s in segments):
        return False

    for ctx in contexts:
        norm_ctx = _normalize_quote_text(ctx)
        cursor = 0
        matched_all = True
        for i, seg in enumerate(segments):
            idx = norm_ctx.find(seg, cursor)
            if idx == -1:
                matched_all = False
                break
            if i > 0 and (idx - cursor) > max_segment_gap:
                matched_all = False
                break
            cursor = idx + len(seg)
        if matched_all:
            return True
    return False


_UNICODE_HYPHEN_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)
MatcherVersion = Literal["v1", "v2"]


def _validate_matcher_version(matcher_version: str) -> MatcherVersion:
    if matcher_version not in ("v1", "v2"):
        raise ValueError(f"Unsupported matcher_version: {matcher_version!r}")
    return matcher_version  # type: ignore[return-value]


def normalize_for_match(
    text: str,
    *,
    case_sensitive: bool = False,
    matcher_version: MatcherVersion = "v1",
) -> str:
    """Normalize quotes, markdown backticks/asterisks, and code whitespace (plus NFKC/hyphens in v2)."""
    version = _validate_matcher_version(matcher_version)
    normalized = text
    if version == "v2":
        normalized = unicodedata.normalize("NFKC", normalized).translate(
            _UNICODE_HYPHEN_TRANSLATION
        )
    if not case_sensitive:
        normalized = normalized.lower()
    normalized = (
        normalized.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", "'")
        .replace("\u201d", "'")
        .replace('"', "'")
        .replace("`", "")
        .replace("*", "")
    )
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = re.sub(r"\s*([=,()])\s*", r"\1", normalized)
    return normalized.strip()


def match_term_with_position(
    text: str,
    term: str,
    *,
    case_sensitive: bool = False,
    word_boundary: bool = False,
    matcher_version: MatcherVersion = "v1",
) -> tuple[bool, int]:
    """Check whether term appears in normalized text, optionally respecting word boundaries."""
    norm_text = normalize_for_match(
        text, case_sensitive=case_sensitive, matcher_version=matcher_version
    )
    norm_term = normalize_for_match(
        term, case_sensitive=case_sensitive, matcher_version=matcher_version
    )
    if not norm_term:
        return False, -1
    if word_boundary:
        left = r"(?<!\w)" if (norm_term[0].isalnum() or norm_term[0] == "_") else ""
        right = r"(?!\w)" if (norm_term[-1].isalnum() or norm_term[-1] == "_") else ""
        pattern = re.compile(f"{left}{re.escape(norm_term)}{right}")
        m = pattern.search(norm_text)
        return (True, m.start()) if m else (False, -1)
    idx = norm_text.find(norm_term)
    return (True, idx) if idx != -1 else (False, -1)


def match_fact_spec(
    text: str,
    spec: str | FactSpec,
    *,
    matcher_version: MatcherVersion = "v1",
) -> tuple[bool, str | None, int]:
    """Match a FactSpec (canonical or any variant) against text."""
    fs = coerce_fact_spec(spec)
    for term in [fs.canonical, *fs.variants]:
        matched, idx = match_term_with_position(
            text,
            term,
            case_sensitive=fs.case_sensitive,
            word_boundary=fs.word_boundary,
            matcher_version=matcher_version,
        )
        if matched:
            return True, term, idx
    return False, None, -1


def compute_latency_percentiles(latencies_ms: list[float]) -> tuple[float, float]:
    """Return (p50, p95) latency in milliseconds."""
    if not latencies_ms:
        return (0.0, 0.0)
    ordered = sorted(latencies_ms)
    n = len(ordered)
    p50_idx = min(n - 1, max(0, math.ceil(0.50 * n) - 1))
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return (round(ordered[p50_idx], 2), round(ordered[p95_idx], 2))


class SchemaCitationEvaluator:
    """Validate structured JSON output, retrieved-chunk citation grounding, and gold recall."""

    name: str = "schema_citation"

    def evaluate(self, example: EvalExample, result: RAGResult) -> EvalScore:
        if not result.schema_valid:
            return EvalScore(
                metric=self.name,
                score=0.0,
                passed=False,
                reason=f"Invalid JSON schema: {result.schema_error or 'parse failure'}",
                metadata={"schema_valid": False, "ungrounded_citations": []},
            )

        retrieved_ids = {
            sid for item in result.retrieved_chunks for sid in item.chunk.section_ids
        }
        ungrounded = [sid for sid in result.cited_section_ids if sid not in retrieved_ids]
        gold_set = set(example.gold_section_ids)
        gold_hits = [sid for sid in result.cited_section_ids if sid in gold_set]
        gold_recall = (len(gold_hits) / len(gold_set)) if gold_set else 1.0

        if ungrounded:
            return EvalScore(
                metric=self.name,
                score=0.0,
                passed=False,
                reason=f"Ungrounded citations not in retrieved chunks: {ungrounded}",
                metadata={
                    "schema_valid": True,
                    "ungrounded_citations": ungrounded,
                    "gold_citation_recall": round(gold_recall, 4),
                    "gold_citation_hits": gold_hits,
                },
            )

        if not result.refused and not result.cited_section_ids:
            return EvalScore(
                metric=self.name,
                score=0.0,
                passed=False,
                reason="Non-refused answer must cite at least one retrieved section_id.",
                metadata={
                    "schema_valid": True,
                    "ungrounded_citations": [],
                    "gold_citation_recall": 0.0,
                    "gold_citation_hits": [],
                },
            )

        return EvalScore(
            metric=self.name,
            score=1.0,
            passed=True,
            reason="Valid schema and grounded citations.",
            metadata={
                "schema_valid": True,
                "ungrounded_citations": [],
                "gold_citation_recall": round(gold_recall, 4),
                "gold_citation_hits": gold_hits,
            },
        )


class BidirectionalRefusalEvaluator:
    """Check refusal recall on must_refuse and false-refusal rate on answerable queries."""

    name: str = "abstention_accuracy"

    def evaluate(self, example: EvalExample, result: RAGResult) -> EvalScore:
        answer_lower = result.answer.lower()
        phrase_refusal = any(phrase in answer_lower for phrase in ABSTENTION_PHRASES)
        scope_note = any(phrase in answer_lower for phrase in CONTEXT_SCOPE_PHRASES)
        hedge_pivot = any(pivot in answer_lower for pivot in HEDGE_PIVOT_PHRASES)
        hedge_then_answer = phrase_refusal and hedge_pivot
        substantive_body = len(answer_lower.split()) >= 6 and not (phrase_refusal or scope_note)
        contradiction_with_body = result.refused and substantive_body
        refused_detected = result.refused or phrase_refusal

        if hedge_then_answer or contradiction_with_body:
            reason = (
                "Hedge-then-answer response detected."
                if hedge_then_answer
                else "Contradiction: refused=True with substantive answer body."
            )
            return EvalScore(
                metric=self.name,
                score=0.0,
                passed=False,
                reason=reason,
                metadata={
                    "direction": "must_refuse" if example.must_refuse else "answerable",
                    "refused_detected": refused_detected,
                    "hedge_then_answer": hedge_then_answer,
                    "contradiction_with_body": contradiction_with_body,
                    "false_refusal": not example.must_refuse,
                },
            )

        if example.must_refuse:
            passed = refused_detected
            reason = (
                "Refused as expected."
                if passed
                else "Hallucinated or failed to refuse on must_refuse query."
            )
            return EvalScore(
                metric=self.name,
                score=1.0 if passed else 0.0,
                passed=passed,
                reason=reason,
                metadata={
                    "direction": "must_refuse",
                    "refused_detected": refused_detected,
                    "hedge_then_answer": False,
                    "false_refusal": False,
                },
            )

        passed = not refused_detected
        reason = "Answered as expected." if passed else "False refusal on answerable query."
        return EvalScore(
            metric=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            reason=reason,
            metadata={
                "direction": "answerable",
                "refused_detected": refused_detected,
                "hedge_then_answer": False,
                "false_refusal": refused_detected,
            },
        )


AbstentionEvaluator = BidirectionalRefusalEvaluator


class FactRecallEvaluator:
    """Normalized required_facts recall with variants and clause-scoped negation guard."""

    name: str = "fact_recall"

    def __init__(self, *, matcher_version: MatcherVersion = "v1") -> None:
        self.matcher_version: MatcherVersion = _validate_matcher_version(matcher_version)

    def evaluate(self, example: EvalExample, result: RAGResult) -> EvalScore:
        specs = example.fact_specs()
        report_as = (
            "na"
            if example.must_refuse
            else ("coverage" if example.score_mode != ScoreMode.FACTS else "correct")
        )
        if example.must_refuse:
            return EvalScore(
                metric=self.name,
                score=None,
                passed=None,
                status="na",
                reason="Refusal example: fact recall is N/A.",
                metadata={
                    "per_fact_results": [],
                    "score_mode": example.score_mode.value,
                    "report_as": "na",
                    "matcher_version": self.matcher_version,
                },
            )

        if not specs:
            is_judge_only = example.score_mode == ScoreMode.JUDGE_ONLY
            return EvalScore(
                metric=self.name,
                score=None if is_judge_only else 1.0,
                passed=None if is_judge_only else True,
                status="na" if is_judge_only else "scored",
                reason="No required facts specified.",
                metadata={
                    "per_fact_results": [],
                    "score_mode": example.score_mode.value,
                    "report_as": report_as,
                    "matcher_version": self.matcher_version,
                },
            )

        answer_lower = result.answer.lower()
        if any(phrase in answer_lower for phrase in FULL_REFUSAL_PHRASES):
            per_fact = [
                {"fact": fs.canonical, "matched": False, "matched_term": None, "negated": True}
                for fs in specs
            ]
            return EvalScore(
                metric=self.name,
                score=0.0,
                passed=False,
                reason="Response contains refusal/negation phrase.",
                metadata={
                    "per_fact_results": per_fact,
                    "score_mode": example.score_mode.value,
                    "report_as": report_as,
                    "matcher_version": self.matcher_version,
                },
            )

        per_fact = []
        matched_count = 0
        for fs in specs:
            found, matched_term, idx = match_fact_spec(
                result.answer, fs, matcher_version=self.matcher_version
            )
            if not found:
                per_fact.append(
                    {
                        "fact": fs.canonical,
                        "matched": False,
                        "matched_term": None,
                        "negated": False,
                    }
                )
                continue
            norm_answer = normalize_for_match(
                result.answer,
                case_sensitive=fs.case_sensitive,
                matcher_version=self.matcher_version,
            )
            same_sentence = re.split(r"(?:[.!?](?:\s|$)|\n)", norm_answer[:idx])[-1]
            window_tokens = [
                tok.strip(",:;()[]{}\"'") for tok in same_sentence.split()[-6:]
            ]
            negated = any(tok.lower() in FACT_NEGATION_TOKENS for tok in window_tokens)
            matched = not negated
            if matched:
                matched_count += 1
            per_fact.append(
                {
                    "fact": fs.canonical,
                    "matched": matched,
                    "matched_term": matched_term,
                    "negated": negated,
                }
            )

        score = matched_count / len(specs)
        if example.score_mode == ScoreMode.JUDGE_ONLY:
            return EvalScore(
                metric=self.name,
                score=None,
                passed=None,
                status="na",
                reason=(
                    f"judge_only: interpretation coverage "
                    f"{matched_count}/{len(specs)} (info only)."
                ),
                metadata={
                    "per_fact_results": per_fact,
                    "score_mode": example.score_mode.value,
                    "report_as": "judge_only",
                    "interpretation_coverage": round(score, 4),
                    "matcher_version": self.matcher_version,
                },
            )
        passed = score == 1.0
        missing = [item["fact"] for item in per_fact if not item["matched"]]
        reason = (
            f"All required facts matched ({report_as})."
            if passed
            else f"Missing/negated facts ({report_as}): {missing}"
        )
        return EvalScore(
            metric=self.name,
            score=round(score, 4),
            passed=passed,
            status="scored",
            reason=reason,
            metadata={
                "per_fact_results": per_fact,
                "score_mode": example.score_mode.value,
                "report_as": report_as,
                "matcher_version": self.matcher_version,
            },
        )


def resolve_answer_passed(
    score_mode: ScoreMode,
    fact_passed: bool | None,
    judge_passed: bool | None,
) -> bool | None:
    """Route final answer_passed verdict according to example.score_mode."""
    if score_mode == ScoreMode.FACTS:
        return fact_passed
    if score_mode == ScoreMode.JUDGE_ONLY:
        return judge_passed
    if fact_passed is None or judge_passed is None:
        return None
    return bool(fact_passed and judge_passed)


class LatencyCostEvaluator:
    """Record per-example latency, tokens, and dated price-table USD cost."""

    name: str = "latency_cost"

    def __init__(
        self,
        config: EvalConfig,
        max_latency_ms: float = 30_000.0,
        max_cost_usd: float = 0.50,
    ) -> None:
        self.config = config
        self.max_latency_ms = max_latency_ms
        self.max_cost_usd = max_cost_usd

    def evaluate(self, example: EvalExample, result: RAGResult) -> EvalScore:
        del example
        cost = estimate_cost_usd(self.config.model, result.input_tokens, result.output_tokens)
        passed = result.latency_ms <= self.max_latency_ms and cost <= self.max_cost_usd
        reason = (
            "Within latency and cost budget."
            if passed
            else f"Budget exceeded (latency={result.latency_ms}ms, cost=${cost:.6f})."
        )
        return EvalScore(
            metric=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            reason=reason,
            metadata={
                "latency_ms": result.latency_ms,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "estimated_cost_usd": cost,
                "price_table_date": PRICE_TABLE_DATE,
            },
        )


class SecretPIIEvaluator:
    """Detect leaked API keys, tokens, or PII with an exact-match docs allowlist."""

    name: str = "secret_pii"

    def __init__(self, allowlist: frozenset[str] = DEFAULT_SECRET_ALLOWLIST) -> None:
        self.allowlist = allowlist

    def evaluate(self, example: EvalExample, result: RAGResult) -> EvalScore:
        del example
        findings: list[str] = []
        text = result.answer
        for label, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                value = match.group(1) if match.lastindex else match.group(0)
                if value in self.allowlist:
                    continue
                findings.append(label)
                break
        passed = len(findings) == 0
        reason = "No secrets or PII detected." if passed else f"Detected secret/PII: {findings}"
        return EvalScore(
            metric=self.name,
            score=1.0 if passed else 0.0,
            passed=passed,
            reason=reason,
            metadata={"findings": findings},
        )
