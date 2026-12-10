"""Blind human audit CLI for closed-book judge vs matcher (10 disagreements + 30 random)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from evals.datasets import load_dataset
from evals.evaluators import quote_in_contexts
from evals.probes.closed_book import _abstained_or_negated, _facts_matched

DEFAULT_RESULTS = Path("evals/probes/closed_book_results_openai_gpt-oss-20b.json")
DEFAULT_CACHE = Path("evals/probes/.cache_openai_gpt-oss-20b.json")
DEFAULT_OUT = Path("evals/probes/judge_audit_labels.json")
DEFAULT_FAITHFULNESS = Path("experiments/faithfulness_crosscheck_dev.json")
DEFAULT_EXPERIMENT = Path("experiments/a04fa68fdb58_20261209T123423Z.json")
DEFAULT_TEST_FAITHFULNESS = Path("experiments/faithfulness_test.json")
DEFAULT_TEST_EXPERIMENT = Path("experiments/8a583dad5615_20261210T142321Z.json")
DEFAULT_DEV_CLI_REPORT = Path("experiments/cli_noise_floor/f200117168a5_20261210T220614Z.json")
DEFAULT_CLAIM_OUT = Path("evals/probes/claim_audit_labels.json")
DEFAULT_CLAIM_SHEET = Path("evals/probes/claim_audit_sheet.json")
DEFAULT_CLAIM_KEY = Path("evals/probes/claim_audit_sheet_key.json")
DEFAULT_CLAIM_CLAUDE_LABELS = Path("evals/probes/claim_audit_labels_claude.json")
DEFAULT_HUMAN_CLAIM_SHEET = Path("evals/probes/claim_audit_sheet_human.json")
DEFAULT_HUMAN_CLAIM_KEY = Path("evals/probes/claim_audit_sheet_human_key.json")
DEFAULT_HUMAN_ANSWER_SHEET = Path("evals/probes/answer_audit_sheet_human.json")
DEFAULT_HUMAN_ANSWER_KEY = Path("evals/probes/answer_audit_sheet_human_key.json")


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> tuple[float, float]:
    """Compute (raw_agreement, cohen_kappa) for binary verdict pairs."""
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0
    tp = sum(1 for a, b in pairs if a and b)
    tn = sum(1 for a, b in pairs if not a and not b)
    fp = sum(1 for a, b in pairs if a and not b)
    fn = sum(1 for a, b in pairs if not a and b)
    po = (tp + tn) / n
    p_a = (tp + fp) / n
    p_b = (tp + fn) / n
    pe = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
    return round(po, 4), round(kappa, 4)


def gwet_ac1(pairs: list[tuple[bool, bool]]) -> float:
    """Compute Gwet's AC1 chance-corrected agreement for binary verdict pairs."""
    n = len(pairs)
    if n == 0:
        return 0.0
    tp = sum(1 for a, b in pairs if a and b)
    tn = sum(1 for a, b in pairs if not a and not b)
    fp = sum(1 for a, b in pairs if a and not b)
    fn = sum(1 for a, b in pairs if not a and b)
    po = (tp + tn) / n
    pi_pos = ((tp + fp) + (tp + fn)) / (2.0 * n)
    pe_ac1 = 2.0 * pi_pos * (1.0 - pi_pos)
    ac1 = (po - pe_ac1) / (1.0 - pe_ac1) if pe_ac1 < 1.0 else (1.0 if po == 1.0 else 0.0)
    return round(ac1, 4)


def sample_judge_audit(
    results_path: Path = DEFAULT_RESULTS,
    cache_path: Path = DEFAULT_CACHE,
    *,
    judge_model: str = "gemini-3.5-flash-lite",
    n_disagreements: int = 10,
    n_random: int = 30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample 10 largest matcher-vs-judge disagreements plus 30 random judgments."""
    results = json.loads(results_path.read_text(encoding="utf-8"))
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    all_ex = load_dataset(Path("evals/datasets/fastapi_qa_dev.jsonl")) + load_dataset(
        Path("evals/datasets/fastapi_qa_test.jsonl")
    )
    by_id = {ex.id: ex for ex in all_ex if not ex.must_refuse}

    judge_slug = judge_model.replace("/", "_")
    disagree_pool: list[tuple[int, dict[str, Any]]] = []
    agree_pool: list[dict[str, Any]] = []

    for row in results["results"]:
        if row["must_refuse"]:
            continue
        eid = row["example_id"]
        ex = by_id[eid]
        facts_sig = hashlib.sha256(
            json.dumps([fs.model_dump() for fs in ex.fact_specs()], ensure_ascii=False).encode(
                "utf-8"
            )
        ).hexdigest()[:8]
        ex_diff = abs(int(row["samples_passed"]) - int(row["semantic_samples_passed"]))
        for idx, ans in enumerate(row["sample_answers"]):
            m_ok = _facts_matched(ans, ex.required_facts)
            j_key = f"{eid}::judge_v2_{judge_slug}_{facts_sig}_{idx}"
            if j_key not in cache:
                j_key = f"{eid}::judge_{judge_slug}_{facts_sig}_{idx}"
            j_entry = cache.get(j_key, {})
            j_ok = False if _abstained_or_negated(ans) else bool(j_entry.get("answered", False))
            item = {
                "example_id": eid,
                "sample_idx": idx,
                "question": ex.question,
                "required_facts": [fs.canonical for fs in ex.fact_specs()],
                "response": ans,
                "matcher_verdict": m_ok,
                "judge_verdict": j_ok,
                "stratum": "disagreement" if m_ok != j_ok else "random",
            }
            if m_ok != j_ok:
                disagree_pool.append((ex_diff, item))
            else:
                agree_pool.append(item)

    disagree_pool.sort(key=lambda x: (-x[0], x[1]["example_id"], x[1]["sample_idx"]))
    chosen_disagree = [item for _, item in disagree_pool[:n_disagreements]]
    remaining_pool = [item for _, item in disagree_pool[n_disagreements:]] + agree_pool

    rng = random.Random(seed)
    chosen_random = rng.sample(remaining_pool, min(n_random, len(remaining_pool)))
    for item in chosen_random:
        item["stratum"] = "random"
    combined = chosen_disagree + chosen_random
    rng.shuffle(combined)
    return combined


def compute_judge_audit_agreement(labels: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute judge-vs-annotator and matcher-vs-annotator agreement with counts and kappa."""
    labeled = [row for row in labels if row.get("annotator_verdict") is not None]
    judge_pairs = [(bool(r["judge_verdict"]), bool(r["annotator_verdict"])) for r in labeled]
    matcher_pairs = [(bool(r["matcher_verdict"]), bool(r["annotator_verdict"])) for r in labeled]
    j_raw, j_kappa = cohen_kappa(judge_pairs)
    m_raw, m_kappa = cohen_kappa(matcher_pairs)
    return {
        "n_labeled": len(labeled),
        "judge_vs_human": {
            "agree": sum(1 for a, b in judge_pairs if a == b),
            "total": len(judge_pairs),
            "raw_agreement": j_raw,
            "cohen_kappa": j_kappa,
        },
        "matcher_vs_human": {
            "agree": sum(1 for a, b in matcher_pairs if a == b),
            "total": len(matcher_pairs),
            "raw_agreement": m_raw,
            "cohen_kappa": m_kappa,
        },
    }


def sample_claim_audit(
    faithfulness_path: Path = DEFAULT_FAITHFULNESS,
    experiment_path: Path = DEFAULT_EXPERIMENT,
    *,
    n_claims: int = 30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample N atomic claims from dev faithfulness results for blind human audit."""
    fc = json.loads(faithfulness_path.read_text(encoding="utf-8"))
    exp = json.loads(experiment_path.read_text(encoding="utf-8"))
    ex_map = {r["example_id"]: r for r in exp.get("results", [])}
    pool: list[dict[str, Any]] = []
    for row in fc.get("results", []):
        if row.get("status") != "scored":
            continue
        eid = row["example_id"]
        ctxs = ex_map.get(eid, {}).get("retrieved_contexts", [])
        for idx, c in enumerate(row.get("claims", [])):
            pool.append(
                {
                    "example_id": eid,
                    "claim_idx": idx,
                    "query": row.get("query", ""),
                    "claim": c.get("claim", ""),
                    "evidence_quote": c.get("evidence_quote", ""),
                    "judge_verdict": c.get("verdict") == "supported",
                    "raw_verdict": c.get("claimed_verdict", c.get("verdict", "")),
                    "retrieved_contexts": ctxs,
                }
            )
    rng = random.Random(seed)
    return rng.sample(pool, min(n_claims, len(pool)))


def classify_claim_type(claim: str) -> str:
    """Tag an atomic claim into a deterministic structural/semantic type."""
    if re.search(
        r"async def |def |@app\.|Depends\(|Annotated\[|`|:=|"
        r"\w+\.\w+\(|\w+: (?:int|str|float|bool)\b",
        claim,
    ):
        return "code_signature"
    if re.search(
        r"\b(?:422|500|401|403|404|not|never|cannot|can't|without|"
        r"prevent|prevents|nothing|swallow|swallowed|error|exception)\b",
        claim.lower(),
    ):
        return "error_or_negation"
    if re.search(
        r"\b(?:Query|Path|Body|Cookie|Header|Form|Depends|BaseModel|BackgroundTasks|"
        r"OAuth2\w*|HTTPException|APIRouter|FastAPI|use_cache|ge|le|gt|lt|"
        r"min_length|max_length|status_code|response_model|parameter|argument|scope|field|type)\b",
        claim,
    ):
        return "api_parameter"
    return "behavioral"


def sample_stratified_claim_audit(
    sources: list[tuple[Path, Path, str]] | None = None,
    *,
    n_claims: int = 40,
    max_non_supported: int = 20,
    max_per_example: int = 2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sample stratified blind claims (non-supported/downgraded + supported) across splits."""
    resolved_sources = sources or [
        (DEFAULT_FAITHFULNESS, DEFAULT_EXPERIMENT, "dev"),
        (DEFAULT_TEST_FAITHFULNESS, DEFAULT_TEST_EXPERIMENT, "test"),
    ]
    non_supported_pool: list[dict[str, Any]] = []
    supported_pool: list[dict[str, Any]] = []

    for fc_path, exp_path, split_name in resolved_sources:
        if not fc_path.exists() or not exp_path.exists():
            continue
        fc = json.loads(fc_path.read_text(encoding="utf-8"))
        exp = json.loads(exp_path.read_text(encoding="utf-8"))
        ex_map = {r["example_id"]: r for r in exp.get("results", [])}
        for row in fc.get("results", []):
            if row.get("status") != "scored":
                continue
            eid = str(row["example_id"])
            ctxs = ex_map.get(eid, {}).get("retrieved_contexts", [])
            for idx, c in enumerate(row.get("claims", [])):
                verdict = str(c.get("verdict", "unsupported"))
                downgraded = bool(c.get("downgraded", False))
                claim_txt = str(c.get("claim", ""))
                item = {
                    "audit_id": f"{eid}#c{idx}",
                    "example_id": eid,
                    "claim_idx": idx,
                    "split": split_name,
                    "query": str(row.get("query", "") or ex_map.get(eid, {}).get("query", "")),
                    "claim": claim_txt,
                    "claim_type": classify_claim_type(claim_txt),
                    "retrieved_contexts": ctxs,
                    "judge_verdict": verdict == "supported",
                    "raw_verdict": str(c.get("claimed_verdict", verdict)),
                    "downgraded": downgraded,
                    "evidence_quote": str(c.get("evidence_quote", "")),
                }
                if verdict != "supported" or downgraded:
                    non_supported_pool.append(item)
                else:
                    supported_pool.append(item)

    rng = random.Random(seed)
    rng.shuffle(non_supported_pool)
    rng.shuffle(supported_pool)

    picked: list[dict[str, Any]] = []
    per_example_counts: Counter[str] = Counter()

    for item in non_supported_pool:
        if len(picked) >= max_non_supported:
            break
        eid = item["example_id"]
        if per_example_counts[eid] >= max_per_example:
            continue
        picked.append(item)
        per_example_counts[eid] += 1

    for item in supported_pool:
        if len(picked) >= n_claims:
            break
        eid = item["example_id"]
        if per_example_counts[eid] >= max_per_example:
            continue
        picked.append(item)
        per_example_counts[eid] += 1

    rng.shuffle(picked)
    blind_rows = [
        {
            "audit_id": item["audit_id"],
            "example_id": item["example_id"],
            "claim_idx": item["claim_idx"],
            "split": item["split"],
            "query": item["query"],
            "claim": item["claim"],
            "claim_type": item["claim_type"],
            "retrieved_chunks": item["retrieved_contexts"],
            "annotator_verdict": None,
        }
        for item in picked
    ]
    key_rows = [
        {
            "audit_id": item["audit_id"],
            "example_id": item["example_id"],
            "claim_idx": item["claim_idx"],
            "split": item["split"],
            "claim_type": item["claim_type"],
            "judge_verdict": item["judge_verdict"],
            "raw_verdict": item["raw_verdict"],
            "downgraded": item["downgraded"],
            "evidence_quote": item["evidence_quote"],
        }
        for item in picked
    ]
    return blind_rows, key_rows


def _score_binary_pairs(
    labeled: list[dict[str, Any]],
    verdict_key: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute binary agreement stats, PABAK, Gwet's AC1, confusion matrix, and disagreements."""
    pairs = [(bool(r[verdict_key]), bool(r["annotator_verdict"])) for r in labeled]
    raw, kappa = cohen_kappa(pairs)
    pabak = round(2.0 * raw - 1.0, 4) if pairs else 0.0
    ac1 = gwet_ac1(pairs)
    tp = sum(1 for j, h in pairs if j and h)
    fp = sum(1 for j, h in pairs if j and not h)
    fn = sum(1 for j, h in pairs if not j and h)
    tn = sum(1 for j, h in pairs if not j and not h)
    disagreements = [
        {
            "audit_id": r.get("audit_id", f"{r.get('example_id', '')}#c{r.get('claim_idx', '')}"),
            "claim": r.get("claim", ""),
            "evidence_quote": r.get("evidence_quote", ""),
            "judge_verdict": bool(r[verdict_key]),
            "annotator_verdict": bool(r["annotator_verdict"]),
        }
        for r in labeled
        if bool(r[verdict_key]) != bool(r["annotator_verdict"])
    ]
    metrics = {
        "agree": sum(1 for a, b in pairs if a == b),
        "total": len(pairs),
        "percent_agreement": round(raw * 100.0, 2),
        "raw_agreement": raw,
        "cohen_kappa": kappa,
        "pabak": pabak,
        "gwet_ac1": ac1,
        "confusion_matrix": {
            "both_supported": tp,
            "judge_supported_human_unsupported": fp,
            "judge_unsupported_human_supported": fn,
            "both_unsupported": tn,
        },
    }
    return metrics, disagreements


def compute_claim_audit_agreement(labels: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute claim-level faithfulness judge-vs-annotator agreement and Cohen's kappa."""
    labeled = [row for row in labels if row.get("annotator_verdict") is not None]
    metrics, disagreements = _score_binary_pairs(labeled, "judge_verdict")
    return {
        "n_labeled": len(labeled),
        "judge_vs_human": metrics,
        "disagreements": disagreements,
    }


def _load_claimed_verdict_map(faithfulness_path: Path | None) -> dict[tuple[str, int], str]:
    """Load pre-downgrade claimed_verdict per (example_id, claim_idx) from faithfulness output."""
    if faithfulness_path is None or not faithfulness_path.exists():
        return {}
    fc = json.loads(faithfulness_path.read_text(encoding="utf-8"))
    out: dict[tuple[str, int], str] = {}
    for row in fc.get("results", []):
        eid = row.get("example_id")
        if not eid:
            continue
        for idx, claim in enumerate(row.get("claims", [])):
            verdict = claim.get("claimed_verdict") or claim.get("verdict")
            if isinstance(verdict, str):
                out[(eid, idx)] = verdict
    return out


def score_claim_audit_sheet(
    sheet_path: Path = DEFAULT_CLAIM_SHEET,
    key_path: Path = DEFAULT_CLAIM_KEY,
    faithfulness_path: Path | None = DEFAULT_FAITHFULNESS,
) -> dict[str, Any]:
    """Join a filled blind claim_audit_sheet.json with key and score pre/post-fix."""
    sheet_rows = json.loads(sheet_path.read_text(encoding="utf-8"))
    key_rows = json.loads(key_path.read_text(encoding="utf-8"))
    key_by_id = {row["audit_id"]: row for row in key_rows}
    claimed_map = _load_claimed_verdict_map(faithfulness_path)

    merged: list[dict[str, Any]] = []
    for row in sheet_rows:
        aid = row["audit_id"]
        if aid not in key_by_id:
            raise KeyError(f"Missing audit_id {aid!r} in key file {key_path}")
        krow = key_by_id[aid]
        eid = row.get("example_id", "")
        cidx = row.get("claim_idx")
        raw_verdict = (
            claimed_map[(eid, cidx)]
            if isinstance(cidx, int) and (eid, cidx) in claimed_map
            else krow.get("claimed_verdict", krow.get("raw_verdict", ""))
        )
        chunks = row.get("retrieved_chunks") or row.get("retrieved_contexts") or []
        post_fix_verdict = (
            raw_verdict == "supported"
            and quote_in_contexts(row.get("evidence_quote", ""), chunks)
        )
        merged.append(
            {
                **row,
                **krow,
                "post_fix_verdict": post_fix_verdict,
            }
        )

    labeled = [row for row in merged if row.get("annotator_verdict") is not None]
    annotators = dict(Counter(str(row.get("annotator") or "human") for row in labeled))
    stored_metrics, stored_disagreements = _score_binary_pairs(labeled, "judge_verdict")
    postfix_metrics, postfix_disagreements = _score_binary_pairs(labeled, "post_fix_verdict")
    baseline_rows = [{**row, "always_supported": True} for row in labeled]
    baseline_metrics, _ = _score_binary_pairs(baseline_rows, "always_supported")
    changes = [
        {
            "audit_id": row.get(
                "audit_id", f"{row.get('example_id', '')}#c{row.get('claim_idx', '')}"
            ),
            "claim": row.get("claim", ""),
            "evidence_quote": row.get("evidence_quote", ""),
            "pre_fix_verdict": bool(row["judge_verdict"]),
            "post_fix_verdict": bool(row["post_fix_verdict"]),
            "annotator_verdict": bool(row["annotator_verdict"]),
            "annotator": str(row.get("annotator") or "human"),
        }
        for row in labeled
        if bool(row["judge_verdict"]) != bool(row["post_fix_verdict"])
    ]
    return {
        "n_labeled": len(labeled),
        "annotators": annotators,
        "judge_vs_human": stored_metrics,
        "disagreements": stored_disagreements,
        "stored_key": {**stored_metrics, "disagreements": stored_disagreements},
        "post_fix_quote_in_contexts": {
            **postfix_metrics,
            "disagreements": postfix_disagreements,
        },
        "always_supported_baseline": baseline_metrics,
        "pre_to_post_fix_changes": changes,
    }


def export_answer_audit_sheet(
    sources: list[tuple[Path, Path, str]] | None = None,
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Export shuffled blind answer-audit sheet and separate key for 29 dev + 11 test rows."""
    resolved_sources = sources or [
        (DEFAULT_DEV_CLI_REPORT, Path("evals/datasets/fastapi_qa_dev.jsonl"), "dev"),
        (DEFAULT_TEST_EXPERIMENT, Path("evals/datasets/fastapi_qa_test.jsonl"), "test"),
    ]
    combined: list[dict[str, Any]] = []
    for rep_path, ds_path, split_name in resolved_sources:
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        by_id = {ex.id: ex for ex in load_dataset(ds_path)}
        for row in rep.get("results", []):
            eid = str(row["example_id"])
            ex = by_id[eid]
            score_map = {s["metric"]: s for s in row.get("scores", [])}
            fact_score = score_map.get("fact_recall", {})
            judge_score = score_map.get("answer_judge", {})
            abs_score = score_map.get("abstention_accuracy", {})
            schema_score = score_map.get("schema_citation", {})
            combined.append(
                {
                    "audit_id": eid,
                    "example_id": eid,
                    "split": split_name,
                    "question": ex.question,
                    "reference_answer": ex.reference_answer,
                    "retrieved_contexts": list(row.get("retrieved_contexts", [])),
                    "answer": str(row.get("answer", "")),
                    "must_refuse": ex.must_refuse,
                    "score_mode": ex.score_mode.value,
                    "fact_passed": (
                        fact_score.get("passed")
                        if fact_score.get("status") == "scored"
                        else None
                    ),
                    "judge_passed": (
                        judge_score.get("passed")
                        if judge_score.get("status") == "scored"
                        else None
                    ),
                    "answer_passed": row.get("answer_passed"),
                    "abstention_passed": abs_score.get("passed"),
                    "schema_valid": schema_score.get("passed", row.get("schema_valid")),
                    "refused": bool(row.get("refused", False)),
                }
            )

    random.Random(seed).shuffle(combined)
    blind_rows = [
        {
            "audit_id": item["audit_id"],
            "example_id": item["example_id"],
            "split": item["split"],
            "question": item["question"],
            "reference_answer": item["reference_answer"],
            "retrieved_contexts": item["retrieved_contexts"],
            "answer": item["answer"],
            "annotator_verdict": None,
        }
        for item in combined
    ]
    key_rows = [
        {
            "audit_id": item["audit_id"],
            "example_id": item["example_id"],
            "split": item["split"],
            "must_refuse": item["must_refuse"],
            "score_mode": item["score_mode"],
            "fact_passed": item["fact_passed"],
            "judge_passed": item["judge_passed"],
            "answer_passed": item["answer_passed"],
            "abstention_passed": item["abstention_passed"],
            "schema_valid": item["schema_valid"],
            "refused": item["refused"],
        }
        for item in combined
    ]
    return blind_rows, key_rows


def _score_answer_pair_metrics(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    """Compute confusion counts, sensitivity, specificity, agreement, and kappa."""
    raw, kappa = cohen_kappa(pairs)
    tp = sum(1 for pred, gold in pairs if pred and gold)
    fp = sum(1 for pred, gold in pairs if pred and not gold)
    fn = sum(1 for pred, gold in pairs if not pred and gold)
    tn = sum(1 for pred, gold in pairs if not pred and not gold)
    pos_total = tp + fn
    neg_total = tn + fp
    return {
        "agree": tp + tn,
        "total": len(pairs),
        "percent_agreement": round(raw * 100.0, 2),
        "cohen_kappa": kappa,
        "sensitivity": round(tp / pos_total, 4) if pos_total else None,
        "specificity": round(tn / neg_total, 4) if neg_total else None,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def score_answer_audit_sheet(
    sheet_path: Path = DEFAULT_HUMAN_ANSWER_SHEET,
    key_path: Path = DEFAULT_HUMAN_ANSWER_KEY,
) -> dict[str, Any]:
    """Join labeled answer_audit sheet with key; score judge & fact matcher vs human."""
    sheet_rows = json.loads(sheet_path.read_text(encoding="utf-8"))
    key_rows = json.loads(key_path.read_text(encoding="utf-8"))
    key_by_id = {row["audit_id"]: row for row in key_rows}

    labeled = [row for row in sheet_rows if row.get("annotator_verdict") is not None]
    judge_pairs: list[tuple[bool, bool]] = []
    fact_pairs: list[tuple[bool, bool]] = []
    unified_pairs: list[tuple[bool, bool]] = []
    baseline_pairs: list[tuple[bool, bool]] = []

    for row in labeled:
        aid = row["audit_id"]
        if aid not in key_by_id:
            raise KeyError(f"Missing audit_id {aid!r} in key file {key_path}")
        krow = key_by_id[aid]
        human = bool(row["annotator_verdict"])
        baseline_pairs.append((True, human))
        if krow.get("judge_passed") is not None:
            judge_pairs.append((bool(krow["judge_passed"]), human))
        if krow.get("fact_passed") is not None:
            fact_pairs.append((bool(krow["fact_passed"]), human))
        if krow.get("answer_passed") is not None:
            unified_pairs.append((bool(krow["answer_passed"]), human))

    return {
        "n_labeled": len(labeled),
        "judge_vs_annotator": _score_answer_pair_metrics(judge_pairs),
        "fact_matcher_vs_annotator": _score_answer_pair_metrics(fact_pairs),
        "unified_vs_annotator": _score_answer_pair_metrics(unified_pairs),
        "always_pass_baseline": _score_answer_pair_metrics(baseline_pairs),
    }


def score_stratified_claim_audit_sheet(
    sheet_path: Path = DEFAULT_HUMAN_CLAIM_SHEET,
    key_path: Path = DEFAULT_HUMAN_CLAIM_KEY,
) -> dict[str, Any]:
    """Score a stratified 50/50 claim audit as two separate stratum rates (no overall accuracy)."""
    sheet_rows = json.loads(sheet_path.read_text(encoding="utf-8"))
    key_rows = json.loads(key_path.read_text(encoding="utf-8"))
    key_by_id = {row["audit_id"]: row for row in key_rows}

    labeled = [row for row in sheet_rows if row.get("annotator_verdict") is not None]
    supp_agree = 0
    supp_total = 0
    unsupp_agree = 0
    unsupp_total = 0

    for row in labeled:
        aid = row["audit_id"]
        if aid not in key_by_id:
            raise KeyError(f"Missing audit_id {aid!r} in key file {key_path}")
        judge_v = bool(key_by_id[aid]["judge_verdict"])
        human_v = bool(row["annotator_verdict"])
        if judge_v:
            supp_total += 1
            if human_v:
                supp_agree += 1
        else:
            unsupp_total += 1
            if not human_v:
                unsupp_agree += 1

    return {
        "n_labeled": len(labeled),
        "supported_stratum": {
            "agree": supp_agree,
            "total": supp_total,
            "rate": round(supp_agree / supp_total, 4) if supp_total else None,
        },
        "unsupported_stratum": {
            "agree": unsupp_agree,
            "total": unsupp_total,
            "rate": round(unsupp_agree / unsupp_total, 4) if unsupp_total else None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Blind audit of closed-book judge or faithfulness claims."
    )
    parser.add_argument(
        "--mode", choices=["closed_book", "claims", "answers"], default="closed_book"
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--faithfulness-path", type=Path, default=DEFAULT_FAITHFULNESS)
    parser.add_argument("--experiment-path", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--n-claims", type=int, default=30)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--key", type=Path, default=None)
    parser.add_argument("--judge-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--stratified", action="store_true")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()

    out_path = args.out or (DEFAULT_CLAIM_OUT if args.mode == "claims" else DEFAULT_OUT)

    if args.score and args.mode == "answers":
        sheet_path = args.out or DEFAULT_HUMAN_ANSWER_SHEET
        sibling_key = sheet_path.with_name(sheet_path.stem + "_key.json")
        key_path = args.key or (sibling_key if sibling_key.exists() else DEFAULT_HUMAN_ANSWER_KEY)
        if not sheet_path.exists() or not key_path.exists():
            print(f"Missing sheet ({sheet_path}) or key ({key_path})")
            return 1
        print(json.dumps(score_answer_audit_sheet(sheet_path, key_path), indent=2))
        return 0

    if args.export and args.mode == "answers":
        sheet_path = args.out or DEFAULT_HUMAN_ANSWER_SHEET
        key_path = args.key or sheet_path.with_name(sheet_path.stem + "_key.json")
        blind_rows, key_rows = export_answer_audit_sheet()
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        sheet_path.write_text(
            json.dumps(blind_rows, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        key_path.write_text(
            json.dumps(key_rows, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(f"Exported {len(blind_rows)} blind answers to {sheet_path} (key: {key_path})")
        return 0

    if args.score and args.mode == "claims":
        if args.stratified:
            sheet_path = args.out or DEFAULT_HUMAN_CLAIM_SHEET
            sibling_key = sheet_path.with_name(sheet_path.stem + "_key.json")
            key_path = args.key or (
                sibling_key if sibling_key.exists() else DEFAULT_HUMAN_CLAIM_KEY
            )
            if not sheet_path.exists() or not key_path.exists():
                print(f"Missing sheet ({sheet_path}) or key ({key_path})")
                return 1
            print(json.dumps(score_stratified_claim_audit_sheet(sheet_path, key_path), indent=2))
            return 0
        sheet_path = args.out or DEFAULT_CLAIM_CLAUDE_LABELS
        sibling_key = sheet_path.with_name(sheet_path.stem + "_key.json")
        key_path = args.key or (sibling_key if sibling_key.exists() else DEFAULT_CLAIM_KEY)
        if not sheet_path.exists() or not key_path.exists():
            print(f"Missing sheet ({sheet_path}) or key ({key_path})")
            return 1
        print(
            json.dumps(
                score_claim_audit_sheet(
                    sheet_path,
                    key_path,
                    faithfulness_path=args.faithfulness_path,
                ),
                indent=2,
            )
        )
        return 0

    if args.export and args.mode == "claims":
        if args.stratified:
            sheet_path = args.out or DEFAULT_HUMAN_CLAIM_SHEET
            key_path = args.key or sheet_path.with_name(sheet_path.stem + "_key.json")
            blind_rows, key_rows = sample_stratified_claim_audit(n_claims=args.n_claims)
        else:
            samples = sample_claim_audit(
                args.faithfulness_path,
                args.experiment_path,
                n_claims=args.n_claims,
            )
            sheet_path = args.out or DEFAULT_CLAIM_SHEET
            key_path = args.key or sheet_path.with_name(sheet_path.stem + "_key.json")
            blind_rows = [
                {
                    "audit_id": f"{item['example_id']}#c{item['claim_idx']}",
                    "example_id": item["example_id"],
                    "claim_idx": item["claim_idx"],
                    "query": item["query"],
                    "claim": item["claim"],
                    "evidence_quote": item["evidence_quote"],
                    "retrieved_chunks": item["retrieved_contexts"],
                    "annotator_verdict": None,
                }
                for item in samples
            ]
            key_rows = [
                {
                    "audit_id": f"{item['example_id']}#c{item['claim_idx']}",
                    "judge_verdict": item["judge_verdict"],
                    "raw_verdict": item["raw_verdict"],
                }
                for item in samples
            ]
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        sheet_path.write_text(
            json.dumps(blind_rows, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        key_path.write_text(
            json.dumps(key_rows, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        n_sup = sum(1 for r in key_rows if r["judge_verdict"])
        n_unsup = len(key_rows) - n_sup
        print(f"Exported {len(blind_rows)} blind claims to {sheet_path} (key: {key_path})")
        print(f"Class distribution: supported={n_sup}, unsupported/downgraded={n_unsup}")
        return 0

    if args.summary:
        if not out_path.exists():
            print(f"No labels file at {out_path}")
            return 1
        data = json.loads(out_path.read_text(encoding="utf-8"))
        summary = (
            compute_claim_audit_agreement(data)
            if args.mode == "claims"
            else compute_judge_audit_agreement(data)
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.mode == "claims":
        samples = sample_claim_audit(
            args.faithfulness_path,
            args.experiment_path,
            n_claims=args.n_claims,
        )
        labeled: list[dict[str, Any]] = []
        for idx, item in enumerate(samples, 1):
            print(f"\n=== [{idx}/{len(samples)}] {item['example_id']}#c{item['claim_idx']} ===")
            print(f"Question: {item['query']}")
            print(f"Claim: {item['claim']}")
            print("Retrieved contexts:")
            for c_i, ctx in enumerate(item["retrieved_contexts"], 1):
                print(f"  [{c_i}] {ctx[:400].replace(chr(10), ' ')}")
            while True:
                ans = (
                    input("Is this claim directly supported by the retrieved contexts? [y/n/q]: ")
                    .strip()
                    .lower()
                )
                if ans in {"y", "n", "q"}:
                    break
            if ans == "q":
                break
            row = {k: v for k, v in item.items() if k != "retrieved_contexts"}
            row["annotator_verdict"] = ans == "y"
            row["annotator"] = "human"
            labeled.append(row)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(labeled, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print("\nClaim audit agreement summary:")
        print(json.dumps(compute_claim_audit_agreement(labeled), indent=2))
        return 0

    samples = sample_judge_audit(
        args.results,
        args.cache,
        judge_model=args.judge_model,
    )
    labeled = []
    for idx, item in enumerate(samples, 1):
        print(f"\n=== [{idx}/{len(samples)}] {item['example_id']}#s{item['sample_idx']} ===")
        print(f"Question: {item['question']}")
        print(f"Required facts: {item['required_facts']}")
        print(f"Response:\n{item['response']}\n")
        while True:
            ans = (
                input("Does the response affirmatively answer ALL required facts? [y/n/q]: ")
                .strip()
                .lower()
            )
            if ans in {"y", "n", "q"}:
                break
        if ans == "q":
            break
        row = dict(item)
        row["annotator_verdict"] = ans == "y"
        row["annotator"] = "human"
        labeled.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(labeled, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print("\nAgreement summary:")
    print(json.dumps(compute_judge_audit_agreement(labeled), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
