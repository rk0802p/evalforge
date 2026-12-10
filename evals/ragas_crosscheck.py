"""Cross-check from-scratch faithfulness against Ragas==0.2.15 on dev examples."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from ragas.dataset_schema import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness as RagasFaithfulness
from scipy.stats import spearmanr

from app.llm import OPENAI_COMPATIBLE_PROVIDERS, create_llm_client, load_dotenv_if_present
from evals.faithfulness import FaithfulnessResult, score_faithfulness

DEFAULT_REPORT = Path("experiments/a04fa68fdb58_20261209T123423Z.json")
DEFAULT_CACHE = Path(".cache/faithfulness_crosscheck.json")
DEFAULT_OUT = Path("experiments/faithfulness_crosscheck_dev.json")


def _load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _save_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


async def _score_ragas_one(
    metric: RagasFaithfulness,
    query: str,
    answer: str,
    contexts: list[str],
) -> float:
    sample = SingleTurnSample(
        user_input=query,
        response=answer,
        retrieved_contexts=contexts,
    )
    val = await metric.single_turn_ascore(sample)
    return round(float(val), 4)


def _bootstrap_spearman(
    x: list[float],
    y: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Return (rho, pvalue, ci_low, ci_high) via bootstrap resampling."""
    if len(x) < 2:
        return 0.0, 1.0, 0.0, 0.0
    res = spearmanr(x, y)
    rho = float(res.statistic) if res.statistic == res.statistic else 0.0
    pval = float(res.pvalue) if res.pvalue == res.pvalue else 1.0
    rng = random.Random(seed)
    n = len(x)
    rhos: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        sx = [x[i] for i in idxs]
        sy = [y[i] for i in idxs]
        if len(set(sx)) < 2 or len(set(sy)) < 2:
            continue
        r = spearmanr(sx, sy).statistic
        if r == r:
            rhos.append(float(r))
    if not rhos:
        return round(rho, 4), round(pval, 4), round(rho, 4), round(rho, 4)
    rhos.sort()
    lo = rhos[int(0.025 * (len(rhos) - 1))]
    hi = rhos[int(0.975 * (len(rhos) - 1))]
    return round(rho, 4), round(pval, 4), round(lo, 4), round(hi, 4)


def run_crosscheck(
    report_path: Path = DEFAULT_REPORT,
    *,
    judge_provider: str = "gemini",
    judge_model: str = "gemini-3.5-flash-lite",
    max_examples: int = 30,
    cache_path: Path = DEFAULT_CACHE,
    out_path: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    """Run from-scratch faithfulness and Ragas==0.4.4 with the same judge model."""
    load_dotenv_if_present()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    cfg = report.get("config", {})
    prompt_ver = cfg.get("prompt_version", "v3")
    prompt_path = Path("app/prompts") / f"{prompt_ver}.txt"
    prompt_hash = (
        hashlib.sha256(prompt_path.read_bytes()).hexdigest()[:12]
        if prompt_path.exists()
        else ""
    )
    manifest_path = Path("evals/manifest.json")
    manifest_ver = (
        json.loads(manifest_path.read_text(encoding="utf-8")).get("dataset_version", "1.1.1")
        if manifest_path.exists()
        else "1.1.1"
    )
    dataset_version = report.get("dataset_version", manifest_ver)
    judge_client = create_llm_client(judge_provider, judge_model)

    base_url, key_env = OPENAI_COMPATIBLE_PROVIDERS[judge_provider]
    lc_llm = ChatOpenAI(
        model=judge_model,
        base_url=base_url,
        api_key=SecretStr(os.environ[key_env]),
        temperature=0.0,
    )
    ragas_metric = RagasFaithfulness(llm=LangchainLLMWrapper(lc_llm))

    cache = _load_cache(cache_path)
    rows: list[dict[str, Any]] = []
    na_count = 0

    async def _eval_all() -> None:
        nonlocal na_count
        for item in report["results"][:max_examples]:
            eid = item["example_id"]
            if item.get("refused", False):
                na_count += 1
                rows.append({"example_id": eid, "status": "na", "ours": None, "ragas": None})
                continue

            c_key = f"{eid}::{judge_model}"
            v3_key = f"{eid}::{judge_model}::ours_v3"
            cached_ragas = cache.get(c_key, {}).get("ragas")
            cached_v3 = cache.get(v3_key)
            if isinstance(cached_v3, dict) and cached_ragas is not None:
                rows.append(cached_v3)
                continue

            ours_res: FaithfulnessResult = score_faithfulness(
                judge_client,
                item["query"],
                item["answer"],
                item["retrieved_contexts"],
                refused=bool(item.get("refused", False)),
                example_id=eid,
            )
            if cached_ragas is not None:
                ragas_score = float(cached_ragas)
            else:
                ragas_score = await _score_ragas_one(
                    ragas_metric,
                    item["query"],
                    item["answer"],
                    item["retrieved_contexts"],
                )
            entry = {
                "example_id": eid,
                "status": ours_res.status,
                "error_reason": ours_res.error_reason,
                "query": item["query"],
                "answer": item["answer"],
                "ours": ours_res.score,
                "ragas": ragas_score,
                "abs_diff": (
                    round(abs(ours_res.score - ragas_score), 4)
                    if ours_res.score is not None
                    else None
                ),
                "claim_count": ours_res.claim_count,
                "supported_count": ours_res.supported_count,
                "claimed_supported_count": ours_res.claimed_supported_count,
                "downgraded_count": ours_res.downgraded_count,
                "claims": [c.model_dump() for c in ours_res.claims],
            }
            cache[v3_key] = entry
            _save_cache(cache_path, cache)
            rows.append(entry)

    asyncio.run(_eval_all())

    scored = [r for r in rows if r["status"] == "scored" and int(r["claim_count"]) >= 1]
    error_rows = [r for r in rows if r["status"] == "error"]
    ours_vals = [float(r["ours"]) for r in scored]
    ragas_vals = [float(r["ragas"]) for r in scored]
    rho, pval, rho_lo, rho_hi = _bootstrap_spearman(ours_vals, ragas_vals)
    non_tied = [
        (o, g) for o, g in zip(ours_vals, ragas_vals, strict=True) if not (o == 1.0 and g == 1.0)
    ]
    if len(non_tied) >= 3:
        nt_rho, nt_pval, nt_lo, nt_hi = _bootstrap_spearman(
            [x[0] for x in non_tied], [x[1] for x in non_tied]
        )
    else:
        nt_rho, nt_pval, nt_lo, nt_hi = 0.0, 1.0, 0.0, 0.0

    total_claimed_sup = sum(int(r.get("claimed_supported_count", 0)) for r in scored)
    total_down = sum(int(r.get("downgraded_count", 0)) for r in scored)
    unverif_rate = round(total_down / total_claimed_sup, 4) if total_claimed_sup else 0.0

    top5 = sorted(scored, key=lambda r: (-float(r["abs_diff"] or 0.0), r["example_id"]))[:5]
    summary = {
        "dataset_version": dataset_version,
        "prompt_version": prompt_ver,
        "prompt_hash": prompt_hash,
        "judge_provider": judge_provider,
        "judge_model": judge_model,
        "ragas_version": "0.4.4",
        "n_scored": len(scored),
        "n_refusal_na": na_count,
        "decomp_error_count": len(error_rows),
        "ours_mean": round(sum(ours_vals) / len(ours_vals), 4) if scored else 0.0,
        "ragas_mean": round(sum(ragas_vals) / len(ragas_vals), 4) if scored else 0.0,
        "mean_claim_count": (
            round(sum(int(r["claim_count"]) for r in scored) / len(scored), 2) if scored else 0.0
        ),
        "total_claimed_supported_claims": total_claimed_sup,
        "total_downgraded_claims": total_down,
        "unverifiable_quote_rate": unverif_rate,
        "spearman_rho_non_tied": nt_rho,
        "spearman_ci_95_non_tied": [nt_lo, nt_hi],
        "spearman_pvalue_non_tied": nt_pval,
        "n_non_tied": len(non_tied),
        "spearman_rho": rho,
        "spearman_ci_95": [rho_lo, rho_hi],
        "spearman_pvalue": pval,
        "top5_disagreements": top5,
        "results": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-check faithfulness vs Ragas on dev.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--judge-provider", default="gemini")
    parser.add_argument("--judge-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--max-examples", type=int, default=30)
    args = parser.parse_args()

    res = run_crosscheck(
        args.report,
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
        max_examples=args.max_examples,
    )
    print(
        f"Dataset={res['dataset_version']} "
        f"Prompt={res['prompt_version']}({res['prompt_hash']}) | "
        f"Judge={res['judge_model']} | "
        f"Scored={res['n_scored']} (Refusal N/A={res['n_refusal_na']}, "
        f"Errors={res['decomp_error_count']}) | "
        f"Ours={res['ours_mean']:.4f} | Ragas={res['ragas_mean']:.4f} | "
        f"Mean claims={res['mean_claim_count']} | "
        f"Unverifiable quote rate={res['total_downgraded_claims']}/"
        f"{res['total_claimed_supported_claims']} ({res['unverifiable_quote_rate']:.1%}) | "
        f"Headline non-tied Spearman rho={res['spearman_rho_non_tied']} "
        f"(n={res['n_non_tied']}, 95% CI={res['spearman_ci_95_non_tied']}, "
        f"p={res['spearman_pvalue_non_tied']}) | "
        f"All-rows rho={res['spearman_rho']} 95% CI={res['spearman_ci_95']} "
        f"(p={res['spearman_pvalue']})"
    )
    print("\nPer-row table (all non-refusal):")
    for r in res["results"]:
        if r["status"] == "na":
            continue
        print(
            f"  {r['example_id']}: status={r['status']} claims={r['claim_count']} "
            f"ours={r['ours']} ragas={r['ragas']} down={r['downgraded_count']}"
        )
    print("\nTop 5 disagreements:")
    for item in res["top5_disagreements"]:
        print(
            f"- {item['example_id']}: ours={item['ours']} ragas={item['ragas']} "
            f"diff={item['abs_diff']} claims={item['claim_count']} "
            f"downgraded={item['downgraded_count']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
