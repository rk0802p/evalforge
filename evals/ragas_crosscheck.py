"""Cross-check from-scratch faithfulness against Ragas==0.2.15 on dev examples."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI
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
    path.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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
    judge_client = create_llm_client(judge_provider, judge_model)

    base_url, key_env = OPENAI_COMPATIBLE_PROVIDERS[judge_provider]
    lc_llm = ChatOpenAI(
        model=judge_model,
        base_url=base_url,
        api_key=os.environ[key_env],  # type: ignore[arg-type]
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
            cached = cache.get(c_key)
            if isinstance(cached, dict) and "ours" in cached and "ragas" in cached:
                rows.append(cached)
                continue

            ours_res: FaithfulnessResult = score_faithfulness(
                judge_client,
                item["query"],
                item["answer"],
                item["retrieved_contexts"],
                refused=bool(item.get("refused", False)),
                example_id=eid,
            )
            ragas_score = await _score_ragas_one(
                ragas_metric,
                item["query"],
                item["answer"],
                item["retrieved_contexts"],
            )
            entry = {
                "example_id": eid,
                "status": "scored",
                "query": item["query"],
                "answer": item["answer"],
                "ours": ours_res.score,
                "ragas": ragas_score,
                "abs_diff": round(abs((ours_res.score or 0.0) - ragas_score), 4),
                "claim_count": ours_res.claim_count,
                "supported_count": ours_res.supported_count,
                "downgraded_count": ours_res.downgraded_count,
                "claims": [c.model_dump() for c in ours_res.claims],
            }
            cache[c_key] = entry
            _save_cache(cache_path, cache)
            rows.append(entry)

    asyncio.run(_eval_all())

    scored = [r for r in rows if r["status"] == "scored"]
    ours_vals = [float(r["ours"]) for r in scored]
    ragas_vals = [float(r["ragas"]) for r in scored]
    corr_res = spearmanr(ours_vals, ragas_vals) if len(scored) >= 2 else None
    rho = round(float(corr_res.statistic), 4) if corr_res is not None else 0.0
    pval = round(float(corr_res.pvalue), 4) if corr_res is not None else 1.0

    top5 = sorted(scored, key=lambda r: (-float(r["abs_diff"]), r["example_id"]))[:5]
    summary = {
        "judge_provider": judge_provider,
        "judge_model": judge_model,
        "ragas_version": "0.4.4",
        "n_scored": len(scored),
        "n_refusal_na": na_count,
        "ours_mean": round(sum(ours_vals) / len(ours_vals), 4) if scored else 0.0,
        "ragas_mean": round(sum(ragas_vals) / len(ragas_vals), 4) if scored else 0.0,
        "mean_claim_count": (
            round(sum(int(r["claim_count"]) for r in scored) / len(scored), 2) if scored else 0.0
        ),
        "total_downgraded_claims": sum(int(r["downgraded_count"]) for r in scored),
        "spearman_rho": rho,
        "spearman_pvalue": pval,
        "top5_disagreements": top5,
        "results": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
        f"Scored={res['n_scored']} (N/A refusals={res['n_refusal_na']}) | "
        f"Ours={res['ours_mean']:.4f} | Ragas={res['ragas_mean']:.4f} | "
        f"Mean claims={res['mean_claim_count']} | Downgraded={res['total_downgraded_claims']} | "
        f"Spearman rho={res['spearman_rho']} (p={res['spearman_pvalue']})"
    )
    for item in res["top5_disagreements"]:
        print(
            f"- {item['example_id']}: ours={item['ours']} ragas={item['ragas']} "
            f"diff={item['abs_diff']} claims={item['claim_count']} "
            f"downgraded={item['downgraded_count']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
