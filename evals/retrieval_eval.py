"""Retrieval evaluation against gold_section_ids on dev split (never test)."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.corpus import DEFAULT_DOCS_DIR, chunk_corpus
from app.vector_store import FAISSVectorStore, RetrievedChunk, create_embedder
from evals.datasets import load_dataset
from evals.runner import enforce_split_guard
from evals.schema import EvalExample, Split


class BootstrapCI(BaseModel):
    """Mean and 95% bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    n: int


class RetrievalReport(BaseModel):
    """Structured retrieval evaluation summary for one (embedder, chunker) configuration."""

    dataset_version: str = "1.1.0"
    prompt_version: str = "v3"
    split: str = "dev"
    embedding_provider: str
    embedding_model: str
    chunking_strategy: str
    chunk_size: int
    n_chunks: int
    answerable_count: int
    must_refuse_count: int
    metrics: dict[str, BootstrapCI] = Field(default_factory=dict)
    by_category: dict[str, dict[str, Any]] = Field(default_factory=dict)
    top1_similarity_answerable: dict[str, float] = Field(default_factory=dict)
    top1_similarity_must_refuse: dict[str, float] = Field(default_factory=dict)


def ranked_unique_section_ids(hits: list[RetrievedChunk]) -> list[str]:
    """Map ranked chunks to section_ids, deduplicated by first occurrence."""
    seen: set[str] = set()
    ordered: list[str] = []
    for hit in hits:
        for sid in hit.chunk.section_ids:
            if sid not in seen:
                seen.add(sid)
                ordered.append(sid)
    return ordered


def compute_retrieval_metrics_for_example(
    ranked_sids: list[str],
    gold_sids: list[str],
    k: int,
) -> dict[str, float]:
    """Compute recall@k, all_gold_hit@k, precision@k, mrr@k, ndcg@k."""
    gold = set(gold_sids)
    if not gold or k <= 0:
        return {
            "recall": 0.0,
            "all_gold_hit": 0.0,
            "precision": 0.0,
            "mrr": 0.0,
            "ndcg": 0.0,
        }
    top_k = ranked_sids[:k]
    hits = [sid for sid in top_k if sid in gold]
    recall = len(hits) / len(gold)
    all_hit = 1.0 if gold.issubset(set(top_k)) else 0.0
    precision = len(hits) / k

    mrr = 0.0
    for idx, sid in enumerate(top_k, start=1):
        if sid in gold:
            mrr = 1.0 / idx
            break

    dcg = sum(1.0 / math.log2(idx + 2) for idx, sid in enumerate(top_k) if sid in gold)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(len(gold), k)))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    return {
        "recall": recall,
        "all_gold_hit": all_hit,
        "precision": precision,
        "mrr": mrr,
        "ndcg": ndcg,
    }


def bootstrap_ci(
    values: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> BootstrapCI:
    """Compute mean and percentile 95% bootstrap CI over example scores."""
    n = len(values)
    if n == 0:
        return BootstrapCI(mean=0.0, ci_low=0.0, ci_high=0.0, n=0)
    mean_val = sum(values) / n
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    low = means[int(0.025 * (n_boot - 1))]
    high = means[int(0.975 * (n_boot - 1))]
    return BootstrapCI(
        mean=round(mean_val, 4),
        ci_low=round(low, 4),
        ci_high=round(high, 4),
        n=n,
    )


def _distribution_stats(scores: list[float]) -> dict[str, float]:
    if not scores:
        return {"n": 0.0}
    ordered = sorted(scores)
    n = len(ordered)
    return {
        "n": float(n),
        "min": round(ordered[0], 4),
        "p25": round(ordered[int(0.25 * (n - 1))], 4),
        "p50": round(ordered[int(0.50 * (n - 1))], 4),
        "p75": round(ordered[int(0.75 * (n - 1))], 4),
        "max": round(ordered[-1], 4),
        "mean": round(sum(ordered) / n, 4),
    }


def evaluate_retrieval(
    examples: list[EvalExample],
    *,
    embedding_provider: str,
    embedding_model: str,
    chunking_strategy: str,
    chunk_size: int,
    chunk_overlap: int = 50,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    prompt_version: str = "v3",
    dataset_version: str = "1.1.0",
    ks: tuple[int, ...] = (1, 3, 5),
) -> RetrievalReport:
    """Evaluate a (embedder, chunker) pair on dev split only."""
    enforce_split_guard(examples, Split.DEV)
    chunks = chunk_corpus(
        docs_dir=docs_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=chunking_strategy,
    )
    embedder = create_embedder(provider=embedding_provider, model=embedding_model)
    store = FAISSVectorStore(embedder=embedder)
    store.add(chunks)

    max_k = max(ks)
    # Retrieve extra chunks so unique section_id dedupe still yields >= max_k sections
    fetch_k = max(max_k * 3, 15)

    per_metric: dict[str, list[float]] = {}
    multi_synth_hits: dict[int, list[float]] = {k: [] for k in ks}
    cat_metrics: dict[str, dict[str, list[float]]] = {}
    sim_answerable: list[float] = []
    sim_refuse: list[float] = []

    for ex in examples:
        hits = store.search(ex.question, k=fetch_k)
        top1_score = hits[0].score if hits else 0.0
        if ex.must_refuse:
            sim_refuse.append(top1_score)
            continue
        sim_answerable.append(top1_score)
        ranked_sids = ranked_unique_section_ids(hits)
        cat = ex.category.value
        cat_bucket = cat_metrics.setdefault(cat, {})
        for k in ks:
            m = compute_retrieval_metrics_for_example(ranked_sids, ex.gold_section_ids, k)
            for name, val in m.items():
                key = f"{name}@{k}"
                per_metric.setdefault(key, []).append(val)
                cat_bucket.setdefault(key, []).append(val)
            if cat in {"multi_hop", "synthesis_long_context"}:
                multi_synth_hits[k].append(m["all_gold_hit"])

    metrics_ci = {name: bootstrap_ci(vals) for name, vals in sorted(per_metric.items())}
    for k in ks:
        if multi_synth_hits[k]:
            metrics_ci[f"all_gold_hit_multi_synth@{k}"] = bootstrap_ci(multi_synth_hits[k])

    by_category: dict[str, dict[str, Any]] = {}
    for cat, buckets in sorted(cat_metrics.items()):
        n_cat = len(buckets.get("recall@5", []))
        by_category[cat] = {
            "count": n_cat,
            "recall@1": round(sum(buckets["recall@1"]) / n_cat, 4) if n_cat else 0.0,
            "recall@3": round(sum(buckets["recall@3"]) / n_cat, 4) if n_cat else 0.0,
            "recall@5": round(sum(buckets["recall@5"]) / n_cat, 4) if n_cat else 0.0,
            "all_gold_hit@5": round(sum(buckets["all_gold_hit@5"]) / n_cat, 4) if n_cat else 0.0,
            "mrr@5": round(sum(buckets["mrr@5"]) / n_cat, 4) if n_cat else 0.0,
            "ndcg@5": round(sum(buckets["ndcg@5"]) / n_cat, 4) if n_cat else 0.0,
        }

    return RetrievalReport(
        dataset_version=dataset_version,
        prompt_version=prompt_version,
        split="dev",
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        chunking_strategy=chunking_strategy,
        chunk_size=chunk_size,
        n_chunks=len(chunks),
        answerable_count=len(sim_answerable),
        must_refuse_count=len(sim_refuse),
        metrics=metrics_ci,
        by_category=by_category,
        top1_similarity_answerable=_distribution_stats(sim_answerable),
        top1_similarity_must_refuse=_distribution_stats(sim_refuse),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase 4 retrieval grid on dev.")
    parser.add_argument("--dataset", type=Path, default=Path("evals/datasets/fastapi_qa_dev.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("experiments/retrieval_grid_dev.json"))
    args = parser.parse_args()

    examples = load_dataset(args.dataset)
    grid = [
        ("hash", "hash-256", "fixed", 400),
        ("hash", "hash-256", "semantic", 800),
        ("gemini", "models/gemini-embedding-001", "fixed", 400),
        ("gemini", "models/gemini-embedding-001", "semantic", 800),
    ]
    reports: list[dict[str, Any]] = []
    for emb_prov, emb_model, strat, csize in grid:
        rep = evaluate_retrieval(
            examples,
            embedding_provider=emb_prov,
            embedding_model=emb_model,
            chunking_strategy=strat,
            chunk_size=csize,
        )
        reports.append(rep.model_dump())
        r5 = rep.metrics["recall@5"]
        m5 = rep.metrics["mrr@5"]
        n5 = rep.metrics["ndcg@5"]
        print(
            f"{emb_prov}/{strat}({csize}, chunks={rep.n_chunks}): "
            f"recall@5={r5.mean:.3f} [{r5.ci_low:.3f},{r5.ci_high:.3f}], "
            f"MRR@5={m5.mean:.3f}, nDCG@5={n5.mean:.3f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    print(f"Saved retrieval grid report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
