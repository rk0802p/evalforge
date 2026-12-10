"""Retrieval evaluation against gold_section_ids on dev split (never test)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.corpus import DEFAULT_DOCS_DIR, chunk_corpus
from app.vector_store import FAISSVectorStore, RetrievedChunk, create_embedder
from evals.datasets import load_dataset
from evals.evaluators import match_fact_spec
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
    prompt_hash: str = ""
    split: str = "dev"
    embedding_provider: str
    embedding_model: str
    chunking_strategy: str
    chunk_size: int
    n_chunks: int
    answerable_count: int
    must_refuse_count: int
    metrics: dict[str, BootstrapCI] = Field(default_factory=dict)
    per_example_recall5: dict[str, float] = Field(default_factory=dict)
    per_example_page_recall5: dict[str, float] = Field(default_factory=dict)
    per_example_context_support: dict[str, bool] = Field(default_factory=dict)
    per_example_recall_budget: dict[str, float] = Field(default_factory=dict)
    per_example_mrr5: dict[str, float] = Field(default_factory=dict)
    per_example_ndcg5: dict[str, float] = Field(default_factory=dict)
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


def ranked_unique_page_ids(hits: list[RetrievedChunk]) -> list[str]:
    """Map ranked chunks to page paths (stripping #section), deduplicated by first occurrence."""
    seen: set[str] = set()
    ordered: list[str] = []
    for hit in hits:
        for sid in hit.chunk.section_ids:
            page = sid.split("#", 1)[0]
            if page not in seen:
                seen.add(page)
                ordered.append(page)
    return ordered


def compute_page_recall_at_k(
    ranked_pages: list[str],
    gold_sids: list[str],
    k: int = 5,
) -> float:
    """Compute page-level recall@k against deduplicated gold pages."""
    gold_pages = {sid.split("#", 1)[0] for sid in gold_sids}
    if not gold_pages or k <= 0:
        return 0.0
    top_k_pages = set(ranked_pages[:k])
    return len(gold_pages & top_k_pages) / len(gold_pages)


def compute_context_support(
    example: EvalExample,
    retrieved_texts: list[str],
) -> bool | None:
    """Return True iff all 1.1.1 fact groups match within the retrieved chunk texts."""
    if example.must_refuse:
        return None
    specs = example.fact_specs()
    if not specs:
        return None
    combined = "\n\n".join(retrieved_texts)
    return all(match_fact_spec(combined, fs)[0] for fs in specs)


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
    cat_gold_counts: dict[str, tuple[int, int]] = {}
    per_ex_r5: dict[str, float] = {}
    per_ex_page_r5: dict[str, float] = {}
    per_ex_ctx_sup: dict[str, bool] = {}
    per_ex_budget: dict[str, float] = {}
    per_ex_mrr5: dict[str, float] = {}
    per_ex_ndcg5: dict[str, float] = {}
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
        ranked_pages = ranked_unique_page_ids(hits)
        page_r5 = compute_page_recall_at_k(ranked_pages, ex.gold_section_ids, k=5)
        per_ex_page_r5[ex.id] = page_r5
        per_metric.setdefault("page_recall@5_pages", []).append(page_r5)
        ctx_sup = compute_context_support(ex, [h.chunk.text for h in hits[:5]])
        if ctx_sup is not None:
            per_ex_ctx_sup[ex.id] = ctx_sup
            per_metric.setdefault("context_support", []).append(1.0 if ctx_sup else 0.0)
        cat = ex.category.value
        cat_bucket = cat_metrics.setdefault(cat, {})
        cat_bucket.setdefault("page_recall@5_pages", []).append(page_r5)
        gold_set = set(ex.gold_section_ids)

        # Fixed 3000-char context budget recall
        budget_sids: set[str] = set()
        used_chars = 0
        for h in hits:
            tlen = len(h.chunk.text)
            if used_chars > 0 and used_chars + tlen > 3000:
                continue
            used_chars += tlen
            budget_sids.update(h.chunk.section_ids)
        budget_recall = len(budget_sids & gold_set) / len(gold_set) if gold_set else 0.0
        per_metric.setdefault("recall@3000chars", []).append(budget_recall)
        per_ex_budget[ex.id] = budget_recall

        for k in ks:
            m = compute_retrieval_metrics_for_example(ranked_sids, ex.gold_section_ids, k)
            for name, val in m.items():
                key = f"{name}@{k}"
                per_metric.setdefault(key, []).append(val)
                cat_bucket.setdefault(key, []).append(val)
            if k == 5:
                per_ex_r5[ex.id] = m["recall"]
                per_ex_mrr5[ex.id] = m["mrr"]
                per_ex_ndcg5[ex.id] = m["ndcg"]
                prev_found, prev_total = cat_gold_counts.get(cat, (0, 0))
                hits_5 = len(set(ranked_sids[:5]) & gold_set)
                cat_gold_counts[cat] = (prev_found + hits_5, prev_total + len(gold_set))
            if cat in {"multi_hop", "synthesis_long_context"}:
                multi_synth_hits[k].append(m["all_gold_hit"])

    metrics_ci = {name: bootstrap_ci(vals) for name, vals in sorted(per_metric.items())}
    for k in ks:
        if multi_synth_hits[k]:
            metrics_ci[f"all_gold_hit_multi_synth@{k}"] = bootstrap_ci(multi_synth_hits[k])

    by_category: dict[str, dict[str, Any]] = {}
    for cat, buckets in sorted(cat_metrics.items()):
        n_cat = len(buckets.get("recall@5", []))
        found_cnt, total_cnt = cat_gold_counts.get(cat, (0, 0))
        by_category[cat] = {
            "count": n_cat,
            "gold_sections_found@5": found_cnt,
            "gold_sections_total": total_cnt,
            "recall@1": round(sum(buckets["recall@1"]) / n_cat, 4) if n_cat else 0.0,
            "recall@3": round(sum(buckets["recall@3"]) / n_cat, 4) if n_cat else 0.0,
            "recall@5": round(sum(buckets["recall@5"]) / n_cat, 4) if n_cat else 0.0,
            "page_recall@5_pages": (
                round(sum(buckets["page_recall@5_pages"]) / n_cat, 4) if n_cat else 0.0
            ),
            "all_gold_hit@5": round(sum(buckets["all_gold_hit@5"]) / n_cat, 4) if n_cat else 0.0,
            "mrr@5": round(sum(buckets["mrr@5"]) / n_cat, 4) if n_cat else 0.0,
            "ndcg@5": round(sum(buckets["ndcg@5"]) / n_cat, 4) if n_cat else 0.0,
        }

    prompt_path = Path("app/prompts") / f"{prompt_version}.txt"
    prompt_hash = (
        hashlib.sha256(prompt_path.read_bytes()).hexdigest()[:12]
        if prompt_path.exists()
        else ""
    )
    ds_ver = examples[0].dataset_version if examples else dataset_version
    return RetrievalReport(
        dataset_version=ds_ver,
        prompt_version=prompt_version,
        prompt_hash=prompt_hash,
        split="dev",
        embedding_provider=embedding_provider,
        embedding_model=embedding_model,
        chunking_strategy=chunking_strategy,
        chunk_size=chunk_size,
        n_chunks=len(chunks),
        answerable_count=len(sim_answerable),
        must_refuse_count=len(sim_refuse),
        metrics=metrics_ci,
        per_example_recall5=per_ex_r5,
        per_example_page_recall5=per_ex_page_r5,
        per_example_context_support=per_ex_ctx_sup,
        per_example_recall_budget=per_ex_budget,
        per_example_mrr5=per_ex_mrr5,
        per_example_ndcg5=per_ex_ndcg5,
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
        ("gemini", "models/gemini-embedding-2", "semantic", 800),
    ]
    reports: list[dict[str, Any]] = []
    report_objs: dict[str, RetrievalReport] = {}
    for emb_prov, emb_model, strat, csize in grid:
        rep = evaluate_retrieval(
            examples,
            embedding_provider=emb_prov,
            embedding_model=emb_model,
            chunking_strategy=strat,
            chunk_size=csize,
        )
        key = f"{emb_prov}/{strat}"
        report_objs[key] = rep
        reports.append(rep.model_dump())
        r5 = rep.metrics["recall@5"]
        rb = rep.metrics["recall@3000chars"]
        m5 = rep.metrics["mrr@5"]
        n5 = rep.metrics["ndcg@5"]
        print(
            f"{key}({csize}, chunks={rep.n_chunks}): "
            f"recall@5={r5.mean:.3f} [{r5.ci_low:.3f},{r5.ci_high:.3f}], "
            f"recall@3000c={rb.mean:.3f} [{rb.ci_low:.3f},{rb.ci_high:.3f}], "
            f"MRR@5={m5.mean:.3f}, nDCG@5={n5.mean:.3f}"
        )

    # Paired bootstrap CIs of per-example differences
    paired_diffs: dict[str, Any] = {}
    for label, a_key, b_key in [
        ("gemini_semantic_minus_gemini_fixed", "gemini/semantic", "gemini/fixed"),
        ("gemini_semantic_minus_hash_semantic", "gemini/semantic", "hash/semantic"),
    ]:
        ra, rb_obj = report_objs[a_key], report_objs[b_key]
        eids = sorted(ra.per_example_recall5.keys())
        paired_diffs[label] = {
            "recall@5": bootstrap_ci(
                [ra.per_example_recall5[e] - rb_obj.per_example_recall5[e] for e in eids]
            ).model_dump(),
            "recall@3000chars": bootstrap_ci(
                [
                    ra.per_example_recall_budget[e] - rb_obj.per_example_recall_budget[e]
                    for e in eids
                ]
            ).model_dump(),
            "mrr@5": bootstrap_ci(
                [ra.per_example_mrr5[e] - rb_obj.per_example_mrr5[e] for e in eids]
            ).model_dump(),
            "ndcg@5": bootstrap_ci(
                [ra.per_example_ndcg5[e] - rb_obj.per_example_ndcg5[e] for e in eids]
            ).model_dump(),
        }
        dr5 = paired_diffs[label]["recall@5"]
        print(
            f"Paired diff ({label}): recall@5={dr5['mean']:+.3f} "
            f"[{dr5['ci_low']:+.3f},{dr5['ci_high']:+.3f}]"
        )

    out_payload = {"reports": reports, "paired_diffs": paired_diffs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved retrieval grid report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
