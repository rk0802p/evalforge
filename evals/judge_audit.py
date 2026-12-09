"""Blind human audit CLI for closed-book judge vs matcher (10 disagreements + 30 random)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from evals.datasets import load_dataset
from evals.probes.closed_book import _abstained_or_negated, _facts_matched

DEFAULT_RESULTS = Path("evals/probes/closed_book_results_openai_gpt-oss-20b.json")
DEFAULT_CACHE = Path("evals/probes/.cache_openai_gpt-oss-20b.json")
DEFAULT_OUT = Path("evals/probes/judge_audit_labels.json")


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
    """Compute judge-vs-human and matcher-vs-human agreement with counts and kappa."""
    labeled = [row for row in labels if "human_verdict" in row]
    judge_pairs = [(bool(r["judge_verdict"]), bool(r["human_verdict"])) for r in labeled]
    matcher_pairs = [(bool(r["matcher_verdict"]), bool(r["human_verdict"])) for r in labeled]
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Blind audit of closed-book judge vs matcher.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--judge-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    if args.summary:
        if not args.out.exists():
            print(f"No labels file at {args.out}")
            return 1
        data = json.loads(args.out.read_text(encoding="utf-8"))
        print(json.dumps(compute_judge_audit_agreement(data), indent=2))
        return 0

    samples = sample_judge_audit(
        args.results,
        args.cache,
        judge_model=args.judge_model,
    )
    labeled: list[dict[str, Any]] = []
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
        row["human_verdict"] = ans == "y"
        labeled.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(labeled, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nAgreement summary:")
    print(json.dumps(compute_judge_audit_agreement(labeled), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
