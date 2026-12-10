"""Blind human audit CLI for inspecting RAG outputs and evaluator agreement."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def _latest_report(experiments_dir: Path) -> Path:
    files = sorted(experiments_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"No experiment reports found in {experiments_dir}")
    return files[0]


def sample_results_for_audit(
    report: dict[str, Any],
    n: int = 30,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample up to n outputs from a saved experiment report."""
    results = list(report.get("results", []))
    if len(results) <= n:
        return results
    rng = random.Random(seed)
    return rng.sample(results, n)


def compute_agreement(
    audit_entries: list[dict[str, Any]],
) -> dict[str, tuple[int, int]]:
    """Return (agree_count, total_count) per evaluator from blind audit entries."""
    counts: dict[str, list[int]] = {}
    for entry in audit_entries:
        human = entry.get("human_verdicts", {})
        evals = entry.get("evaluator_verdicts", {})
        for metric, ev_passed in evals.items():
            if metric not in human:
                continue
            agree, total = counts.get(metric, [0, 0])
            total += 1
            if bool(human[metric]) == bool(ev_passed):
                agree += 1
            counts[metric] = [agree, total]
    return {k: (v[0], v[1]) for k, v in sorted(counts.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind audit of RAG outputs vs evaluators.")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--experiments-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log", type=Path, default=Path("evals/audit_log.json"))
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    if args.summary:
        if not args.log.exists():
            print(f"No audit log at {args.log}")
            return
        loaded_entries = json.loads(args.log.read_text(encoding="utf-8"))
        for metric, (agree, total) in compute_agreement(loaded_entries).items():
            pct = (agree / total) if total else 0.0
            print(f"  {metric}: {agree}/{total} ({pct:.1%})")
        return

    report_path = args.report or _latest_report(args.experiments_dir)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    sampled = sample_results_for_audit(report, n=args.n, seed=args.seed)
    entries: list[dict[str, Any]] = []

    print(f"Auditing {len(sampled)} outputs from {report_path} (blind mode)")
    for idx, item in enumerate(sampled, 1):
        print("\n" + "=" * 72)
        print(f"[{idx}/{len(sampled)}] {item['example_id']}")
        print(f"Question: {item['query']}")
        print(f"Refused: {item.get('refused')} | Cited: {item.get('cited_section_ids')}")
        print(f"Answer:\n{item['answer']}")

        eval_verdicts = {s["metric"]: bool(s["passed"]) for s in item.get("scores", [])}
        human_verdicts: dict[str, bool] = {}
        for metric in eval_verdicts:
            raw = input(f"Blind verdict for {metric} [p=pass / f=fail / s=skip]: ").strip().lower()
            if raw.startswith("p"):
                human_verdicts[metric] = True
            elif raw.startswith("f"):
                human_verdicts[metric] = False

        print("Evaluator verdicts:")
        for s in item.get("scores", []):
            print(f"  - {s['metric']}: passed={s['passed']} ({s['reason']})")

        entries.append(
            {
                "example_id": item["example_id"],
                "human_verdicts": human_verdicts,
                "evaluator_verdicts": eval_verdicts,
            }
        )

    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("\nEvaluator-vs-Human Agreement:")
    for metric, (agree, total) in compute_agreement(entries).items():
        pct = (agree / total) if total else 0.0
        print(f"  {metric}: {agree}/{total} ({pct:.1%})")


if __name__ == "__main__":
    main()
