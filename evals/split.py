"""Stratified, primary-page-grouped, seeded dev/test splitter."""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from evals.datasets import load_dataset
from evals.schema import EvalExample, Split


def _primary_page(ex: EvalExample) -> str:
    """Return the primary gold page (page of first gold_section_id)."""
    if not ex.gold_section_ids:
        raise ValueError(f"Answerable example '{ex.id}' has no gold_section_ids")
    return ex.gold_section_ids[0].split("#", maxsplit=1)[0]


def _validate_primary_disjoint(
    dev_items: list[EvalExample],
    test_items: list[EvalExample],
) -> None:
    """Fail loudly if any primary page appears in both dev and test splits."""
    dev_pri = {
        _primary_page(ex) for ex in dev_items if not ex.must_refuse and ex.gold_section_ids
    }
    test_pri = {
        _primary_page(ex) for ex in test_items if not ex.must_refuse and ex.gold_section_ids
    }
    overlap = sorted(dev_pri & test_pri)
    if overlap:
        raise RuntimeError(f"Primary-page leakage across splits: {overlap}")


def stratified_page_grouped_split(
    examples: list[EvalExample],
    test_ratio: float = 0.3,
    seed: int = 42,
    min_test_answerable: int | None = None,
    max_test_answerable: int | None = None,
    min_cat_test: int = 1,
    min_cat_dev: int | None = None,
) -> tuple[list[EvalExample], list[EvalExample]]:
    """Split examples globally by primary page with category constraints and separate refusals."""
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be in (0, 1)")

    rng = random.Random(seed)
    answerable = [ex for ex in examples if not ex.must_refuse]
    refusals = [ex for ex in examples if ex.must_refuse]

    # 1. Group answerable examples globally by primary page.
    groups: dict[str, list[EvalExample]] = defaultdict(list)
    for ex in answerable:
        groups[_primary_page(ex)].append(ex)

    group_keys = sorted(groups.keys())
    rng.shuffle(group_keys)
    num_groups = len(group_keys)

    cat_totals = Counter(ex.category.value for ex in answerable)
    cats = sorted(cat_totals.keys())

    if min_test_answerable is None:
        min_test_answerable = 8 if len(answerable) >= 20 else 1
    if max_test_answerable is None:
        max_test_answerable = 10 if len(answerable) >= 20 else max(1, len(answerable) - 1)
    if min_cat_dev is None:
        min_cat_dev = 2 if len(answerable) >= 20 else 1

    group_cats = [Counter(ex.category.value for ex in groups[k]) for k in group_keys]
    group_diffs = [Counter(ex.difficulty.value for ex in groups[k]) for k in group_keys]
    diff_totals = Counter(ex.difficulty.value for ex in answerable)
    diffs = sorted(diff_totals.keys())
    group_sizes = [len(groups[k]) for k in group_keys]

    # 2. Search group assignments (exact 2^G if G <= 20, else seeded random restarts).
    best_mask: int | None = None
    best_score: tuple[float, float, float] | None = None

    def _evaluate_mask(mask: int) -> None:
        nonlocal best_mask, best_score
        test_total = 0
        test_cat: dict[str, int] = dict.fromkeys(cats, 0)
        test_diff: dict[str, int] = dict.fromkeys(diffs, 0)
        for i in range(num_groups):
            if (mask >> i) & 1:
                test_total += group_sizes[i]
                for c, cnt in group_cats[i].items():
                    test_cat[c] += cnt
                for d, cnt in group_diffs[i].items():
                    test_diff[d] += cnt

        if not (min_test_answerable <= test_total <= max_test_answerable):
            return
        for c in cats:
            if test_cat[c] < min_cat_test:
                return
            if (cat_totals[c] - test_cat[c]) < min_cat_dev:
                return

        cat_obj = sum(abs(test_cat[c] - test_ratio * cat_totals[c]) for c in cats)
        diff_obj = sum(abs(test_diff[d] - test_ratio * diff_totals[d]) for d in diffs)
        score = (round(cat_obj, 9), round(diff_obj, 9), rng.random())
        if best_score is None or score < best_score:
            best_score = score
            best_mask = mask

    if num_groups <= 20:
        for mask in range(1, (1 << num_groups) - 1):
            _evaluate_mask(mask)
    else:
        for _ in range(50_000):
            mask = rng.randrange(1, (1 << num_groups) - 1)
            _evaluate_mask(mask)

    if best_mask is None:
        raise ValueError(
            "No feasible primary-page-grouped split satisfies the hard constraints "
            f"(groups={num_groups}, answerable={len(answerable)}, "
            f"test_range=[{min_test_answerable}, {max_test_answerable}])"
        )

    dev_out: list[EvalExample] = []
    test_out: list[EvalExample] = []
    for i, key in enumerate(group_keys):
        target_split = Split.TEST if ((best_mask >> i) & 1) else Split.DEV
        dest = test_out if target_split == Split.TEST else dev_out
        for item in groups[key]:
            dest.append(item.model_copy(update={"split": target_split}))

    # 3. Handle refusals separately: 1 absent + 1 near_miss in test; out_of_scope -> dev.
    by_subtype: dict[str, list[EvalExample]] = defaultdict(list)
    for ex in refusals:
        subtype = ex.refusal_subtype.value if ex.refusal_subtype is not None else "unknown"
        by_subtype[subtype].append(ex)

    for subtype, items in sorted(by_subtype.items()):
        ordered = sorted(items, key=lambda e: e.id)
        rng.shuffle(ordered)
        if subtype in {"absent", "near_miss"} and ordered:
            test_out.append(ordered[0].model_copy(update={"split": Split.TEST}))
            for item in ordered[1:]:
                dev_out.append(item.model_copy(update={"split": Split.DEV}))
        else:
            for item in ordered:
                dev_out.append(item.model_copy(update={"split": Split.DEV}))

    # Preserve deterministic ID ordering in outputs.
    dev_out.sort(key=lambda e: e.id)
    test_out.sort(key=lambda e: e.id)

    # 4. Hard runtime check: fail loudly on any primary-page leakage.
    _validate_primary_disjoint(dev_out, test_out)
    return dev_out, test_out


def analyze_split(
    dev_items: list[EvalExample],
    test_items: list[EvalExample],
) -> tuple[
    dict[str, int],
    dict[str, int],
    list[str],
    list[str],
    dict[str, tuple[set[str], set[str]]],
]:
    """Compute category counts, zero-test categories, primary overlap, and secondary sharing."""
    dev_cat = Counter(ex.category.value for ex in dev_items)
    test_cat = Counter(ex.category.value for ex in test_items)
    all_cats = sorted(set(dev_cat.keys()) | set(test_cat.keys()))
    zero_test_cats = [c for c in all_cats if test_cat[c] == 0]

    def _page_roles(items: list[EvalExample]) -> tuple[set[str], set[str]]:
        primary: set[str] = set()
        secondary: set[str] = set()
        for ex in items:
            if not ex.gold_section_ids:
                continue
            primary.add(ex.gold_section_ids[0].split("#", maxsplit=1)[0])
            for sid in ex.gold_section_ids[1:]:
                secondary.add(sid.split("#", maxsplit=1)[0])
        return primary, secondary

    dev_pri, dev_sec = _page_roles(dev_items)
    test_pri, test_sec = _page_roles(test_items)
    primary_overlap = sorted(dev_pri & test_pri)

    all_overlap = (dev_pri | dev_sec) & (test_pri | test_sec)
    secondary_sharing: dict[str, tuple[set[str], set[str]]] = {}
    for page in sorted(all_overlap - set(primary_overlap)):
        dev_roles = {r for r, s in (("primary", dev_pri), ("secondary", dev_sec)) if page in s}
        test_roles = {r for r, s in (("primary", test_pri), ("secondary", test_sec)) if page in s}
        secondary_sharing[page] = (dev_roles, test_roles)

    return dict(test_cat), dict(dev_cat), zero_test_cats, primary_overlap, secondary_sharing


def write_splits(
    input_paths: list[Path],
    dev_path: Path = Path("evals/datasets/fastapi_qa_dev.jsonl"),
    test_path: Path = Path("evals/datasets/fastapi_qa_test.jsonl"),
    test_ratio: float = 0.3,
    seed: int = 42,
    force: bool = False,
    dry_run: bool = False,
) -> tuple[list[EvalExample], list[EvalExample]]:
    """Run stratified primary-page-grouped split from scratch across input_paths."""
    if (
        not dry_run
        and not force
        and test_path.exists()
        and test_path.read_text(encoding="utf-8").strip()
    ):
        raise FileExistsError(
            f"{test_path} already exists and is non-empty. Pass --force to overwrite."
        )

    examples: list[EvalExample] = []
    seen_ids: set[str] = set()
    for p in input_paths:
        for ex in load_dataset(p):
            if ex.id in seen_ids:
                raise ValueError(f"Duplicate example id '{ex.id}' across inputs")
            seen_ids.add(ex.id)
            examples.append(ex)

    dev_items, test_items = stratified_page_grouped_split(
        examples, test_ratio=test_ratio, seed=seed
    )
    if not dry_run:
        dev_text = "\n".join(ex.model_dump_json() for ex in dev_items) + "\n"
        test_text = "\n".join(ex.model_dump_json() for ex in test_items) + "\n"
        dev_path.write_bytes(dev_text.encode("utf-8"))
        test_path.write_bytes(test_text.encode("utf-8"))
    return dev_items, test_items


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified primary-page-grouped splitter.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        required=True,
        help="Input JSONL files to pool and split from scratch.",
    )
    parser.add_argument("--dev-out", type=Path, default=Path("evals/datasets/fastapi_qa_dev.jsonl"))
    parser.add_argument(
        "--test-out", type=Path, default=Path("evals/datasets/fastapi_qa_test.jsonl")
    )
    parser.add_argument("--test-ratio", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dev_items, test_items = write_splits(
        input_paths=args.inputs,
        dev_path=args.dev_out,
        test_path=args.test_out,
        test_ratio=args.test_ratio,
        seed=args.seed,
        force=args.force,
        dry_run=args.dry_run,
    )
    test_cat, dev_cat, zero_test_cats, primary_overlap, secondary_sharing = analyze_split(
        dev_items, test_items
    )
    dev_diff = dict(Counter(ex.difficulty.value for ex in dev_items))
    test_diff = dict(Counter(ex.difficulty.value for ex in test_items))
    dev_refuse = sum(1 for ex in dev_items if ex.must_refuse)
    test_refuse = sum(1 for ex in test_items if ex.must_refuse)

    mode = "DRY-RUN" if args.dry_run else "WROTE"
    print(f"[{mode}] dev={len(dev_items)}, test={len(test_items)} (seed={args.seed})")
    print(f"Test count per category: {test_cat}")
    print(f"Dev count per category:  {dev_cat}")
    print(f"Test difficulty mix:     {test_diff}")
    print(f"Dev difficulty mix:      {dev_diff}")
    print(
        f"must_refuse share:       "
        f"test={test_refuse}/{len(test_items)} ({test_refuse / len(test_items):.1%}), "
        f"dev={dev_refuse}/{len(dev_items)} ({dev_refuse / len(dev_items):.1%})"
    )
    print(f"Categories with 0 test:  {zero_test_cats}")
    print(f"Primary pages in both splits ({len(primary_overlap)}): {primary_overlap}")
    print(f"Secondary-page sharing ({len(secondary_sharing)}):")
    for page, (d_roles, t_roles) in secondary_sharing.items():
        print(f"  - {page}: dev={sorted(d_roles)}, test={sorted(t_roles)}")


if __name__ == "__main__":
    main()
