# Experiment Log (`dev` split)

> All runs below were executed on `evals/datasets/fastapi_qa_dev.jsonl` (`N=29`: `23` answerable, `6` `must_refuse`). The `test` split was never touched.

| Variant | Date (UTC) | Artifact / Status | Gate | Outcome | Notes |
|---|---|---|---|---|---|
| `v1.txt` | `2026-12-08T23:38:52Z` | `experiments/66d932a5c30c_20261208T233852Z.json` (`hash-256` + `fixed(400)`, dataset `1.0.1`) | Baseline scaffold | **Superseded** | `schema_citation=0.7241` (`21/29`), `abstention_accuracy=0.7241` (`21/29`). |
| `v2.txt` | `2026-12-08` | `app/prompts/v2.txt` (scaffold) | Not run on `dev` | **Superseded** | Replaced by `v3.txt` when adding `[section_id]` citation formatting. |
| `v3.txt` (initial) | `2026-12-09T12:30:09Z` | `experiments/1106cd500182_20261209T123009Z.json` (`gemini-embedding-2` + `semantic(800)`, dataset `1.1.0`) | Schema/citation check | **Superseded** (`df16ff0`) | `schema_citation=0.3103` (`9/29`): model copied `[section_id]` with square brackets. |
| `v3.txt` (bracket-free) | `2026-12-09T12:34:23Z` | `experiments/a04fa68fdb58_20261209T123423Z.json` (re-scored on dataset `1.1.1`) | Production `dev` baseline | **FROZEN** | `schema_citation=29/29`, `secret_pii=29/29`, `must_refuse=6/6`. Under pinned `models/gemini-3.1-flash-lite`: `answer_passed=18/23 (0.7826)`, `faithfulness=0.8688` (`N=22`, `114` claims, `98` supported, `4` downgraded). |
| `v4` (first rewrite) | `2026-12-09` | Zero-embedding `dev` ablation (reverted; not committed) | Net `answer_passed > 0`, `0` `must_refuse` reg., faith drop `< 0.02` | **REJECTED** | `schema_citation=7/29` (dropped explicit `"path/to/doc.md#section"` citation example), `must_refuse=6/6`, `answer_passed=19/23 -> 19/23` (`net=+0` under `gemini-3.5-flash-lite`), `faithfulness=0.8274` (`dg=3/93`). |
| `v4` (surgical additive) | `2026-12-09` | Zero-embedding `dev` ablation (reverted; not committed) | `schema=29/29`, `pii=29/29`, `must_refuse=6/6`, `net > 0`, faith drop `< 0.02` | **REJECTED** | `schema_citation=29/29`, `secret_pii=29/29`, `must_refuse=6/6`, `faithfulness=0.8752` (`N=22`, `135` claims, `115` supported, `5` downgraded). Under pinned `models/gemini-3.1-flash-lite`: `answer_passed=18/23 -> 18/23`, `6` flips (`+3` wins: `fastapi-02, -13, -25`; `-3` losses: `fastapi-29, -30, -34`), paired bootstrap `mean_diff=+0.0000`, `95% CI=[-0.2174, +0.2174]`. |
| `v4b.txt` | `2026-12-10` | Zero-embedding `dev` ablation (deleted; not committed) | `schema=29/29`, `pii=29/29`, `must_refuse=6/6`, `answer_passed > 19/23` | **REJECTED** | `schema_citation=29/29`, `secret_pii=29/29`, `must_refuse=6/6`. Under `nvidia / mistralai/mistral-large-4-1t-a52b` judge (`models/gemini-3.1-flash-lite` `503`): `v3=19/23 -> v4b=18/23` (`5` flips: `+2` `fastapi-02, -26`; `-3` `fastapi-07, -16, -30`), failing `> 19/23` deterministically (`4` `fact_recall` fails). `v3.txt` remains locked. *(Reconciliation: `v3` Run 0 is `18/23` under `models/gemini-3.1-flash-lite` vs `19/23` under `mistralai/mistral-large-4-1t-a52b` solely due to `fastapi-25`.)* |

## Zero-API Retrieval Ablations (`dev`, `N=23` answerable, `semantic(800)` + `models/gemini-embedding-2`)

### Diversity Ablation (5 variants vs. Dense `k=5`)

| Variant | `recall@5` | Diff vs Dense `k=5` | Paired 95% Bootstrap CI | Outcome | Notes |
|---|---|---|---|---|---|
| `dense_k5` | `0.7174` | `+0.0000` | `[+0.0000, +0.0000]` | **Baseline** | Top-5 dense chunks. |
| `per_page_cap_2` | `0.6014` | `-0.1159` | `[-0.2826, +0.0290]` | **REJECTED** | Recovers `fastapi-13` Hop 2, but causes single-hop regressions. |
| `per_page_cap_3` | `0.6739` | `-0.0435` | `[-0.1522, +0.0435]` | **REJECTED** | Recovers `fastapi-13` Hop 2, but lowers overall `recall@5`. |
| `mmr_lambda_0.7` | `0.6304` | `-0.0870` | `[-0.2174, +0.0145]` | **REJECTED** | Lower `recall@5` than dense baseline. |
| `mmr_lambda_0.5` | `0.6232` | `-0.0942` | `[-0.2609, +0.0507]` | **REJECTED** | Recovers `fastapi-13` Hop 2, but causes single-hop regressions. |

### Pre-registered BM25 + Dense RRF (`k=60`)

- **Gate:** Mean `recall@5` gain `>= +0.05` over dense AND `<= 1` single-hop regression.
- **Result:** **FAIL** — Dense `recall@5 = 0.7174`, RRF `recall@5 = 0.5652`, mean gain `= -0.1522` (`95% paired bootstrap CI = [-0.3043, -0.0217]`), `3` single-hop regressions (`fastapi-02`, `fastapi-29`, `fastapi-39`), `0` gains (`fastapi-15` also dropped `1.0 -> 0.5`).
- **Per-category `recall@5` (Dense -> RRF):** `adversarial` (`n=3`): `1.0000 -> 0.6667` (`-0.3333`); `ambiguous` (`n=3`): `0.1667 -> 0.1667` (`+0.0000`); `code_formatting` (`n=3`): `1.0000 -> 0.6667` (`-0.3333`); `factual_lookup` (`n=7`): `0.8571 -> 0.7143` (`-0.1429`); `multi_hop` (`n=4`): `0.7500 -> 0.6250` (`-0.1250`); `synthesis_long_context` (`n=3`): `0.3333 -> 0.3333` (`+0.0000`).

> **Status: Retrieval tuning on `dev` is CLOSED.** Frozen baseline remains `semantic(800)` + `models/gemini-embedding-2` (`k=5`, `section_recall@5 = 0.7174`, `page_recall@5 = 0.8768`, `context_support = 20/23 = 0.8696`).
