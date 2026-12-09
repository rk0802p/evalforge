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
