# Dataset & Claim Provenance Audit

All counts below are computed directly from `evals/datasets/fastapi_qa_dev.jsonl`, `evals/datasets/fastapi_qa_test.jsonl`, `git log` history (`500be4a` -> `424f94a` -> `acc9d27`), and `evals/review_log.json` (absent).

## 1. Authorship (`created_by`) Across All 40 Examples

| `created_by` | `dev` (`N=29`) | `test` (`N=11`) | Total (`N=40`) | Example IDs (non-`claude_draft`) |
| --- | ---: | ---: | ---: | --- |
| `claude_draft` | 24 (82.8%) | 10 (90.9%) | 34 (85.0%) | — |
| `starter_migration` | 4 (13.8%) | 1 (9.1%) | 5 (12.5%) | `fastapi-01`, `fastapi-02`, `fastapi-03` (`test`), `fastapi-04`, `fastapi-05` |
| `user` | 1 (3.4%) | 0 (0.0%) | 1 (2.5%) | `fastapi-06` |

## 2. Review Tool Status (`evals/review.py` & `evals/review_log.json`)

- `evals/review_log.json` **does not exist** on disk or anywhere in `git` history (`0` entries).
- **Reviewed in `evals/review.py`:** `0 / 40` examples.

## 3. Post-Probe & Version-to-Version Edits (Computed from `git` Diffs)

The closed-book memorization probe (`4109d29`) ran on all `40` examples (`dev` + `test`) in `1.0.1` (`500be4a`) **before** any RAG evaluation score was computed.

| Transition | Commit | Split | `query` edited | `reference_answer` edited | `required_facts` edited | Other fields edited | Actor |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `1.0.1` -> `1.1.0` | `424f94a` | `dev` (`N=29`) | 0 / 29 | 0 / 29 | 23 / 29 | `score_mode`, `lint_waivers` (29 / 29) | Tooling (three-property fact repair) |
| `1.0.1` -> `1.1.0` | `424f94a` | `test` (`N=11`) | 0 / 11 | 0 / 11 | 9 / 11 | `score_mode`, `lint_waivers` (11 / 11) | Tooling (three-property fact repair) |
| `1.1.0` -> `1.1.1` | `acc9d27` | `dev` (`N=29`) | 0 / 29 | 0 / 29 | 2 / 29 (`fastapi-07`, `fastapi-32`) | `dataset_version` (29 / 29) | Tooling (dev-only matcher repair) |
| `1.1.0` -> `1.1.1` | `acc9d27` | `test` (`N=11`) | 0 / 11 | 0 / 11 | 0 / 11 | None (unchanged since `1.1.0`) | — |

- **Human edits recorded after drafting:** `0 / 40` questions, `0 / 40` reference answers, `0 / 40` `required_facts` in `evals/review_log.json` or `git` history.
- **Tooling edits after the closed-book probe (`4109d29`):** `32 / 40` `required_facts` (`23` dev, `9` test) in `1.1.0`, plus `2 / 29` `dev`-only `required_facts` in `1.1.1` (`test` untouched).

## 4. Claim-Word Grep Audit (`README.md`, `docs/EVALUATION_REPORT.md`, `evals/CHANGELOG.md`)

Case-insensitive search for `"hand-written"`, `"reviewed"`, `"calibrated"`, and `"validated"`:

| Term | Matches | Location | Evidence / Flag |
| --- | ---: | --- | --- |
| `hand-written` | 0 | — | None found; dataset is `34/40` `claude_draft`, `5/40` `starter_migration`, `1/40` `user`. |
| `reviewed` | 1 | `evals/CHANGELOG.md:22` (`"Expanded and reviewed full 40-example golden dataset..."`) | **FLAGGED (unsupported):** `evals/review_log.json` does not exist (`0/40` reviewed in `evals/review.py`), and `34/40` examples are `claude_draft`. |
| `calibrated` | 1 | `docs/EVALUATION_REPORT.md:144` (`"calibrated AnswerJudgeEvaluator"`) | **CAVEAT:** Supported only by a 9-case synthetic/reference smoke check (`5/5` specificity on `tests/negative_controls.json`, `4/4` sensitivity on reference positives); `0` independent human labels exist yet. |
| `validated` | 0 | — | None found. |
