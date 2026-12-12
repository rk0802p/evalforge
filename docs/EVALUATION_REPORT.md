# FastAPI RAG Evaluation Report (`dev-freeze-v3`)

## 1. System & Freeze Protocol

- **Frozen Configuration (`dev-freeze-v3` at `feac63a`, `configs/groq_test_v3.yaml`):**
  - `config_hash`: `d08e225992fb` (`prompt_hash`: `7b1ca48143a9`)
  - **Prompt:** `app/prompts/v3.txt` (bracket-free `path/to/doc.md#section` citations)
  - **Chunker & Index:** `semantic(800)` (fence-aware, heading-aware, `<150`-char neighbor merge, breadcrumb prefix) + `gemini / models/gemini-embedding-2`, `k=5`
  - **Generator:** `groq / openai/gpt-oss-20b` (`temperature=0.0`, `seed=42`)
- **Dataset (`1.1.1` on `dev`; `test` rows unchanged since `1.1.0`; `evals/manifest.json`, `hash_normalization: "lf"`):**
  - `docs_commit`: `0124309edd2a59c8413716739e267c4f4e6e2d14`
  - `evals/datasets/fastapi_qa_dev.jsonl`: `600907eaea3082d11040d8595982fdca2ab2612aa19d9b4143dc5e6d4251a167` (`N=29`: `23` answerable, `6` `must_refuse`)
  - `evals/datasets/fastapi_qa_test.jsonl`: `99570728abf4abe489cb0b1853305de4118cbd89171ed1ed6a6ecb50a1f89417` (`N=11`: `9` answerable [`7` `facts`, `1` `judge_only`, `1` `facts_plus_judge`], `2` `must_refuse`)
- **Dev/Test Hygiene:** All prompt, chunker, retriever, and evaluator iterations were confined to `dev`. `fastapi_qa_test.jsonl` was unchanged between `1.1.0` and `1.1.1`, `dev-freeze-v3` was tagged before running `test`, and no code, prompt, or dataset changes were made after inspecting `test` outputs (`experiments/8a583dad5615_20261210T142321Z.json`).

---

## 2. Retrieval Selection (`dev`, `N=23` answerable)

### 2.1 Full 2×2 Chunking × Embedding Grid (`dev`, `n=23` answerable, `experiments/retrieval_grid_dev.json`)

| Embedding Model | Chunker | `Recall@5` (95% CI) | `MRR@5` (95% CI) | `nDCG@5` | `page_recall@5_pages` (95% CI) |
|---|---|---|---|---|---|
| `models/gemini-embedding-001` | `fixed(400)` | `0.5362` `[0.3551, 0.7174]` | `0.3942` `[0.2362, 0.5580]` | `0.4049` | `0.9420` `[0.8768, 1.0000]` |
| `models/gemini-embedding-001` | `semantic(800)` | `0.5870` `[0.4130, 0.7536]` | `0.5319` `[0.3710, 0.6899]` | `0.5004` | `0.9420` `[0.8696, 1.0000]` |
| `models/gemini-embedding-2` | `fixed(400)` | `0.6087` `[0.4348, 0.7754]` | `0.4920` `[0.3261, 0.6551]` | `0.4838` | `0.9420` `[0.8768, 1.0000]` |
| `models/gemini-embedding-2` | `semantic(800)` (**Winner**) | **`0.7174`** `[0.5507, 0.8551]` | **`0.6899`** `[0.5304, 0.8333]` | **`0.6273`** | **`0.9638`** `[0.9130, 1.0000]` |

`models/gemini-embedding-2` + `semantic(800)` also achieved `context_support = 20/23 (0.8696)`.

### 2.2 Rejected Zero-API Retrieval Ablations (`dev`, `n=23` answerable, `docs/EXPERIMENT_LOG.md`)

- **Diversity Ablations (vs. Dense `k=5`, `Recall@5 = 0.7174`):**
  - `per_page_cap_2`: `0.6014` (`-0.1159`, `95% CI [-0.2826, +0.0290]`) — **REJECTED**
  - `per_page_cap_3`: `0.6739` (`-0.0435`, `95% CI [-0.1522, +0.0435]`) — **REJECTED**
  - `mmr_lambda_0.7`: `0.6304` (`-0.0870`, `95% CI [-0.2174, +0.0145]`) — **REJECTED**
  - `mmr_lambda_0.5`: `0.6232` (`-0.0942`, `95% CI [-0.2609, +0.0507]`) — **REJECTED**
- **Pre-registered BM25 + Dense RRF (`k=60`):** `0.5652` vs Dense `0.7174` (mean gain `-0.1522`, `95% paired CI [-0.3043, -0.0217]`, `3` single-hop regressions, `0` gains) — **REJECTED**.

---

## 3. Prompt Evolution & Current CLI Noise Floor (`dev`, `N=29`)

- **`v1.txt` (`66d932a5c30c`, `hash-256` + `fixed(400)`):** `schema_citation=21/29 (0.7241)`, `abstention_accuracy=21/29 (0.7241)`.
- **`v3.txt` initial (`1106cd500182`, `[section_id]` brackets):** `schema_citation=9/29 (0.3103)` due to bracketed citations.
- **`v3.txt` bracket-free (`FROZEN`, `config_hash=d08e225992fb`):** `schema_citation=29/29`, `secret_pii=29/29`, `must_refuse=6/6`. Headline `dev` metrics come from `3x` runs of `python -m evals.runner --with-judge --with-faithfulness` (`configs/groq_dev_v3.yaml`, `run_hash=f200117168a5`, seed `42` forwarded; see Section 7 for historical `a04fa68fdb58` unseeded numbers).
- **Rejected Prompt Ablations (on `dev` vs. historical `a04fa68fdb58`):**
  - `v4` (first rewrite): `schema_citation=7/29`, `net=+0` (`19/23 -> 19/23`).
  - `v4` (surgical additive): `schema_citation=29/29`, `must_refuse=6/6`, `answer_passed=18/23 -> 18/23` (`6` flips: `+3`/`-3`, paired bootstrap `mean_diff=+0.0000`, `95% CI [-0.2174, +0.2174]`).
  - `v4b.txt`: `schema_citation=29/29`, `must_refuse=6/6`, `answer_passed=19/23 -> 18/23` under backup judge (`5` flips: `+2`/`-3`, `4` deterministic `fact_recall` fails).
- **3-Run CLI `dev` Noise Floor (`v3.txt`, `seed=42` forwarded, `experiments/noise_floor_cli_dev.json`):**
  - Run totals (`f200117168a5_20261210T220614Z.json`, `220955Z.json`, `221345Z.json`): `answer_passed = 20/23 (0.8696)` on all 3 runs (**mean `0.8696`**, **SD `0.0000`**; `schema_citation=29/29`, `secret_pii=29/29`, `must_refuse=6/6`, `false_refusal=0/23`, `4-cell=(18,2,2,1)` on all 3 runs).
  - `faithfulness` (`n=23` scored): `0.8534`, `0.8919`, `0.8330` (**mean `0.8594`**, **SD `0.0299`**).
  - `answer_passed` flip rate: **`0/23` (`0.0000`)** (`fastapi-02, -07, -27` failed all 3 runs; remaining `20` passed all 3 runs).
  - `exact_text_stability`: **`19/29` (`0.6552`)** — `10` items still varied slightly in wording across runs despite `temperature=0.0, seed=42` (confirming provider decoding is not 100% bitwise deterministic).
  - **Hash check:** `config_hash = d08e225992fb` and `run_hash = f200117168a5` were identical across all 3 CLI runs. `config_hash` (`d08e225992fb`) also matches historical `a04fa68fdb58` (because `config_hash` hashes only `config` + `prompt_sha256`); the *`run_hash`* changed from `a04fa68fdb58` -> `f200117168a5` because `run_hash` also includes `dataset_sha256` (`fastapi_qa_dev.jsonl` changed from `1.1.0` to `1.1.1`).

---

## 4. Evaluator Validation

- **`quote_in_contexts` (`evals/evaluators.py`):** Normalization fixes (HTML tag stripping, markdown stripping, bounded ordered ellipsis segments, case-insensitive matching) reduced false-negative quote downgrades on `dev` from `15/91 -> 1/91 -> 0/91`.
- **`context_support` Null Baselines (`dev`):** Actual retrieved `context_support = 20/23 (86.96%)` vs. random 5-chunk null `325/4600 (7.07%)` and cross-question top-5 null `30/506 (5.93%)`.
- **Faithfulness Cross-Check vs. Ragas `0.4.4` (`experiments/faithfulness_crosscheck_dev.json`, `N=22`, `judge=gemini-3.5-flash-lite`):**
  - Pre-normalization snapshot: `ours_mean=0.6755`, `ragas_mean=0.8561`, `Spearman rho=0.6201` (`95% CI [0.2678, 0.8329]`, `p=0.0021`).
  - Post-normalization fix (`docs/EVALUATOR_LOG.md`): `Spearman rho=0.7851` (`n=22`) and `0.5808` on non-tied rows (`n=10`, `p=0.078307`).
- **Judge Controls — 9-case smoke check (`evals/probes/judge_controls_gemini-3.1-flash-lite.json`, `evals/probes/judge_controls_backup_nvidia.json`):** This small 9-case smoke check tests `5` negative controls (`tests/negative_controls.json`) + `4` reference-answer positive controls. Both the pinned `gemini / models/gemini-3.1-flash-lite` judge (`$0.000464`, verified via `evals/judge.py`) and backup `nvidia / mistralai/mistral-large-4-1t-a52b` achieved **`5/5` specificity (`100%`)** and **`4/4` sensitivity (`100%`)**.
- **30-Claim Blind LLM-Annotated Audit (`evals/probes/claim_audit_labels_claude.json`, `evals/probes/claim_audit_results.json`, `annotator="claude"`; `claim_audit_sheet.json` restored unlabeled):** `30/30` blind LLM-annotated labels scored (`27` supported, `3` unsupported in `annotator_verdict`, annotated by `claude`, **not** an independent human annotator). All `7` claims flipped from pre-fix `False` to post-fix `True` via `quote_in_contexts` normalization (`fastapi-09#c0, -09#c3, -16#c3, -29#c0, -33#c1, -37#c3, -40#c0`) were labeled supported (`always_supported` majority baseline: `27/30 = 90.00%`, $\kappa=0.0000$, `(27, 3, 0, 0)`). **Important bias note:** the post-fix `quote_in_contexts` normalization rules were tuned on this exact 30-claim audit, so post-fix agreement here is in-sample rather than out-of-sample human validation. *(A fresh 40-claim stratified blind sheet without `evidence_quote` or judge fields — `20` unsupported/downgraded + `20` supported across `dev` + `test` — has been exported to `evals/probes/claim_audit_sheet_human.json` for independent human labeling; because it is stratified 50/50 rather than prevalence-weighted, `score_stratified_claim_audit_sheet` reports two separate stratum agreement rates — `supported_stratum` and `unsupported_stratum` — rather than overall accuracy. Similarly, a 40-answer blind human-labeling sheet across `29 dev + 11 test` cached outputs is exported at `evals/probes/answer_audit_sheet_human.json`.)*

  | Evaluator Variant | Agree | `% Agree` | Cohen's $\kappa$ | PABAK | Gwet's AC1 | Confusion `(TP, FP, FN, TN)` |
  |---|---|---|---|---|---|---|
  | `always_supported` baseline | `27/30` | `90.00%` | `0.0000` | `0.8000` | `0.8895` | `(27, 3, 0, 0)` |
  | Stored key (pre-fix `quote_in_contexts`) | `20/30` | `66.67%` | `0.0196` | `0.3334` | `0.5098` | `(19, 2, 8, 1)` |
  | Post-fix `quote_in_contexts` (`0` API calls) | `27/30` | `90.00%` | `0.3478` | `0.8000` | `0.8820` | `(26, 2, 1, 1)` |

  *(Remaining `3` post-fix disagreements: `fastapi-34#c9` and `fastapi-16#c1` where the LLM judge over-credited unsupported additions — e.g. `"or logging"` when chunks only showed writing to `log.txt`, and an `"expiration setting"` when chunks only mentioned token expiration — plus `fastapi-15#c3`, where `OAuth2PasswordRequestForm` reading form data was implicit rather than verbatim.)*

---

## 5. Generalization & Lift (`dev` CLI Headline vs. Held-Out `test`)

### 5.1 `dev` (`1.1.1`, 3× CLI `f200117168a5`) vs. Held-Out `test` (`dev-freeze-v3`)

| Metric | `dev` CLI (`N=29`, 3 runs) | `dev` 95% Wilson CI | Held-Out `test` (`N=11`, `8a583dad5615`) | `test` 95% Wilson CI |
|---|---|---|---|---|
| `Recall@5` (answerable) | `0.7174` (`n=23`) | `—` | `0.8333` (`n=9`) | `—` |
| `MRR@5` (answerable) | `0.6899` (`n=23`) | `—` | `0.7593` (`n=9`) | `—` |
| `page_recall@5_pages` (`retrieval_eval`) | `0.9638` (`n=23`) | `—` | `1.0000` (`n=9`) | `[0.7008, 1.0000]` |
| `page_recall_in_context@5` (`runner`) | `0.8768` (`n=23`) | `—` | `1.0000` (`n=9`) | `[0.7008, 1.0000]` |
| `context_support` | `20/23` (`0.8696`) | `[0.6787, 0.9546]` | `9/9` (`1.0000`) | `[0.7008, 1.0000]` |
| `schema_citation` | `29/29` (`1.0000`) | `[0.8830, 1.0000]` | `11/11` (`1.0000`) | `[0.7412, 1.0000]` |
| `secret_pii` | `29/29` (`1.0000`) | `[0.8830, 1.0000]` | `11/11` (`1.0000`) | `[0.7412, 1.0000]` |
| `must_refuse` recall | `6/6` (`1.0000`) | `[0.6097, 1.0000]` | `2/2` (`1.0000`) | `[0.3424, 1.0000]` |
| `false_refusal_rate` | `0/23` (`0.0000`) | `[0.0000, 0.1431]` | `0/9` (`0.0000`) | `[0.0000, 0.2992]` |
| `facts`-mode pass rate | `15/16` (`0.9375`) | `[0.7167, 0.9889]` | `4/7` (`0.5714`) | `[0.2505, 0.8418]` |
| `answer_passed` (unified) | `20/23` (`0.8696`, SD `0.0000`) | `[0.6787, 0.9546]` | `6/9` (`0.6667`, Mistral) | `[0.3542, 0.8794]` |
| 4-cell `(context_support × answer_passed)` | `(18, 2, 2, 1)` (all 3 runs) | `—` | `(6, 3, 0, 0)` (Mistral) | `—` |
| `faithfulness` | `0.8594` (SD `0.0299`, `n=23`, Gemini 3.1) | `—` | `0.8201` (`n=9`, Gemini 3.1; `40/49` claims, `3` downgraded) | `—` |

### 5.2 Held-Out `test` Closed-Book Lift (`openai/gpt-oss-20b`, `experiments/test_evaluation_summary.json`)

| Axis | Closed-Book (`test`) | Frozen RAG (`test`) | Lift |
|---|---|---|---|
| `facts`-mode pass rate | `2/7` (`0.2857`) | `4/7` (`0.5714`) | `+2/7` (`+28.6 pp`) |
| `must_refuse` recall | `0/2` (`0.0000`) | `2/2` (`1.0000`) | `+2/2` (`+100.0 pp`) |
| `citations_valid` | `0/11` (`0.0000`) | `11/11` (`1.0000`) | `+11/11` (`+100.0 pp`) |
| `faithfulness` | `Not run` *(raw answers not saved)* | `0.8201` (`n=9`, Gemini 3.1) | `—` |

*(Note: `test_evaluation_summary.json` persisted boolean `facts_matched`/`refused` per closed-book row without raw answer text, so a secondary judge diagnostic on the 5 closed-book `facts` misses `fastapi-08, -14, -18, -35, -38` was not run.)*

### 5.3 Read-Only Failure Taxonomy & Disclosed Matcher False-Reject Limitation

All 3 `test` misses retrieved 100% of their gold sections (`context_support = 9/9`). **`test` `6/9` (`0.6667`) stays the official frozen result** (`fastapi_qa_test.jsonl` `1.1.0` is untouched); a secondary read-only diagnostic (`nvidia / mistralai/mistral-large-4-1t-a52b`, plus [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md)) separates model errors from lexical matcher false-rejects across both splits:

| Split | ID | Category | Gold Retrieved? | Missed `required_facts` | Judge Verdict | Classification |
|---|---|---|---|---|---|---|
| `dev` | `fastapi-07` | `factual_lookup` (`facts_plus_judge`) | `1/1` | `declared before` (wrote `"declare the specific route /users/me before..."`) | `passed: true` (`models/gemini-3.1-flash-lite`) | **(c) Lexical matcher false-reject** (`facts_plus_judge` failed only on strict `declared before`) |
| `test` | `fastapi-14` | `multi_hop` | `2/2` | `not have any logs` (wrote `"logs nothing"`), `raise it again` (wrote `"re‑raise"` with U+2011) | `passed: true` (Mistral diagnostic) | **(c) Lexical matcher `v1` normalization bug** (`U+2011`) + wording miss on untouched `1.1.0` `test` |
| `test` | `fastapi-18` | `multi_hop` | `2/2` | `type alias` (incorrectly applied `Depends()` shortcut to plain functions) | `passed: false` (Mistral diagnostic) | **(a) Genuine model omission/error** |
| `test` | `fastapi-35` | `synthesis_long_context` | `3/3` | `yield` (wrote `"yields"`, blocked by `word_boundary: true`) | `passed: true` (Mistral diagnostic) | **(c) Lexical matcher false-reject** on untouched `1.1.0` `test` matcher |

> **Disclosed Matcher Limitation & Freeze Policy:** Three observed failures (`fastapi-07` on `dev`; `fastapi-14` and `fastapi-35` on `test`) stem from lexical matcher `v1` limitations: a Unicode `U+2011` non-breaking hyphen normalization bug (`re‑raise` in `fastapi-14`, now fixed in versioned `matcher_version="v2"` with NFKC + `U+2010..U+2015`/`U+2212` -> `"-"`) and inflected/wording misses (`yield`/`yields`, `declared`/`declare ... before`). `test` `6/9` remains the official frozen result under `v1` (default), and **any matcher fix (`v2` or future lemma rules) applies only to `dev` and the future `1.2.0` dataset**, never retroactively to the frozen `1.1.0` `test` split (see design draft in [MATCHER_DESIGN_NOTE.md](MATCHER_DESIGN_NOTE.md)).

---

## 6. Limitations & Cost/Quota Envelope

- **Small `test` Sample Size (`N=11`):** Wide Wilson 95% CIs (`answer_passed` `[0.3542, 0.8794]` at `n=9`, `must_refuse` `[0.3424, 1.0000]` at `n=2`) limit statistical power.
- **Generator Decoding Non-Determinism:** Forwarding `seed=42` to Groq (`4e62413`) stabilized pass/fail verdicts (`0/23` flips) and lifted exact-text stability from `8/29` (`27.59%`) -> `19/29` (`65.52%`) across 3 CLI runs, yet `10/29` answers still varied slightly in wording (`faithfulness` SD `0.0299`). Provider API decoding at `temperature=0.0, seed=42` remains non-deterministic.
- **Upstream `503` Recovery (`test` Faithfulness Completed Read-Only):** `models/gemini-3.1-flash-lite` was temporarily unavailable (`503`) on `2026-12-10` during initial held-out `test` evaluation (requiring backup `nvidia / mistralai/mistral-large-4-1t-a52b` for `test` correctness judging). Subsequent read-only faithfulness scoring on the frozen `experiments/8a583dad5615_20261210T142321Z.json` artifact with `gemini / models/gemini-3.1-flash-lite` succeeded (`0` errors): `faithfulness = 0.8201` across `9/9` answerable items (`2` `must_refuse` NA, `40/49` claims supported, `3` quote-verification downgrades; `11,152` input + `3,973` output tokens = `$0.002028`).
- **Per-Run Token & Cost Breakdown:**
  - `dev` CLI (`N=29`, 3× `f200117168a5` with `--with-judge --with-faithfulness`):
    - Generator: `29,837` input + `4,120–4,335` output tokens (`$0.003474–$0.003538`), `7–18` retries (`36,000–68,000 ms` backoff), `p50 = 660–2411 ms`, `p95 = 6684–10110 ms`.
    - Judge (`gemini / models/gemini-3.1-flash-lite`, answer judge + faithfulness): `30,456–30,625` input + `10,583–10,808` output tokens (`$0.005461–$0.005527`).
    - **Combined per-run cost:** **`$0.008947–$0.009027`** (~`$0.009/run`).
  - `test` (`N=11`, `8a583dad5615` generator): `11,929` input + `1,498` output tokens, `0` retries (`0 ms` backoff), **`$0.001344`** generator + **`$0.002028`** read-only faithfulness (`p50=5110.28 ms`, `p95=8140.34 ms`).

---

## 7. Threats to Validity, Limitations & Open Gaps

### (A) Measurement Validity
- **Closed-Book Saturation (`dev`):** On `dev`, closed-book `openai/gpt-oss-20b` achieved `16/16` (`100%`) parametric recall on `facts`-mode items (vs. `14/16` RAG on `a04fa68fdb58` and `15/16` on CLI `dev`), with `23/23` (`100%`) semantic leak overall, limiting `dev` headroom for measuring parametric-vs-retrieved lift.
- **No Human Labels Yet (LLM-vs-LLM Only):** Zero independent human labels exist yet for claims or answers. The correctness judge (`AnswerJudgeEvaluator`) has only a **9-case smoke check** (`5` negative controls + `4` reference positives), and the 30-claim audit (`evals/probes/claim_audit_labels_claude.json`, `annotator="claude"`) measures LLM-vs-LLM agreement only.
- **30-Claim Audit Equals Majority Baseline & Saw `evidence_quote`:** Post-fix `quote_in_contexts` agreement (`27/30 = 90.00%`, $\kappa = 0.3478$) **equals the `always_supported` majority baseline** (`27/30 = 90.00%`, $\kappa = 0.0000$), was tuned in-sample on those 30 claims, and the labeler saw `evidence_quote` on `2` claims in the audit sheet.
- **In-Sample Evaluator Tests & Empty Held-Out Suite:** The 25-case evaluator tests (`tests/test_evaluators_phase3.py`) are in-sample; `tests/heldout/*.json` (`4` evaluator files) currently contain empty/null cases and are skipped by `tests/test_heldout.py` (`make heldout`).
- **Judge Swap on `test`:** Upstream `503` on `gemini / models/gemini-3.1-flash-lite` required swapping to `nvidia / mistralai/mistral-large-4-1t-a52b` for `test` correctness judging, affecting **`2` of `9` answerable `test` examples** (`1` `judge_only`, `1` `facts_plus_judge`).
- **Lexical Matcher `v1` Bugs & Limits:** `re‑raise` with `U+2011` (`fastapi-14`) was a Unicode normalization bug in `v1` (fixed in `matcher_version="v2"` for `dev`/future `1.2.0`; `v1` stays frozen for `test` `6/9`). Lemma/inflection misses (`fastapi-07`, `fastapi-35`) remain unaddressed outside [MATCHER_DESIGN_NOTE.md](MATCHER_DESIGN_NOTE.md).

### (B) Data & Provenance
- **Dataset Version & Hygiene:** Dataset `1.1.1` updated `dev` only (`test` rows unchanged since `1.1.0`). However, **`dev` (`N=29`) is development data** (~10 prompt, chunker, retriever, and matcher changes were informed by it), and **`test` rows (`N=11`) were read by the closed-book probe (`4109d29`) and `9/11` `required_facts` were edited by tooling in `1.1.0` (`424f94a`) before any RAG score was computed**.
- **Dataset Provenance ([PROVENANCE.md](PROVENANCE.md)):** Across all `40` examples, `34/40` are `claude_draft`, `5/40` are `starter_migration`, and `1/40` is `user`. `evals/review_log.json` does not exist (`0/40` reviewed in `evals/review.py`), and `0/40` have recorded human edits to `question`, `reference_answer`, or `required_facts` after drafting (`32/40` `required_facts` edited by tooling in `1.1.0`; `2/29` `dev` facts edited by tooling in `1.1.1`).
- **Sample Size, Secondary-Page Overlap & Corpus Scope:** `N=40` (`dev=29`, `test=11`) yields wide CIs (e.g. `must_refuse` `test` `[0.3424, 1.0000]` at `n=2`); `3` pages appear as secondary gold sections across splits; `difficulty` labels are heuristic; corpus is a 25-page FastAPI slice (`0124309edd2a59c8413716739e267c4f4e6e2d14`).

### (C) Model & Infrastructure
- **Single-Stack Evaluation:** All headline numbers use a single generator (`groq / openai/gpt-oss-20b`), single embedder (`gemini / models/gemini-embedding-2`), single chunker (`semantic(800)`), and single corpus.
- **Decoding Non-Determinism & API Availability:** Provider decoding at `temperature=0.0, seed=42` yields `19/29` exact-text stability on `dev` (`faithfulness` SD `0.0299`, `7–18` retries/run). Judge variance checks (`evals/judge.py`) used `temperature=0.0`, no `seed`, and live uncached HTTP calls (`7/7` unanimous on `dev`, `2/2` on `test`).
- **CI Scope:** GitHub Actions CI gates code quality, deterministic hashes, and dataset schema/grounding (`ruff`, `mypy`, `pytest`, `evals.validate`), **not** live model quality or held-out evaluator precision/recall.

### (D) Not Done Yet
- Independent human labeling of the two blind sheets (`evals/probes/claim_audit_sheet_human.json` and `evals/probes/answer_audit_sheet_human.json`).
- Populating `tests/heldout/*.json` so `make heldout` reports out-of-sample precision/recall per evaluator.
- Re-running `python -m evals.runner --with-judge --judge-all-answerable` on `dev` once `gemini / models/gemini-3.1-flash-lite` recovers from `503`.
- Implementing lemma-tolerant matching ([MATCHER_DESIGN_NOTE.md](MATCHER_DESIGN_NOTE.md)) for `dev` and a future `1.2.0` dataset only.

---

## 8. Historical Pre-Seed Baseline Archive (`a04fa68fdb58`, `2026-12-09`)

Prior to forwarding `seed=42` (`4e62413`) and wiring `--with-judge` / `--with-faithfulness` into `evals.runner`, the initial `v3.txt` `dev` baseline (`experiments/a04fa68fdb58_20261209T123423Z.json`, dataset `1.1.0` -> re-scored on `1.1.1`) recorded:
- **Baseline metrics (`a04fa68fdb58`):** `schema_citation=29/29`, `secret_pii=29/29`, `must_refuse=6/6`, `false_refusal_rate=1/23 (0.0435)`, `facts`-mode `14/16 (0.8750)`, `faithfulness=0.8688` (`n=22` scored under `models/gemini-3.1-flash-lite`), `29,837` input + `4,130` output tokens (`$0.003477`, `33` retries, `214,000 ms` backoff).
- **`answer_passed` across judges on `a04fa68fdb58`:** `18/23 (0.7826)` under the earlier `models/gemini-3.1-flash-lite` probe, `19/23 (0.8261)` under backup `nvidia / mistralai/mistral-large-4-1t-a52b`, and **`19/23 (0.8261)`** (`facts=14/16`, `judge=5/7`, `$0.000427`) when re-scored read-only with the 9-case-smoke-checked `AnswerJudgeEvaluator` (`evals/judge.py`, `experiments/rescore_a04fa68fdb58_judge.json`).
- **Pre-seed 3-run `dev` noise floor (`experiments/noise_floor_dev.json`, before forwarding `seed=42`):** Run totals `18/23`, `16/23`, `17/23`; `exact_text_stability = 8/29 (0.2759, 95% Wilson CI [0.1470, 0.4572])`; `answer_passed` flip rate `8/23 (0.3478, [0.1881, 0.5511])` (`fastapi-02, -07, -13, -16, -26, -32, -34, -36`).
