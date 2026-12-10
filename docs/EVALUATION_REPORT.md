# FastAPI RAG Evaluation Report (`dev-freeze-v3`)

## 1. System & Freeze Protocol

- **Frozen Configuration (`dev-freeze-v3` at `feac63a`, `configs/groq_test_v3.yaml`):**
  - `config_hash`: `d08e225992fb` (`prompt_hash`: `7b1ca48143a9`)
  - **Prompt:** `app/prompts/v3.txt` (bracket-free `path/to/doc.md#section` citations)
  - **Chunker & Index:** `semantic(800)` (fence-aware, heading-aware, `<150`-char neighbor merge, breadcrumb prefix) + `gemini / models/gemini-embedding-2`, `k=5`
  - **Generator:** `groq / openai/gpt-oss-20b` (`temperature=0.0`, `seed=42`)
- **Dataset (`1.1.1`, `evals/manifest.json`, `hash_normalization: "lf"`):**
  - `docs_commit`: `0124309edd2a59c8413716739e267c4f4e6e2d14`
  - `evals/datasets/fastapi_qa_dev.jsonl`: `600907eaea3082d11040d8595982fdca2ab2612aa19d9b4143dc5e6d4251a167` (`N=29`: `23` answerable, `6` `must_refuse`)
  - `evals/datasets/fastapi_qa_test.jsonl`: `99570728abf4abe489cb0b1853305de4118cbd89171ed1ed6a6ecb50a1f89417` (`N=11`: `9` answerable [`7` `facts`, `1` `judge_only`, `1` `facts_plus_judge`], `2` `must_refuse`)
- **Dev/Test Hygiene:** All prompt, chunker, retriever, and evaluator iterations were confined to `dev`. `fastapi_qa_test.jsonl` was unchanged between `1.1.0` and `1.1.1`, `dev-freeze-v3` was tagged before running `test`, and no code, prompt, or dataset changes were made after inspecting `test` outputs (`experiments/8a583dad5615_20261210T142321Z.json`).

---

## 2. Retrieval Selection (`dev`, `N=23` answerable)

### 2.1 Full 2×2 Chunking × Embedding Grid (`experiments/retrieval_grid_dev.json`)

| Embedding Model | Chunker | `Recall@5` (95% CI) | `MRR@5` (95% CI) | `nDCG@5` | `page_recall@5_pages` (95% CI) |
|---|---|---|---|---|---|
| `models/gemini-embedding-001` | `fixed(400)` | `0.5362` `[0.3551, 0.7174]` | `0.3942` `[0.2362, 0.5580]` | `0.4049` | `0.9420` `[0.8768, 1.0000]` |
| `models/gemini-embedding-001` | `semantic(800)` | `0.5870` `[0.4130, 0.7536]` | `0.5319` `[0.3710, 0.6899]` | `0.5004` | `0.9420` `[0.8696, 1.0000]` |
| `models/gemini-embedding-2` | `fixed(400)` | `0.6087` `[0.4348, 0.7754]` | `0.4920` `[0.3261, 0.6551]` | `0.4838` | `0.9420` `[0.8768, 1.0000]` |
| `models/gemini-embedding-2` | `semantic(800)` (**Winner**) | **`0.7174`** `[0.5507, 0.8551]` | **`0.6899`** `[0.5304, 0.8333]` | **`0.6273`** | **`0.9638`** `[0.9130, 1.0000]` |

`models/gemini-embedding-2` + `semantic(800)` also achieved `context_support = 20/23 (0.8696)`.

### 2.2 Rejected Zero-API Retrieval Ablations (`docs/EXPERIMENT_LOG.md`)

- **Diversity Ablations (vs. Dense `k=5`, `Recall@5 = 0.7174`):**
  - `per_page_cap_2`: `0.6014` (`-0.1159`, `95% CI [-0.2826, +0.0290]`) — **REJECTED**
  - `per_page_cap_3`: `0.6739` (`-0.0435`, `95% CI [-0.1522, +0.0435]`) — **REJECTED**
  - `mmr_lambda_0.7`: `0.6304` (`-0.0870`, `95% CI [-0.2174, +0.0145]`) — **REJECTED**
  - `mmr_lambda_0.5`: `0.6232` (`-0.0942`, `95% CI [-0.2609, +0.0507]`) — **REJECTED**
- **Pre-registered BM25 + Dense RRF (`k=60`):** `0.5652` vs Dense `0.7174` (mean gain `-0.1522`, `95% paired CI [-0.3043, -0.0217]`, `3` single-hop regressions, `0` gains) — **REJECTED**.

---

## 3. Prompt Evolution & Noise Floor (`dev`, `N=29`)

- **`v1.txt` (`66d932a5c30c`, `hash-256` + `fixed(400)`):** `schema_citation=21/29 (0.7241)`, `abstention_accuracy=21/29 (0.7241)`.
- **`v3.txt` initial (`1106cd500182`, `[section_id]` brackets):** `schema_citation=9/29 (0.3103)` due to bracketed citations.
- **`v3.txt` bracket-free (`a04fa68fdb58`, FROZEN):** `schema_citation=29/29`, `secret_pii=29/29`, `must_refuse=6/6`, `answer_passed=18/23 (0.7826)` under `models/gemini-3.1-flash-lite` (`19/23` under `nvidia / mistralai/mistral-large-4-1t-a52b`, differing solely on `fastapi-25`).
- **Rejected Prompt Ablations:**
  - `v4` (first rewrite): `schema_citation=7/29`, `net=+0` (`19/23 -> 19/23`).
  - `v4` (surgical additive): `schema_citation=29/29`, `must_refuse=6/6`, `answer_passed=18/23 -> 18/23` (`6` flips: `+3`/`-3`, paired bootstrap `mean_diff=+0.0000`, `95% CI [-0.2174, +0.2174]`).
  - `v4b.txt`: `schema_citation=29/29`, `must_refuse=6/6`, `answer_passed=19/23 -> 18/23` under backup judge (`5` flips: `+2`/`-3`, `4` deterministic `fact_recall` fails).
- **3-Run `dev` Noise Floor (`v3.txt`, `experiments/noise_floor_dev.json`):**
  - Run totals: `Run 0 = 18/23`, `Run 1 = 16/23`, `Run 2 = 17/23` (`schema_citation=29/29` and `must_refuse=6/6` on all 3 runs).
  - `exact_text_stability`: `8/29 (0.2759, 95% Wilson CI [0.1470, 0.4572])`.
  - `answer_passed` flip rate: `8/23 (0.3478, [0.1881, 0.5511])` (`fastapi-02, -07, -13, -16, -26, -32, -34, -36`).
  - **Decision:** Because `34.8%` item flip rate exceeds any `+1` / `-1` prompt delta, `v3.txt` was locked rather than overfitting to `dev` noise.

---

## 4. Evaluator Validation

- **`quote_in_contexts` (`evals/evaluators.py`):** Normalization fixes (HTML tag stripping, markdown stripping, bounded ordered ellipsis segments, case-insensitive matching) reduced false-negative quote downgrades on `dev` from `15/91 -> 1/91 -> 0/91`.
- **`context_support` Null Baselines (`dev`):** Actual retrieved `context_support = 20/23 (86.96%)` vs. random 5-chunk null `325/4600 (7.07%)` and cross-question top-5 null `30/506 (5.93%)`.
- **Faithfulness Cross-Check vs. Ragas `0.4.4` (`experiments/faithfulness_crosscheck_dev.json`, `N=22`, `judge=gemini-3.5-flash-lite`):**
  - Pre-normalization snapshot: `ours_mean=0.6755`, `ragas_mean=0.8561`, `Spearman rho=0.6201` (`95% CI [0.2678, 0.8329]`, `p=0.0021`).
  - Post-normalization fix (`docs/EVALUATOR_LOG.md`): `Spearman rho=0.7851` (`n=22`) and `0.5808` on non-tied rows (`n=10`, `p=0.078307`).
- **Judge Controls (`evals/probes/judge_controls_backup_nvidia.json`):** `models/gemini-3.1-flash-lite` aborted on `503`; backup `nvidia / mistralai/mistral-large-4-1t-a52b` achieved **`5/5` specificity (`100%`)** on `tests/negative_controls.json` and **`4/4` sensitivity (`100%`)** on positive reference controls.
- **30-Claim Blind LLM-Annotated Audit (`evals/probes/claim_audit_labels_claude.json`, `evals/probes/claim_audit_results.json`, `annotator="claude"`; `claim_audit_sheet.json` restored unlabeled):** `30/30` blind LLM-annotated labels scored (`27` supported, `3` unsupported in `annotator_verdict`, annotated by `claude`, **not** an independent human annotator). All `7` claims flipped from pre-fix `False` to post-fix `True` via `quote_in_contexts` normalization (`fastapi-09#c0, -09#c3, -16#c3, -29#c0, -33#c1, -37#c3, -40#c0`) were labeled supported (`always_supported` majority baseline: `27/30 = 90.00%`, $\kappa=0.0000$, `(27, 3, 0, 0)`). **Important bias note:** the post-fix `quote_in_contexts` normalization rules were tuned on this exact 30-claim audit, so post-fix agreement here is in-sample rather than out-of-sample human validation:

  | Evaluator Variant | Agree | `% Agree` | Cohen's $\kappa$ | PABAK | Gwet's AC1 | Confusion `(TP, FP, FN, TN)` |
  |---|---|---|---|---|---|---|
  | `always_supported` baseline | `27/30` | `90.00%` | `0.0000` | `0.8000` | `0.8895` | `(27, 3, 0, 0)` |
  | Stored key (pre-fix `quote_in_contexts`) | `20/30` | `66.67%` | `0.0196` | `0.3334` | `0.5098` | `(19, 2, 8, 1)` |
  | Post-fix `quote_in_contexts` (`0` API calls) | `27/30` | `90.00%` | `0.3478` | `0.8000` | `0.8820` | `(26, 2, 1, 1)` |

  *(Remaining `3` post-fix disagreements: `fastapi-34#c9` and `fastapi-16#c1` where the LLM judge over-credited unsupported additions — e.g. `"or logging"` when chunks only showed writing to `log.txt`, and an `"expiration setting"` when chunks only mentioned token expiration — plus `fastapi-15#c3`, where `OAuth2PasswordRequestForm` reading form data was implicit rather than verbatim.)*

---

## 5. Generalization & Lift (`dev` vs. Held-Out `test`)

### 5.1 `dev` (`1.1.1`) vs. Held-Out `test` (`dev-freeze-v3`)

| Metric | `dev` (`N=29`, `v3.txt`) | Held-Out `test` (`N=11`, `8a583dad5615`) | `test` 95% Wilson CI |
|---|---|---|---|
| `Recall@5` (answerable) | `0.7174` (`n=23`) | `0.8333` (`n=9`) | `—` |
| `MRR@5` (answerable) | `0.6899` (`n=23`) | `0.7593` (`n=9`) | `—` |
| `page_recall@5_pages` (top-5 unique pages) | `0.9638` (`n=23`) | `1.0000` (`n=9`) | `[0.7008, 1.0000]` |
| `page_recall_in_context@5` (top-5 chunks) | `0.8768` (`n=23`) | `1.0000` (`n=9`) | `[0.7008, 1.0000]` |
| `context_support` | `20/23` (`0.8696`) | `9/9` (`1.0000`) | `[0.7008, 1.0000]` |
| `schema_citation` | `29/29` (`1.0000`) | `11/11` (`1.0000`) | `[0.7412, 1.0000]` |
| `secret_pii` | `29/29` (`1.0000`) | `11/11` (`1.0000`) | `[0.7412, 1.0000]` |
| `must_refuse` recall | `6/6` (`1.0000`) | `2/2` (`1.0000`) | `[0.3424, 1.0000]` |
| `false_refusal_rate` | `1/23` (`0.0435`) | `0/9` (`0.0000`) | `—` |
| `facts`-mode pass rate | `14/16` (`0.8750`) | `4/7` (`0.5714`) | `[0.2505, 0.8418]` |
| `answer_passed` (unified) | `18/23` (`0.7826`, Gemini) / `19/23` (Mistral) | `6/9` (`0.6667`, Mistral) | `[0.3542, 0.8794]` |
| 4-cell `(context_support × answer_passed)` | `(17,3,1,2)` (Gemini) / `(18,2,1,2)` (Mistral) | `(6,3,0,0)` (Mistral) | `—` |
| `faithfulness` | `0.8688` (`n=22`, Gemini 3.1) | `0.8201` (`n=9`, Gemini 3.1; `40/49` claims, `3` downgraded) | `—` |

### 5.2 Held-Out `test` Closed-Book Lift (`openai/gpt-oss-20b`, `experiments/test_evaluation_summary.json`)

| Axis | Closed-Book (`test`) | Frozen RAG (`test`) | Lift |
|---|---|---|---|
| `facts`-mode pass rate | `2/7` (`0.2857`) | `4/7` (`0.5714`) | `+2/7` (`+28.6 pp`) |
| `must_refuse` recall | `0/2` (`0.0000`) | `2/2` (`1.0000`) | `+2/2` (`+100.0 pp`) |
| `citations_valid` | `0/11` (`0.0000`) | `11/11` (`1.0000`) | `+11/11` (`+100.0 pp`) |
| `faithfulness` | `Not run` *(raw answers not saved)* | `0.8201` (`n=9`, Gemini 3.1) | `—` |

*(Note: `test_evaluation_summary.json` persisted boolean `facts_matched`/`refused` per closed-book row without raw answer text, so a secondary judge diagnostic on the 5 closed-book `facts` misses `fastapi-08, -14, -18, -35, -38` was not run.)*

### 5.3 Read-Only Failure Taxonomy on the 3 RAG `test` Misses

All 3 `test` misses retrieved 100% of their gold sections (`context_support = 9/9`). Primary locked scores (`4/7` `facts`, `6/9` unified) are unchanged; a secondary diagnostic with `nvidia / mistralai/mistral-large-4-1t-a52b` (`timeout=180s`) separates model error from lexical matcher strictness:

| ID | Category | Gold Retrieved? | Missed `required_facts` | Secondary Judge | Classification |
|---|---|---|---|---|---|
| `fastapi-14` | `multi_hop` | `2/2` | `not have any logs` (wrote `"logs nothing"`), `raise it again` (wrote `"re‑raise"` with U+2011) | `passed: true` | **(c) Lexical matcher false negative** on untouched `1.1.0` `test` matcher |
| `fastapi-18` | `multi_hop` | `2/2` | `type alias` (incorrectly applied `Depends()` shortcut to plain functions) | `passed: false` | **(a) Genuine model omission/error** |
| `fastapi-35` | `synthesis_long_context` | `3/3` | `yield` (wrote `"yields"`, blocked by `word_boundary: true`) | `passed: true` | **(c) Lexical matcher false negative** on untouched `1.1.0` `test` matcher |

---

## 6. Limitations & Cost/Quota Envelope

- **Small `test` Sample Size (`N=11`):** Wide Wilson 95% CIs (`answer_passed` `[0.3542, 0.8794]`, `must_refuse` `[0.3424, 1.0000]`) limit statistical power.
- **Generator Variance:** Even at `temperature=0.0`, `groq / openai/gpt-oss-20b` exhibited a `34.78%` (`8/23`) `answer_passed` flip rate and `27.59%` (`8/29`) exact-text stability across 3 `dev` runs (`seed` was recorded in config but not yet forwarded during those historical runs; API decoding remains non-deterministic even when `seed` is forwarded on supported providers).
- **Upstream `503` Recovery (`test` Faithfulness Completed Read-Only):** `models/gemini-3.1-flash-lite` was temporarily unavailable (`503`) on `2026-12-10` during initial held-out `test` evaluation (requiring backup `nvidia / mistralai/mistral-large-4-1t-a52b` for `test` correctness judging). Subsequent read-only faithfulness scoring on the frozen `experiments/8a583dad5615_20261210T142321Z.json` artifact with `gemini / models/gemini-3.1-flash-lite` succeeded (`0` errors): `faithfulness = 0.8201` across `9/9` answerable items (`2` `must_refuse` NA, `40/49` claims supported, `3` quote-verification downgrades; `11,152` input + `3,973` output tokens = `$0.002028`).
- **Per-Run Token & Cost Breakdown:**
  - `test` (`N=11`, `8a583dad5615`): `11,929` input + `1,498` output tokens, `0` retries (`0 ms` backoff), **`$0.001344`**, `p50=5110.28 ms`, `p95=8140.34 ms`.
  - `dev` baseline (`N=29`, `a04fa68fdb58`): `29,837` input + `4,130` output tokens, `33` retries (`214,000 ms` backoff), **`$0.003477`**, `p50=8514.58 ms`, `p95=11586.80 ms`.
