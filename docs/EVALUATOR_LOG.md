# Phase 3 Evaluator Log

## First-Pass Run Failures (Before Fixes)
1. **`tests/test_evaluators_phase3.py` (`_make_example` schema mismatch):**
   - *Failure:* `ValidationError` on `EvalExample` (`split` and `dataset_version` required, `docs_commit` instead of `source_docs_commit`, and `must_refuse=False` requires non-empty `required_facts`).
   - *Fix:* Updated `_make_example` to use `Split`, `Category`, `Difficulty`, `RefusalSubtype`, `docs_commit`, `dataset_version`, and used `must_refuse=True` for the empty-facts case.
2. **`app/rag.py` & `evals/evaluators.py` (`DocumentChunk.section_ids`):**
   - *Failure:* `AttributeError` / `mypy` error referencing `item.chunk.section_id` when `DocumentChunk` stores `section_ids: list[str]`.
   - *Fix:* Flattened `[sid for item in result.retrieved_chunks for sid in item.chunk.section_ids]`.
3. **`app/prompts/v1.txt` (JSON example braces in `.format()`):**
   - *Failure:* `KeyError: '"answer"'` in `test_rag_pipeline_answers_with_config_hash` because literal `{` and `}` in the JSON schema example were interpreted by `str.format`.
   - *Fix:* Escaped literal JSON braces as `{{` and `}}` in `app/prompts/v1.txt`.

## Second-Pass Refinements (Prompted by Review)
1. **6-token same-sentence negation window in `FactRecallEvaluator`:**
   - Narrowed the negation guard from a 45-character clause window to the same sentence (`[.!?\n]`), checking only the **6 tokens** immediately preceding the matched fact so adversarial premise corrections (e.g., *"That premise is wrong / false premise — FastAPI does support async def"*) pass cleanly.
2. **Contradiction refusal handling in `BidirectionalRefusalEvaluator`:**
   - Added detection for `refused=True` paired with a substantive non-refusal answer body (contradiction -> FAIL on `must_refuse`) and `refused=False` paired with `"I don't know"` text (phrase fallback), while allowing clean refusals that note what the context *does* cover (e.g., *"I don't know based on the provided context; the docs only cover BackgroundTasks."*).
3. **Real closed-book cached generations + held-out separation:**
   - Augmented the 25-case evaluator suites with real cached `openai/gpt-oss-20b` outputs containing natural hedging and negations, and created empty `tests/heldout/` templates for blind human-written cases.
4. **Strict `estimate_cost_usd`:**
   - Changed `estimate_cost_usd` to raise `ValueError` on unpriced models instead of silently returning `0.0`.

## Phase 4 Faithfulness Quote Normalization
- **`quote_in_contexts` (`evals/evaluators.py`):** Normalization fixes (HTML tag stripping, markdown `[label](url)` / `` ` `` / `*` / `_` stripping, bounded ordered ellipsis segments, and case-insensitive matching) were tuned on `dev` split quote-verification failures (`15/91 -> 1/91 -> 0/91` downgrades).
- **Post-normalization Spearman vs. Ragas `0.4.4` (`experiments/faithfulness_crosscheck_dev.json`, `judge=gemini-3.5-flash-lite`):** `Spearman rho=0.7851` on `n=22`, and `0.5808` on non-tied rows (`n=10`, `p=0.078307`).

## Pinned Judge Control Runs (`tests/negative_controls.json` + Reference Positives)
- **`models/gemini-3.1-flash-lite` (`2026-12-10`):** Attempted 5 negative controls + 4 reference-answer positive controls with `5s/15s/30s` backoff (`evals/probes/judge_controls_gemini-3.1-flash-lite.json`). Aborted cleanly on the first item (`fastapi-07` negative control) after 3 consecutive `503 Service Unavailable` responses (`high demand`).
- **Backup Judge `mistralai/mistral-large-4-1t-a52b` (NVIDIA NIM, `2026-12-10`):** After `models/gemini-3.1-flash-lite` returned 2 consecutive `503`s on retry, verified full specificity + sensitivity on the backup judge (`evals/probes/judge_controls_backup_nvidia.json`): **`5/5` negative controls rejected (`100%` specificity)** and **`4/4` reference-answer positive controls accepted (`100%` sensitivity)** (`fastapi-07`, `fastapi-29`, `fastapi-30`, `fastapi-32`).
