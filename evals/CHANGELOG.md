# Dataset Changelog

## Provenance & Hashing Protocol (2026-12-11)
- Folded `corpus_sha256` (LF-normalized SHA-256 over resolved `app/data/fastapi_docs/*.md` text) into `EvalConfig.config_hash` and `EvalConfig.run_hash`, and recorded `corpus_sha256`, `git_sha`, `chunking_strategy`, `chunker_params`, `judge_provider`, and `judge_model` on every `ExperimentReport`.
- **Hash change notice:** Going forward, `config_hash` and `run_hash` values differ from historical `d08e225992fb` / `f200117168a5` / `a04fa68fdb58` artifacts (no dataset rows or prompts changed).

## 1.1.1 (2026-12-09)
- `dev`-only matcher variant repair (facts changed after inspecting `dev` outputs; no edits to `test` split): added `"in the order"`, `"order they are defined"`, `"route first"`, `"/users/me") before` to `fastapi-07` variants, and `"simple (singular) type"` to `fastapi-32` variants.
- Manifest SHA-256 hashes normalized to canonical LF (`\n`) for cross-platform CI reproducibility (hashing protocol change only; zero dataset row changes).
- **Amendment (2026-12-10, hashing protocol):** Added `hash_normalization: "lf"` to `evals/manifest.json` and normalized `\r\n` -> `\n` in `evals/freeze.py` and `tests/test_schema_and_manifest.py` (protocol change only; zero dataset rows changed).
- **Facts frozen as of `1.1.1`:** further edits only for demonstrably wrong facts, each logged in this changelog.

## 1.1.0 (2026-12-09)
- Facts repaired by the three-property demand/grounding/surface-robustness rule after inspecting closed-book outputs AND after one scored `dev` run on `1.0.1` (superseded). Note: the closed-book probe read `test` rows; no RAG evaluation scores exist on `test`.
- Backward-compatible schema extension (`FactSpec`, `score_mode`, `lint_waivers`): `ambiguous` examples (`fastapi-25`..`-28`) set to `judge_only`; `adversarial` (`fastapi-29`..`-32`) and `fastapi-07` set to `facts_plus_judge`.
- Added hard `reference_answer` self-pass gate, discrimination lint (with explicit waivers for `fastapi-11` `Path` and `fastapi-37` `@app.`), and cross-match info lint in `evals/validate.py`.

## 1.0.1 (2026-12-09)
- Fact repair after inspecting closed-book probe outputs (which included `test`-split rows such as `fastapi-38`); no RAG scored runs yet. Replaced arbitrary identifier `required_facts` in `fastapi-17`, `fastapi-33`, `fastapi-34`, `fastapi-38`, `fastapi-39` with documented FastAPI concepts/APIs.

## 1.0.0 (2026-12-09)
- Expanded and reviewed full 40-example golden dataset across 25 pinned FastAPI documentation pages (`0124309edd2a59c8413716739e267c4f4e6e2d14`).
- Ran global primary-page-grouped, category-stratified split (`seed=42`) into `fastapi_qa_dev.jsonl` (29 examples) and `fastapi_qa_test.jsonl` (11 examples) with 0 primary-page overlap.
- Retired `fastapi_qa_draft_34.jsonl` after pooling into frozen dev/test splits.

## 0.1.0 (2026-12-09)
- Initial migration of the 6 starter examples to the Phase 2 Pydantic v2 schema (`evals/schema.py`).
- Pinned FastAPI corpus to commit `0124309edd2a59c8413716739e267c4f4e6e2d14`.
- Stratified split into `fastapi_qa_dev.jsonl` (4 examples) and `fastapi_qa_test.jsonl` (2 examples).
