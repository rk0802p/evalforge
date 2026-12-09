# Dataset Changelog

## 1.0.1 (2026-12-09)
- fact repair, no scored runs yet (replaced arbitrary identifier `required_facts` in `fastapi-17`, `fastapi-33`, `fastapi-34`, `fastapi-38`, `fastapi-39` with documented FastAPI concepts/APIs).

## 1.0.0 (2026-12-09)
- Expanded and reviewed full 40-example golden dataset across 25 pinned FastAPI documentation pages (`0124309edd2a59c8413716739e267c4f4e6e2d14`).
- Ran global primary-page-grouped, category-stratified split (`seed=42`) into `fastapi_qa_dev.jsonl` (29 examples) and `fastapi_qa_test.jsonl` (11 examples) with 0 primary-page overlap.
- Retired `fastapi_qa_draft_34.jsonl` after pooling into frozen dev/test splits.

## 0.1.0 (2026-12-09)
- Initial migration of the 6 starter examples to the Phase 2 Pydantic v2 schema (`evals/schema.py`).
- Pinned FastAPI corpus to commit `0124309edd2a59c8413716739e267c4f4e6e2d14`.
- Stratified split into `fastapi_qa_dev.jsonl` (4 examples) and `fastapi_qa_test.jsonl` (2 examples).
