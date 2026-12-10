# evalforge

[![CI](https://github.com/rk0802p/LLM-Evaluation-Pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/rk0802p/LLM-Evaluation-Pipeline/actions/workflows/ci.yml)

Reproducible LLM evaluation pipeline for RAG Q&A systems.

## Corpus Source
- **Upstream:** [fastapi/fastapi](https://github.com/fastapi/fastapi) (MIT License)
- **Pinned Commit:** `0124309edd2a59c8413716739e267c4f4e6e2d14` (25 markdown pages in `app/data/fastapi_docs/`, details in [app/data/SOURCE.md](app/data/SOURCE.md))

## Structure
- `app/`: Config loader (`config_hash`, `run_hash`), corpus section indexer, pluggable LLM clients (OpenAI, Anthropic, Ollama), FAISS vector store, chunker, and versioned RAG prompts.
- `evals/`: Pydantic v2 schema, golden dev/test JSONL datasets, `manifest.json`, validator CLI, closed-book probe, evaluators, and guarded runner.
- `experiments/`: Timestamped JSON experiment artifacts keyed by `run_hash`.
- `tests/`: Unit and contract tests.

## Quickstart
```bash
make install
make check
python -m evals.validate
```

## Limitations
- **Small sample size:** The golden dataset contains 40 examples total (`dev` n=29, `test` n=11), so confidence intervals on `test` metrics are wide and small differences should not be over-interpreted.
- **Secondary-page sharing across splits:** Primary-page overlap between `dev` and `test` is 0, but 3 pages (`tutorial/handling-errors.md`, `tutorial/path-params-numeric-validations.md`, `tutorial/query-params.md`) appear as secondary gold sections in one split while appearing in the other, creating a mild cross-split correlation.
- **Rough difficulty labels:** `easy`/`medium`/`hard` labels are heuristic and largely track question category rather than empirically measured model difficulty; any dev-vs-test score gap should be checked against each split's difficulty mix before diagnosing overfitting.
- **Partial corpus coverage:** The corpus is a 25-page slice of the FastAPI docs (18 core tutorial pages + 7 additional tutorial/advanced pages at commit `0124309edd2a59c8413716739e267c4f4e6e2d14`), not the full FastAPI documentation site.
- **Substring fact limits:** Deterministic substring/variant fact groups cannot encode ordering direction (`fastapi-07`) or premise-rejection polarity (`adversarial` examples), so those examples use `score_mode="facts_plus_judge"` (facts reported as coverage only; judge decides). Additionally, several `FactSpec.variants` partly mirror `reference_answer` phrasing to satisfy the `reference_answer` self-pass gate.
