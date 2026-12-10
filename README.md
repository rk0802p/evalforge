# evalforge

[![CI](https://github.com/rk0802p/LLM-Evaluation-Pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/rk0802p/LLM-Evaluation-Pipeline/actions/workflows/ci.yml)

Reproducible, anti-leakage RAG Q&A evaluation pipeline over a pinned 25-page FastAPI documentation corpus, frozen at `dev-freeze-v3` (`v3.txt`, `semantic(800)` + `models/gemini-embedding-2`, `k=5`, `groq / openai/gpt-oss-20b`).

## Architecture & Reports
- **Pipeline (`app/`):** Config-hashed settings (`config_hash`, `run_hash`), fence- and heading-aware chunking (`semantic(800)`), FAISS retrieval, pluggable OpenAI-compatible/Anthropic/Ollama clients with 429/503 backoff, and versioned JSON-output RAG prompts (`app/prompts/v3.txt`).
- **Evaluation (`evals/`):** Pydantic v2 schema, SHA-256 dataset manifest (`evals/manifest.json`), page-grouped `dev`/`test` splits (`N=29`/`11`), deterministic evaluators (`schema_citation`, `secret_pii`, `abstention`, `fact_recall`, `latency_cost`), atomic-claim faithfulness (`quote_in_contexts`), and blind audit tooling (`evals/judge_audit.py`).
- **Artifacts & Tests (`experiments/`, `tests/`):** Timestamped JSON experiment artifacts keyed by `run_hash`, plus unit, contract, and evaluator test suites.
- **Docs:** [Evaluation Report](docs/EVALUATION_REPORT.md) | [Experiment Log](docs/EXPERIMENT_LOG.md) | [Evaluator Log](docs/EVALUATOR_LOG.md)

## Headline Results (`dev-freeze-v3`)

| Metric | `dev` CLI (`N=29`, `1.1.1`, 3 runs) | Held-Out `test` (`N=11`, `1.1.0`) | Closed-Book `test` Lift |
|---|---|---|---|
| `Recall@5` / `page_recall@5_pages` / `page_recall_in_context@5` (answerable) | `0.7174` / `0.9638` / `0.8768` (`n=23`) | `0.8333` / `1.0000` / `1.0000` (`n=9`) | - |
| `context_support` (facts in retrieved text) | `20/23` (`86.96%`, CI `[67.87%, 95.46%]`) | `9/9` (`100.0%`) | - |
| `schema_citation` / `secret_pii` | `29/29` / `29/29` | `11/11` / `11/11` | `+11/11` citations |
| `must_refuse` recall | `6/6` (`100.0%`, CI `[60.97%, 100.0%]`) | `2/2` (`100.0%`) | `+2/2` (`0/2 -> 2/2`) |
| `facts`-mode pass rate | `15/16` (`93.75%`, CI `[71.67%, 98.89%]`) | `4/7` (`57.14%`) | `+2/7` (`2/7 -> 4/7`) |
| `answer_passed` (unified) | `20/23` (`86.96%`, SD `0.0`, CI `[67.87%, 95.46%]`) | `6/9` (`66.67%`, Mistral) | - |

- **Held-Out `test` Failure Taxonomy (`6/9` locked vs. `8/9` secondary diagnostic):** All 3 `test` misses (`fastapi-14, -18, -35`) retrieved `100%` of gold sections. Secondary `nvidia / mistralai/mistral-large-4-1t-a52b` diagnostics classify `fastapi-14` (`"logs nothing"` / `"re-raise"`) and `fastapi-35` (`"yields"`) as lexical matcher false negatives on the untouched `1.1.0` `test` matcher (`passed: true`), leaving `fastapi-18` as the sole genuine model error (`8/9` semantic, `6/9` locked).
- **30-Claim Blind LLM-Annotated Audit (`evals/probes/claim_audit_labels_claude.json`, `annotator="claude"`, sheet `claim_audit_sheet.json` restored unlabeled):** Claude-annotated labels (`27` supported, `3` unsupported in `annotator_verdict`; `always_supported` baseline `27/30 = 90.00%`, `kappa=0.0000`) measured agreement pre-fix at `20/30` (`66.67%`, `kappa=0.0196`, PABAK `0.3334`, Gwet's AC1 `0.5098`) and post-fix at `27/30` (`90.00%`, `kappa=0.3478`, PABAK `0.8000`, Gwet's AC1 `0.8820`). *Note: `quote_in_contexts` normalization was tuned on this audit, so post-fix agreement here is in-sample rather than independent human validation.*

## Reproducible Commands
```bash
python -m evals.validate                                  # Schema, grounding, and SHA-256 manifest gates
python -m pytest                                          # Full unit & contract test suite
python -m evals.runner --config configs/groq_dev_v3.yaml  # Guarded dev evaluation (test requires --split test)
python -m evals.judge_audit --mode claims --score         # Score 30-claim LLM-annotated audit (pre/post-fix)
```

## Corpus Source
- **Upstream:** [fastapi/fastapi](https://github.com/fastapi/fastapi) (MIT License)
- **Pinned Commit:** `0124309edd2a59c8413716739e267c4f4e6e2d14` (25 markdown pages in `app/data/fastapi_docs/`, details in [app/data/SOURCE.md](app/data/SOURCE.md))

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
