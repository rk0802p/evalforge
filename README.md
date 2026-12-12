# evalforge

[![CI](https://github.com/rk0802p/LLM-Evaluation-Pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/rk0802p/LLM-Evaluation-Pipeline/actions/workflows/ci.yml)

Reproducible, anti-leakage RAG Q&A evaluation pipeline over a pinned 25-page FastAPI documentation corpus, frozen at `dev-freeze-v3` (`v3.txt`, `semantic(800)` + `models/gemini-embedding-2`, `k=5`, `groq / openai/gpt-oss-20b`).

## Results at a glance
- **Retrieval (`dev`, `n=23` -> `test`, `n=9`):** `Recall@5` improved from `0.5362` (`fixed(400)` + `gemini-embedding-001`) to `0.7174` on `dev` (`MRR@5 = 0.6899`, `context_support = 20/23 = 86.96%`) and reached `0.8333` (`context_support = 9/9 = 100%`) on held-out `test`.
- **End-to-End RAG (`dev-freeze-v3`, dataset `1.1.1` on `dev`; `test` rows unchanged since `1.1.0`):** `schema_citation = 100%` (`29/29` `dev`, `11/11` `test`), `secret_pii = 100%`, `must_refuse = 100%` (`6/6` `dev`, `2/2` `test`), `answer_passed = 20/23` (`86.96%`, `0/23` flips across 3 seeded CLI runs) on `dev` and `6/9` (`66.67%` locked under `matcher_version="v1"`; `8/9` semantic after excluding the `fastapi-14` `U+2011` `v1` normalization bug and `fastapi-35` inflection miss) on `test`.
- **Closed-Book Lift (`test`, vs. `openai/gpt-oss-20b`):** `+100.0 pp` `must_refuse` (`0/2 -> 2/2`), `+100.0 pp` `citations_valid` (`0/11 -> 11/11`), and `+28.6 pp` `facts`-mode pass rate (`2/7 -> 4/7`).
- **Faithfulness & Judge Validation:** Atomic-claim faithfulness averaged `0.8594` (SD `0.0299`) on `dev` and `0.8201` on `test`, correlating with `ragas==0.4.4` at Spearman $\rho = 0.7851$ (`n=22`). Full breakdowns are in [Headline Results](#headline-results-dev-freeze-v3) and [Evaluation Report](docs/EVALUATION_REPORT.md).

## Limitations
- **Measurement validity:** `dev` exhibits closed-book saturation (`16/16` parametric on `facts`-mode vs. `14/16` RAG on `a04fa68fdb58`; `23/23` semantic leak); zero human labels exist yet (LLM-vs-LLM agreement only, 9-case judge smoke check, and the 30-claim audit's `90.00%` equals the `always_supported` baseline with `evidence_quote` visible on `2` claims); swapping to Mistral affected `2/9` answerable `test` examples; evaluator test sets are in-sample while `tests/heldout/*.json` is empty (`make heldout` skips); `matcher_version="v1"` has a `U+2011` normalization bug (`fastapi-14`, fixed in `v2` for `dev`/future `1.2.0` while `test` `6/9` stays frozen) and lemma misses (`fastapi-07`, `fastapi-35`).
- **Data & provenance:** `N=40` (`dev=29`, `test=11`) gives wide CIs (`answer_passed` `[0.3542, 0.8794]` at `n=9`, `must_refuse` `[0.3424, 1.0000]` at `n=2`); `dev` informed ~10 iterations; `test` rows were read by the closed-book probe and `9/11` `required_facts` were edited by tooling before any RAG score (`test` unchanged since `1.1.0`); `34/40` rows are `claude_draft` with `0/40` reviewed in `evals/review_log.json` ([Provenance Audit](docs/PROVENANCE.md)); `3` pages share secondary gold sections across splits.
- **Model, infrastructure & open work:** Single generator/embedder/chunker/25-page corpus (`19/29` exact-text stability at `temperature=0.0, seed=42`); CI gates code, hashes, and schema/grounding rather than model quality; human labeling (`claim_audit_sheet_human.json`, `answer_audit_sheet_human.json`), held-out cases (`tests/heldout/*.json`), and `dev` `--judge-all-answerable` remain pending.

## Architecture & Reports
- **Pipeline (`app/`):** Config-hashed settings (`config_hash`, `run_hash`), fence- and heading-aware chunking (`semantic(800)`), FAISS retrieval, pluggable OpenAI-compatible/Anthropic/Ollama clients with 429/503 backoff, and versioned JSON-output RAG prompts (`app/prompts/v3.txt`).
- **Evaluation (`evals/`):** Pydantic v2 schema, SHA-256 dataset manifest (`evals/manifest.json`), page-grouped `dev`/`test` splits (`N=29`/`11`), deterministic evaluators (`schema_citation`, `secret_pii`, `abstention`, `fact_recall`, `latency_cost`), atomic-claim faithfulness (`quote_in_contexts`), and blind audit tooling (`evals/judge_audit.py`).
- **Artifacts & Tests (`experiments/`, `tests/`):** Timestamped JSON experiment artifacts keyed by `run_hash`, plus unit, contract, and evaluator test suites.
- **Docs:** [Evaluation Report](docs/EVALUATION_REPORT.md) | [Provenance Audit](docs/PROVENANCE.md) | [Experiment Log](docs/EXPERIMENT_LOG.md) | [Evaluator Log](docs/EVALUATOR_LOG.md)

## Headline Results (`dev-freeze-v3`)

| Metric | `dev` CLI (`N=29`, `1.1.1`, 3 runs) | Held-Out `test` (`N=11`, `1.1.0`) | Closed-Book `test` Lift |
|---|---|---|---|
| `Recall@5` / `page_recall@5_pages` / `page_recall_in_context@5` (answerable) | `0.7174` / `0.9638` / `0.8768` (`n=23`) | `0.8333` / `1.0000` / `1.0000` (`n=9`) | - |
| `context_support` (facts in retrieved text) | `20/23` (`86.96%`, CI `[67.87%, 95.46%]`) | `9/9` (`100.0%`) | - |
| `schema_citation` / `secret_pii` | `29/29` / `29/29` | `11/11` / `11/11` | `+11/11` citations |
| `must_refuse` recall | `6/6` (`100.0%`, CI `[60.97%, 100.0%]`) | `2/2` (`100.0%`) | `+2/2` (`0/2 -> 2/2`) |
| `facts`-mode pass rate | `15/16` (`93.75%`, CI `[71.67%, 98.89%]`) | `4/7` (`57.14%`) | `+2/7` (`2/7 -> 4/7`) |
| `answer_passed` (unified) | `20/23` (`86.96%`, SD `0.0`, CI `[67.87%, 95.46%]`) | `6/9` (`66.67%`, Mistral) | - |

- **Held-Out `test` Failure Taxonomy (`6/9` locked vs. `8/9` secondary diagnostic):** All 3 `test` misses (`fastapi-14, -18, -35`) retrieved `100%` of gold sections. Secondary `nvidia / mistralai/mistral-large-4-1t-a52b` diagnostics classify `fastapi-14` (`"logs nothing"` / `"re‑raise"` `U+2011` `v1` normalization bug) and `fastapi-35` (`"yields"`) as lexical matcher false negatives on the untouched `1.1.0` `test` matcher (`passed: true`), leaving `fastapi-18` as the sole genuine model error (`8/9` semantic, `6/9` locked).
- **30-Claim Blind LLM-Annotated Audit (`evals/probes/claim_audit_labels_claude.json`, `annotator="claude"`, sheet `claim_audit_sheet.json` restored unlabeled):** Claude-annotated labels (`27` supported, `3` unsupported in `annotator_verdict`; `always_supported` baseline `27/30 = 90.00%`, `kappa=0.0000`) measured agreement pre-fix at `20/30` (`66.67%`, `kappa=0.0196`, PABAK `0.3334`, Gwet's AC1 `0.5098`) and post-fix at `27/30` (`90.00%`, `kappa=0.3478`, PABAK `0.8000`, Gwet's AC1 `0.8820`). *Note: post-fix `90.00%` equals the `always_supported` baseline, `quote_in_contexts` normalization was tuned in-sample on this audit, and `evidence_quote` was visible on `2` claims.*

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
From a fresh clone (Python `>=3.11`):
```bash
git clone https://github.com/rk0802p/LLM-Evaluation-Pipeline.git
cd LLM-Evaluation-Pipeline
python -m pip install -e ".[dev]"
python -m evals.validate
python -m pytest
```
Or with `make`:
```bash
make install
make check
python -m evals.validate
```
