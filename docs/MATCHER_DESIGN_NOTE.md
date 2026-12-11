# Matcher Design Note: Lemma-Tolerant Fact Matching (Draft — Not Applied)

> **Status:** Design draft only. Do **not** apply to frozen `1.1.0` `test` (`test` `6/9` stays frozen). Any implementation applies **only** to `dev` and a future versioned `1.2.0` dataset.

## 1. Motivation (Observed Matcher False-Rejects)

Read-only inspection in [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) identified 3 lexical matcher false-rejects under `FactRecallEvaluator`:
1. **`fastapi-35` (`test`, `word_boundary=true`):** Candidate wrote *"Define a dependency that **yields** a DB session"*; strict `\byield\b` rejected inflected `yields`.
2. **`fastapi-07` (`dev`, `word_boundary=false`):** Candidate wrote *"declare the specific route `/users/me` before..."*; substring variants checked `declared before` / `defined before` / `placed before` without matching the imperative `declare ... before` / lemma equivalence (`declare`/`declared`/`define`/`defined`).
3. **`fastapi-14` (`test`, `word_boundary=false`):** Candidate wrote *"logs nothing"* (synonym of `not have any logs`) and *"re‑raise"* with Unicode U+2011 non-breaking hyphen (missed ASCII `reraise` / `raise it again`).

## 2. Proposed Changes (for `1.2.0` / `dev` only)

### A. Explicit `FactSpec.lemma_forms` / Inflection Expansion (Opt-In per `FactSpec`)
Rather than running a blind stemmer globally (which risks over-matching unrelated Python identifiers like `class` vs `classes` or `path` vs `paths`), add an opt-in inflection / lemma rule on `FactSpec` (e.g., `allow_inflections: bool = False`, default `False` for backward compatibility):
- When `allow_inflections=True` and `word_boundary=True`, expand regular verb/noun inflections cleanly using a small deterministic suffix table (no external NLP runtime dependency):
  - `{base, base+s, base+ed, base+ing}` (handling trailing `e` drop such as `declare` -> `declaring`, `declared`, `declares`; `define` -> `defining`, `defined`, `defines`; `yield` -> `yields`, `yielding`, `yielded`).
- Normalize Unicode dashes (`U+2010..U+2015`, `U+2212`) to ASCII `-` (and optionally strip `-` for `re-?raise` variants) inside `normalize_for_match` in `evals/evaluators.py`.
- Keep `case_sensitive=True` API identifiers (`BaseModel`, `Query`, `Path`, `Depends()`) strictly untouched (`allow_inflections=False`).

### B. `declared` / `defined` Synonym & Proximity Pair
- For ordering rules (`fastapi-07`), add explicit `1.2.0` fact variants or bounded proximity pattern (`(?:declare|declared|define|defined|place|placed)\b.{0,40}\bbefore\b`) while keeping directional order (`route A before route B`) validated by `AnswerJudgeEvaluator` in `facts_plus_judge`.

## 3. Negative-Control Plan (Required Before Merging to `1.2.0`)

Before enabling any lemma-tolerant matching on `dev` / `1.2.0`, verify **zero false-positive regressions** across 4 negative-control buckets:
1. **Directional reversal controls (must FAIL):**
   - *"Because routes are evaluated in order, define `/users/{user_id}` before `/users/me`"* -> must still FAIL `facts_plus_judge` (even if `define ... before` matches `FactRecallEvaluator`, `AnswerJudgeEvaluator` rejects the reversed order).
2. **Negation-window controls (must FAIL):**
   - *"FastAPI does not yield a session here"*, *"Dependencies are never declared before routing"* -> the 6-token same-sentence `FACT_NEGATION_TOKENS` window must still flag `"not"` / `"never"` before the inflected/lemmatized match (`yield`, `declared`) and mark `negated=True, passed=False`.
3. **Identifier / substring isolation controls (must FAIL):**
   - `yield_from_helper` or `my_declared_var` must NOT match `\b(yield|yields|yielding|yielded)\b` (underscore remains part of `\w`, so `\b` blocks snake_case identifiers).
   - `Path` (`case_sensitive=True, word_boundary=True`) must NOT match `paths` or `pathlib`.
4. **Existing `tests/negative_controls.json` + `reference_answer` gate:**
   - All `5/5` negative controls and `python -m evals.validate` (grounding, reference self-pass, discrimination lint) must pass with `0` regressions.
