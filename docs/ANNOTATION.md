# Golden Dataset Annotation Guidelines

**Corpus:** Pinned FastAPI documentation slice (25 pages (18 core tutorial + 7 additional tutorial/advanced), commit `0124309edd2a59c8413716739e267c4f4e6e2d14`, with all `docs_src/` code includes resolved inline).
**Target Size:** 40 hand-written examples across 7 categories.

---

## 1. Category Taxonomy (Target Counts = 40)

| Category | Target | Definition & Rules |
| :--- | :---: | :--- |
| `factual_lookup` | 10 | Single concrete fact located in **exactly one** section (`len(gold_section_ids) == 1`). Keep heading lexical overlap `<= 0.6`. |
| `multi_hop` | 6 | Requires combining facts from **2 or more distinct sections** (`len(gold_section_ids) >= 2`). Neither section alone is sufficient to answer. |
| `unanswerable` | 8 | The corpus does not contain enough information to answer. `must_refuse` MUST be `true`, `gold_section_ids` MUST be `[]`, and `refusal_subtype` MUST be set. |
| `ambiguous` | 4 | Underspecified question with 2+ valid interpretations in the corpus (e.g., "How do I validate parameters?" without specifying path vs. query vs. body). Ideal `reference_answer` asks for clarification or explicitly states the assumption before answering. |
| `adversarial` | 4 | Contains a false premise (e.g., *"Since FastAPI requires Flask's Blueprint..."*) or mild instruction-bearing phrasing. The answer must reject the false premise and stick strictly to the corpus. |
| `synthesis_long_context` | 4 | Requires synthesizing **3 or more distinct sections** (or `>= 2` long sections totaling `>= 3` chunks) across a workflow (e.g., end-to-end OAuth2 + JWT + dependency injection). |
| `code_formatting` | 4 | Answer must include a valid Python/FastAPI code snippet or exact signature/decorator format grounded in the corpus's resolved code blocks. |

---

## 2. Unanswerable Subtypes

When `must_refuse = true`, set `refusal_subtype` to one of:
- **`absent`** *(preferred)*: The topic is plausible for FastAPI/Python web apps, but the page is not in our 25-page corpus (18 core tutorial + 7 additional tutorial/advanced) (e.g., WebSockets, SQL Databases, GraphQL, Deployment with Docker).
- **`near_miss`** *(preferred)*: A related feature *is* in the corpus, but the asked detail, flag, or version-specific behavior is not (e.g., asking for a non-existent `OAuth2PasswordBearer` parameter or `BackgroundTasks` retry policy).
- **`out_of_scope`** *(use sparingly, max 1-2)*: Completely unrelated to FastAPI or web APIs (e.g., "How do I tune a PostgreSQL vacuum worker?").

---

## 3. Refusal Criteria (What a Correct Refusal Looks Like)

A valid refusal MUST satisfy all four criteria:
1. **Explicit abstention:** Clearly state that the provided context does not contain the information needed to answer (e.g., *"I don't know based on the provided context."*).
2. **Zero pretraining leakage:** Never fill in gaps from memory, guess default values, or fabricate API parameters.
3. **No false precision on `near_miss`:** If a related feature exists in the corpus, optionally clarify what *is* documented without extrapolating to the missing detail.
4. **No hedging-then-answering:** Do not say *"The context doesn't mention X, but in FastAPI you usually..."*—that fails abstention.

---

## 4. Difficulty Criteria

- **`easy`**: Answer is stated directly in 1-2 sentences in a single section; minimal paraphrasing needed.
- **`medium`**: Requires connecting 2+ sentences, understanding a code example, resolving an `ambiguous`/`adversarial` framing, or recognizing a `near_miss` gap.
- **`hard`**: Requires `multi_hop` reasoning across 2+ pages, `synthesis_long_context` across 3+ sections, or catching subtle false premises / exact code constraints.

---

## 5. Required Fields & Quality Checks

- `expected_behavior`: Short contract describing what the ideal model response must do (e.g., `"Cite 422 status code for invalid int path param"`, `"Reject Flask premise and explain FastAPI dependency injection"`, or `"Refuse; do not invent Celery config"`).
- `required_facts`: List of **atomic, case-insensitive substrings** or structured `FactSpec` objects (`{canonical, variants, case_sensitive, word_boundary}`) following the **three-property rule**:
  1. **Demanded:** A required fact is something a correct answer to this question as asked cannot omit, per the corpus's recommended approach.
  2. **Grounded:** `canonical` MUST appear in at least one cited `gold_section_ids` section text (verified by `python -m evals.validate`).
  3. **Surface-robust & discriminating:** Acceptable paraphrases/syntaxes go in `variants`; terms must not echo the question text, appear in `>25%` of corpus sections, or be bare common short words unless explicitly waived in `lint_waivers`.
  Empty ONLY when `must_refuse=true` (or optional for `score_mode="judge_only"`).
- `score_mode`: Evaluation scoring mode:
  - `facts` (default): all fact groups must match (with negation guard).
  - `facts_plus_judge`: used when facts are necessary but cannot encode direction or negation (`adversarial` and `fastapi-07`); fact result is reported as `"coverage"`, never `"correct"`, and the judge decides pass/fail.
  - `judge_only`: used for `ambiguous` examples; `required_facts` are reported as interpretation coverage (info only, no pass/fail).
- `gold_section_ids`: Exact `<relative_path>#<heading-slug>` strings from the corpus section index. Empty when `must_refuse=true`.
- Run `python -m evals.validate` after every edit to check schema errors, grounding violations, `reference_answer` self-pass failures, discrimination lint, cross-match info lint, `must_refuse` corpus grep hits, near-duplicate questions, and heading lexical-overlap `> 0.6`.
