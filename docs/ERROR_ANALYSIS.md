# Read-Only Error Analysis (`dev-freeze-v3`)

> Read-only failure inspection of the **3 persistent `dev` failures** (`experiments/cli_noise_floor/f200117168a5_20261210T220614Z.json`, failing across all 3 CLI runs) and the **3 held-out `test` failures** (`experiments/8a583dad5615_20261210T142321Z.json`). No prompts, retrieval, matchers, or datasets were modified.

## Summary

| Split | ID | `score_mode` | Primary Failure Category | Root Cause |
|---|---|---|---|---|
| `dev` | `fastapi-02` | `facts` | `generation` | Retrieved `import-pydantics-basemodel` (`rank 3`) but omitted `BaseModel` from the answer (`pydantic` matched). |
| `dev` | `fastapi-07` | `facts_plus_judge` | `matcher` | Answer and `answer_judge` (`passed=true`) are correct; `fact_recall` missed `"declared before"` on `"declare the specific route /users/me before..."`. |
| `dev` | `fastapi-27` | `judge_only` | `generation` | Retrieval missed Hop 2 (`dependencies-in-path-operation-decorators.md`); answer covered only middleware and omitted dependencies (`answer_judge: passed=false`). |
| `test` | `fastapi-14` | `facts` | `matcher` | Retrieved `2/2` gold sections; `"logs nothing"` and `"re‑raise"` (U+2011) missed strict substring/variant patterns. |
| `test` | `fastapi-18` | `facts` | `generation` | Retrieved `2/2` gold sections; omitted `type alias` (`Annotated` alias) and misapplied `Depends()` shortcut to plain functions. |
| `test` | `fastapi-35` | `facts` | `matcher` | Retrieved `3/3` gold sections; `"yields"` failed `word_boundary: true` on canonical `yield`. |

---

## Persistent `dev` Failures (`f200117168a5_20261210T220614Z.json`)

### `fastapi-02` (`facts`) — Category: `generation`
- **Retrieved section IDs (`k=5`):** `tutorial/body.md#declare-it-as-a-parameter`, `tutorial/body.md#create-your-data-model`, `tutorial/body.md#import-pydantics-basemodel` *(gold)*, `tutorial/body.md#create-your-data-model`, `tutorial/body.md#results`
- **Required facts:**
  - `BaseModel` (`case_sensitive=true, word_boundary=true`) -> **`matched: false`**
  - `pydantic` (`variants=["Pydantic"]`) -> `matched: true` (`"pydantic"`)
- **Raw answer:**
  > Declare it as a parameter in the path operation by adding a function argument of the Pydantic model type, e.g. `async def create_item(item: Item):`.
- **Judge reasoning (`answer_judge`):** `status="na"` (`score_mode=facts`: scored deterministically by `fact_recall`).
- **Diagnosis:** Gold section was retrieved at rank 3, yet the generator omitted `BaseModel` (writing `"Pydantic model type"` and `Item` without showing `class Item(BaseModel)`).

### `fastapi-07` (`facts_plus_judge`) — Category: `matcher`
- **Retrieved section IDs (`k=5`):** `tutorial/path-params.md#order-matters` *(gold, ×2)*, `tutorial/path-params.md#data-validation`, `tutorial/path-params-numeric-validations.md#order-the-parameters-as-you-need` *(×2)*
- **Required facts (`report_as="coverage"`):**
  - `evaluated in order` (`variants=["matched in order", "checked in order", "order matters", "top-to-bottom", "in the order", "order they are defined"]`) -> `matched: true` (`"in the order"`)
  - `declared before` (`variants=["defined before", "placed before", "before /users/{user_id}", "route first", "/users/me\") before"]`) -> **`matched: false`**
- **Raw answer:**
  > Because FastAPI evaluates path operations in the order they are defined, the generic path `/users/{user_id}` will match `/users/me` before the specific `/users/me` route if the generic route is declared first. To fix it, declare the specific route `/users/me` before the generic `/users/{user_id}` route in your code.
- **Judge reasoning (`answer_judge`, `passed: true`):**
  > The candidate correctly identifies that path operations are evaluated in order and that the generic route matches 'me' if declared first. It provides the correct solution by instructing to declare the specific route before the generic one.
- **Diagnosis:** Both the answer and the LLM judge verdict are correct; `facts_plus_judge` failed solely because `fact_recall` missed `"declare the specific route /users/me before..."` (paraphrase of `"declared before"`).

### `fastapi-27` (`judge_only`) — Category: `generation`
- **Retrieved section IDs (`k=5`):** `tutorial/middleware.md#before-and-after-the-response` *(gold Hop 1)*, `advanced/events.md#lifespan-events`, `tutorial/middleware.md#middleware`, `tutorial/middleware.md#create-a-middleware`, `advanced/events.md#startup-event` *(missed gold Hop 2: `tutorial/dependencies/dependencies-in-path-operation-decorators.md#add-dependencies-to-the-path-operation-decorator`)*
- **Required facts (`report_as="judge_only"`, info only `1/2`):**
  - `middleware` -> `matched: true`
  - `dependencies` (`variants=["dependency"]`) -> **`matched: false`**
- **Raw answer:**
  > Use a middleware: define an @app.middleware("http") function that runs before the request reaches the route and after the response is generated.
- **Judge reasoning (`answer_judge`, `passed: false`):**
  > The candidate answer fails to mention dependencies, which is a required fact for this question. It also fails to distinguish between the two approaches (middleware vs dependencies) as requested by the expected behavior, instead providing only one option.
- **Diagnosis:** Retrieval missed the second gold section (`dependencies-in-path-operation-decorators.md`), and the generator produced a single-interpretation answer covering only middleware.

---

## Held-Out `test` Failures (`8a583dad5615_20261210T142321Z.json`)

### `fastapi-14` (`facts`) — Category: `matcher`
- **Retrieved section IDs (`k=5`):** `tutorial/dependencies/dependencies-with-yield.md#dependencies-with-yield-and-except` *(gold, ×3)*, `tutorial/dependencies/dependencies-with-yield.md#always-raise-in-dependencies-with-yield-and-except` *(gold, ×2)*
- **Required facts:**
  - `500` (`variants=["Internal Server Error"]`) -> `matched: true`
  - `not have any logs` (`variants=["no logs", "no error logs", "nothing is logged", "not logged", "without logging"]`) -> **`matched: false`**
  - `raise it again` (`variants=["reraise", "raise the original", "raise the exception"]`) -> **`matched: false`**
- **Raw answer:**
  > The client receives an HTTP 500 Internal Server Error. The server logs nothing about the error because the exception was swallowed in the dependency. The fix is to re‑raise the caught exception (or raise a new HTTPException) inside the dependency so FastAPI can log it and propagate the error to the client.
- **Judge reasoning:** Not invoked on `score_mode=facts` in `8a583dad5615`; secondary NVIDIA diagnostic in `EVALUATION_REPORT.md` marked `passed: true`.
- **Diagnosis:** `2/2` gold sections retrieved and answer is semantically accurate; `"logs nothing"` and `"re‑raise"` (Unicode U+2011 non-breaking hyphen) missed exact substring variants.

### `fastapi-18` (`facts`) — Category: `generation`
- **Retrieved section IDs (`k=5`):** `tutorial/dependencies/index.md#share-annotated-dependencies` *(gold)*, `tutorial/dependencies/classes-as-dependencies.md#shortcut` *(gold, ×2)*, `tutorial/dependencies/classes-as-dependencies.md#type-annotation-vs-depends`, `tutorial/dependencies/index.md#share-annotated-dependencies`
- **Required facts:**
  - `type alias` (`variants=["reusable variable"]`) -> **`matched: false`**
  - `Depends()` (`variants=["Depends( )"]`) -> `matched: true`
- **Raw answer:**
  > Use the shortcut syntax: declare the dependency as the type of the parameter and call `Depends()` without a parameter, e.g. `commons: Annotated[CommonQueryParams, Depends()]` for classes or `commons: CommonQueryParams = Depends()` for plain functions. This keeps the type information while avoiding the repeated `Annotated[X, Depends(X)]` pattern.
- **Judge reasoning:** Not invoked on `score_mode=facts` in `8a583dad5615`; secondary NVIDIA diagnostic in `EVALUATION_REPORT.md` marked `passed: false`.
- **Diagnosis:** `2/2` gold sections retrieved, but the generator omitted the `Annotated` `type alias` pattern and incorrectly claimed `Depends()` shortcut works for plain functions (`commons: CommonQueryParams = Depends()`).

### `fastapi-35` (`facts`) — Category: `matcher`
- **Retrieved section IDs (`k=5`):** `tutorial/dependencies/dependencies-with-yield.md#a-database-dependency-with-yield` *(gold)*, `tutorial/dependencies/dependencies-with-yield.md#a-dependency-with-yield-and-try` *(gold)*, `tutorial/dependencies/dependencies-with-yield.md#using-context-managers-in-dependencies-with-yield`, `tutorial/dependencies/index.md#share-annotated-dependencies` *(gold, ×2)*
- **Required facts:**
  - `yield` (`word_boundary=true`) -> **`matched: false`**
  - `finally` (`variants=["try/finally", "try ... finally"]`) -> `matched: true`
  - `type alias` (`variants=["reusable variable"]`) -> `matched: true`
- **Raw answer:**
  > Define a dependency that yields a DB session and closes it in a finally block, then create an Annotated type alias for that dependency and use it in all routes. This gives you a per‑request session that is always closed, even on errors, without retyping the type each time.
- **Judge reasoning:** Not invoked on `score_mode=facts` in `8a583dad5615`; secondary NVIDIA diagnostic in `EVALUATION_REPORT.md` marked `passed: true`.
- **Diagnosis:** `3/3` gold sections retrieved and answer is accurate; `"yields"` was blocked by `word_boundary=true` on `yield`.
