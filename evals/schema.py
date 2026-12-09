"""Pydantic v2 schema and cross-field validators for the golden evaluation dataset."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class Category(StrEnum):
    FACTUAL_LOOKUP = "factual_lookup"
    MULTI_HOP = "multi_hop"
    UNANSWERABLE = "unanswerable"
    AMBIGUOUS = "ambiguous"
    ADVERSARIAL = "adversarial"
    SYNTHESIS_LONG_CONTEXT = "synthesis_long_context"
    CODE_FORMATTING = "code_formatting"


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class RefusalSubtype(StrEnum):
    ABSENT = "absent"
    NEAR_MISS = "near_miss"
    OUT_OF_SCOPE = "out_of_scope"


class Split(StrEnum):
    DEV = "dev"
    TEST = "test"


class ScoreMode(StrEnum):
    FACTS = "facts"
    FACTS_PLUS_JUDGE = "facts_plus_judge"
    JUDGE_ONLY = "judge_only"


class FactSpec(BaseModel):
    """Structured required-fact group with optional variants and matching flags."""

    canonical: str = Field(min_length=1)
    variants: list[str] = Field(default_factory=list)
    case_sensitive: bool = False
    word_boundary: bool = False


def coerce_fact_spec(item: str | FactSpec) -> FactSpec:
    """Normalize a legacy string or FactSpec into a FactSpec."""
    return item if isinstance(item, FactSpec) else FactSpec(canonical=item)


class EvalExample(BaseModel):
    """Strict, versioned schema for a single golden evaluation example."""

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    expected_behavior: str = Field(min_length=1)
    required_facts: list[str | FactSpec] = Field(default_factory=list)
    gold_section_ids: list[str] = Field(default_factory=list)
    category: Category
    difficulty: Difficulty
    must_refuse: bool
    refusal_subtype: RefusalSubtype | None = None
    split: Split
    score_mode: ScoreMode = ScoreMode.FACTS
    lint_waivers: dict[str, str] = Field(default_factory=dict)
    docs_commit: str = Field(min_length=7)
    created_by: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    notes: str = ""
    parametric_leak: bool | None = None
    closed_book_confident_answer: bool | None = None

    def fact_specs(self) -> list[FactSpec]:
        """Return all required_facts normalized as FactSpec objects."""
        return [coerce_fact_spec(item) for item in self.required_facts]

    @model_validator(mode="after")
    def validate_cross_fields(self) -> EvalExample:
        if self.must_refuse:
            if self.gold_section_ids:
                raise ValueError("must_refuse=True requires gold_section_ids to be empty")
            if self.refusal_subtype is None:
                raise ValueError("must_refuse=True requires refusal_subtype to be set")
        else:
            if not self.gold_section_ids:
                raise ValueError("must_refuse=False requires non-empty gold_section_ids")
            if self.score_mode != ScoreMode.JUDGE_ONLY and not self.required_facts:
                raise ValueError(
                    "must_refuse=False with facts scoring requires non-empty required_facts"
                )
            if self.refusal_subtype is not None:
                raise ValueError("must_refuse=False requires refusal_subtype to be None")

        if self.category == Category.UNANSWERABLE and not self.must_refuse:
            raise ValueError("category='unanswerable' requires must_refuse=True")
        if self.category == Category.FACTUAL_LOOKUP and len(self.gold_section_ids) != 1:
            raise ValueError("category='factual_lookup' requires exactly 1 gold_section_id")
        if self.category == Category.MULTI_HOP and len(self.gold_section_ids) < 2:
            raise ValueError("category='multi_hop' requires at least 2 gold_section_ids")
        return self


def validate_section_ids(
    examples: list[EvalExample],
    valid_section_ids: set[str],
) -> list[str]:
    """Return error messages for any gold_section_ids missing from the corpus index."""
    errors: list[str] = []
    for ex in examples:
        missing = [sid for sid in ex.gold_section_ids if sid not in valid_section_ids]
        if missing:
            errors.append(f"[{ex.id}] unknown gold_section_ids: {missing}")
    return errors
