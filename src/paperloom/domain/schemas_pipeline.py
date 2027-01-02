"""Section classifier and extraction/critic/synthesis Pydantic v2 schemas."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.paperloom.domain.schemas_graph import _coerce_str_list

# ── Canonical paper-section classifier (single source of truth) ───────────────
SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"\babstract\b", re.I)),
    ("introduction", re.compile(r"\bintroduction\b", re.I)),
    ("methodology", re.compile(r"\b(method(ology|s)?|approach|architecture|framework)\b", re.I)),
    ("results", re.compile(r"\b(results?|experiments?|evaluation|findings?)\b", re.I)),
    ("discussion", re.compile(r"\bdiscussion\b", re.I)),
    ("limitations", re.compile(r"\blimitations?\b", re.I)),
    ("future_work", re.compile(r"\bfuture\s+work\b", re.I)),
    ("conclusion", re.compile(r"\bconclusions?\b", re.I)),
    ("references", re.compile(r"\b(references|bibliography|works\s+cited)\b", re.I)),
]


def classify_section(text: str, current: str = "body") -> str:
    """Classify a heading/leading snippet into a canonical paper section label."""
    head = (text or "")[:200]
    for label, pat in SECTION_PATTERNS:
        if pat.search(head):
            return label
    return current


def _dedupe_ci(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


class ExtractedEntities(BaseModel):
    model_config = ConfigDict(extra="ignore")

    models: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    authors: list[str] = Field(default_factory=list)
    year: str = ""

    @field_validator("models", "datasets", "metrics", "methods", "tasks", "authors", mode="before")
    @classmethod
    def _clean_list(cls, value: Any) -> list[str]:
        return _dedupe_ci(_coerce_str_list(value))

    @field_validator("year", mode="before")
    @classmethod
    def _clean_year(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("hyperparameters", mode="before")
    @classmethod
    def _clean_hp(cls, value: Any) -> dict[str, Any]:
        return dict(value) if isinstance(value, dict) else {}


class CriticEvaluation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    quality_score: float = Field(ge=0.0, le=10.0)
    is_complete: bool = False
    missing_entities: list[str] = Field(default_factory=list)
    inconsistencies: list[str] = Field(default_factory=list)
    feedback: str = ""

    @field_validator("quality_score", mode="before")
    @classmethod
    def _validate_score(cls, value: Any) -> float:
        score = float(value)
        if not (0.0 <= score <= 10.0):
            raise ValueError(f"quality_score out of range [0, 10]: {score}")
        return score

    @field_validator("missing_entities", "inconsistencies", mode="before")
    @classmethod
    def _clean_list(cls, value: Any) -> list[str]:
        return _coerce_str_list(value)

    @field_validator("feedback", mode="before")
    @classmethod
    def _clean_str(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()


class SummaryPatch(BaseModel):
    model_config = ConfigDict(extra="ignore")

    old: str = ""
    new: str = ""  # empty string deletes an unsupported sentence

    @field_validator("old", "new", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()


class SummaryPatchOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patches: list[SummaryPatch] = Field(default_factory=list)
    missing_additions: list[str] = Field(default_factory=list)

    @field_validator("missing_additions", mode="before")
    @classmethod
    def _clean_additions(cls, value: Any) -> list[str]:
        return _coerce_str_list(value)[:2]


class ComparisonTable(BaseModel):
    model_config = ConfigDict(extra="ignore")

    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)

    @field_validator("headers", mode="before")
    @classmethod
    def _clean_headers(cls, value: Any) -> list[str]:
        return _coerce_str_list(value)

    @field_validator("rows", mode="before")
    @classmethod
    def _clean_rows(cls, value: Any) -> list[list[str]]:
        if not isinstance(value, list):
            return []
        return [[str(c) for c in r] for r in value if isinstance(r, list)]


class ComparisonOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    comparison_table: ComparisonTable = Field(default_factory=ComparisonTable)
    ranking: list[str] = Field(default_factory=list)
    evolution_trends: str = ""
    positioning: str = ""

    @field_validator("ranking", mode="before")
    @classmethod
    def _clean_ranking(cls, value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
        if isinstance(value, str) and value.strip():
            parts = [p.strip() for p in re.split(r"[\n;]+", value) if p.strip()]
            return parts if len(parts) > 1 else [value.strip()]
        return []


class ThemesOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    themes: list[str] = Field(default_factory=list)

    @field_validator("themes", mode="before")
    @classmethod
    def _clean_themes(cls, value: Any) -> list[str]:
        return _coerce_str_list(value)


class LiteratureReviewOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    review_text: str = ""
    research_gaps_summary: str = ""
    future_directions: str = ""
    overall_quality: float = Field(default=0.0, ge=0.0, le=10.0)

    @field_validator("overall_quality", mode="before")
    @classmethod
    def _clamp_quality(cls, value: Any) -> float:
        try:
            return max(0.0, min(10.0, float(value)))
        except (TypeError, ValueError):
            return 0.0
