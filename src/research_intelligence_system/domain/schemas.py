"""Canonical domain constants and strict Pydantic v2 schemas for AMARIS."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ── Canonical knowledge-graph relation taxonomy (single source of truth) ──────
VALID_RELATIONS: frozenset[str] = frozenset(
    {
        "TRAINED_ON",
        "EVALUATED_ON",
        "ACHIEVES",
        "USES",
        "IMPROVES_OVER",
        "PROPOSED_BY",
        "APPLIED_TO",
        "COMPARED_WITH",
        "BASED_ON",
        "REPLACES",
        "OUTPERFORMS",
        "BOUNDED_BY",
        "EXTENDS",
    }
)

RELATION_TEMPLATES: Dict[str, str] = {
    "EVALUATED_ON": "{s} is evaluated on {o}.",
    "TRAINED_ON": "{s} is trained on {o}.",
    "ACHIEVES": "{s} achieves {o}.",
    "USES": "{s} uses {o}.",
    "IMPROVES_OVER": "{s} improves over {o}.",
    "OUTPERFORMS": "{s} outperforms {o}.",
    "PROPOSED_BY": "{s} is proposed by {o}.",
    "APPLIED_TO": "{s} is applied to {o}.",
    "COMPARED_WITH": "{s} is compared with {o}.",
    "BASED_ON": "{s} is based on {o}.",
    "REPLACES": "{s} replaces {o}.",
    "BOUNDED_BY": "{s} is bounded by {o}.",
    "EXTENDS": "{s} extends {o}.",
}

# ── Canonical paper-section classifier (single source of truth) ───────────────
SECTION_PATTERNS: List[tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"\babstract\b", re.I)),
    ("introduction", re.compile(r"\bintroduction\b", re.I)),
    ("methodology", re.compile(r"\b(method(ology|s)?|approach|architecture|framework)\b", re.I)),
    ("results", re.compile(r"\b(results?|experiments?|evaluation|findings?)\b", re.I)),
    ("discussion", re.compile(r"\bdiscussion\b", re.I)),
    ("conclusion", re.compile(r"\b(conclusions?|future\s+work|limitations?)\b", re.I)),
    ("references", re.compile(r"\b(references|bibliography|works\s+cited)\b", re.I)),
]


def classify_section(text: str, current: str = "body") -> str:
    """Classify a heading/leading snippet into a canonical paper section label."""
    head = (text or "")[:200]
    for label, pat in SECTION_PATTERNS:
        if pat.search(head):
            return label
    return current


def _coerce_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _dedupe_ci(items: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


# ── Strict LLM output schemas (all 7 structured tasks) ────────────────────────
class ExtractedEntities(BaseModel):
    model_config = ConfigDict(extra="ignore")

    models: List[str] = Field(default_factory=list)
    datasets: List[str] = Field(default_factory=list)
    metrics: List[str] = Field(default_factory=list)
    methods: List[str] = Field(default_factory=list)
    tasks: List[str] = Field(default_factory=list)
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    authors: List[str] = Field(default_factory=list)
    year: str = ""

    @field_validator("models", "datasets", "metrics", "methods", "tasks", "authors", mode="before")
    @classmethod
    def _clean_list(cls, value: Any) -> List[str]:
        return _dedupe_ci(_coerce_str_list(value))

    @field_validator("year", mode="before")
    @classmethod
    def _clean_year(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("hyperparameters", mode="before")
    @classmethod
    def _clean_hp(cls, value: Any) -> Dict[str, Any]:
        return dict(value) if isinstance(value, dict) else {}


class CriticEvaluation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    quality_score: float = Field(ge=0.0, le=10.0)
    is_complete: bool = False
    missing_entities: List[str] = Field(default_factory=list)
    inconsistencies: List[str] = Field(default_factory=list)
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
    def _clean_list(cls, value: Any) -> List[str]:
        return _coerce_str_list(value)

    @field_validator("feedback", mode="before")
    @classmethod
    def _clean_str(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()


class KnowledgeTriple(BaseModel):
    model_config = ConfigDict(extra="ignore")

    subject: str = Field(min_length=2)
    relation: str
    object: str = Field(min_length=2)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    @field_validator("subject", "object", mode="before")
    @classmethod
    def _strip(cls, value: Any) -> str:
        return str(value or "").strip()

    @field_validator("relation", mode="before")
    @classmethod
    def _validate_rel(cls, value: Any) -> str:
        rel = str(value or "").strip().upper().replace(" ", "_").replace("-", "_")
        if rel not in VALID_RELATIONS:
            raise ValueError(f"Unsupported relation: {rel!r}")
        return rel

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_conf(cls, value: Any) -> float:
        try:
            c = float(value)
        except (TypeError, ValueError):
            return 0.8
        return max(0.0, min(1.0, c))


class TripleListOutput(BaseModel):
    """Strict wrapper rejecting bare single-triple dicts (fixes C-03)."""

    model_config = ConfigDict(extra="forbid")

    triples: List[KnowledgeTriple]


class ResearchGapItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    gap: str = Field(min_length=5)
    novelty_score: float = Field(default=5.0, ge=0.0, le=10.0)
    supporting_evidence: str = ""
    suggested_experiment: str = ""

    @field_validator("novelty_score", mode="before")
    @classmethod
    def _clamp_novelty(cls, value: Any) -> float:
        try:
            return max(0.0, min(10.0, float(value)))
        except (TypeError, ValueError):
            return 5.0


class GapInterpretationOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    research_gaps: List[ResearchGapItem] = Field(default_factory=list)
    future_directions: List[str] = Field(default_factory=list)
    overall_novelty_score: float = Field(default=0.0, ge=0.0, le=10.0)

    @field_validator("future_directions", mode="before")
    @classmethod
    def _clean_dirs(cls, value: Any) -> List[str]:
        return _coerce_str_list(value)

    @field_validator("overall_novelty_score", mode="before")
    @classmethod
    def _clamp_score(cls, value: Any) -> float:
        try:
            return max(0.0, min(10.0, float(value)))
        except (TypeError, ValueError):
            return 0.0


class CrossPaperGapItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    gap: str = Field(min_length=5)
    novelty_score: float = Field(default=5.0, ge=0.0, le=10.0)
    paper_1: str = ""
    paper_2: str = ""
    supporting_evidence: str = ""
    suggested_experiment: str = ""

    @field_validator("novelty_score", mode="before")
    @classmethod
    def _clamp_novelty(cls, value: Any) -> float:
        try:
            return max(0.0, min(10.0, float(value)))
        except (TypeError, ValueError):
            return 5.0


class CrossPaperGapOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    cross_paper_gaps: List[CrossPaperGapItem] = Field(default_factory=list)
    field_level_insight: str = ""
    overall_novelty_score: float = Field(default=0.0, ge=0.0, le=10.0)

    @field_validator("overall_novelty_score", mode="before")
    @classmethod
    def _clamp_score(cls, value: Any) -> float:
        try:
            return max(0.0, min(10.0, float(value)))
        except (TypeError, ValueError):
            return 0.0


class ComparisonTable(BaseModel):
    model_config = ConfigDict(extra="ignore")

    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)

    @field_validator("headers", mode="before")
    @classmethod
    def _clean_headers(cls, value: Any) -> List[str]:
        return _coerce_str_list(value)

    @field_validator("rows", mode="before")
    @classmethod
    def _clean_rows(cls, value: Any) -> List[List[str]]:
        if not isinstance(value, list):
            return []
        return [[str(c) for c in r] for r in value if isinstance(r, list)]


class ComparisonOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    comparison_table: ComparisonTable = Field(default_factory=ComparisonTable)
    ranking: List[str] = Field(default_factory=list)
    evolution_trends: str = ""
    positioning: str = ""

    @field_validator("ranking", mode="before")
    @classmethod
    def _clean_ranking(cls, value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
        if isinstance(value, str) and value.strip():
            # Split numbered or newline/comma-separated ranking lines safely
            parts = [p.strip() for p in re.split(r"[\n;]+", value) if p.strip()]
            return parts if len(parts) > 1 else [value.strip()]
        return []


class ThemesOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    themes: List[str] = Field(default_factory=list)

    @field_validator("themes", mode="before")
    @classmethod
    def _clean_themes(cls, value: Any) -> List[str]:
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
