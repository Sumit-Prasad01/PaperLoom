"""Canonical domain constants and strict Pydantic v2 schemas for PaperLoom."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ── Canonical knowledge-graph relation taxonomy (single source of truth) ──────
# Phase 18 relation audit: 9 crisp high-signal relations + alias normalization.
VALID_RELATIONS: frozenset[str] = frozenset(
    {
        "TRAINED_ON",
        "EVALUATED_ON",
        "ACHIEVES",
        "USES",
        "IMPROVES_OVER",
        "OUTPERFORMS",
        "PROPOSED_BY",
        "APPLIED_TO",
        "BASED_ON",
    }
)

RELATION_ALIASES: dict[str, str] = {
    "COMBINES": "USES",
    "EXTENDS": "BASED_ON",
    "COMPARED_WITH": "EVALUATED_ON",
    "REPLACES": "IMPROVES_OVER",
    "BOUNDED_BY": "USES",
    "BUILDS_ON": "BASED_ON",
    "TESTED_ON": "EVALUATED_ON",
    "FINE_TUNED_ON": "TRAINED_ON",
    "FINETUNED_ON": "TRAINED_ON",
    "INTRODUCED_BY": "PROPOSED_BY",
}

RELATION_TEMPLATES: dict[str, str] = {
    "EVALUATED_ON": "{s} is evaluated on {o}.",
    "TRAINED_ON": "{s} is trained on {o}.",
    "ACHIEVES": "{s} achieves {o}.",
    "USES": "{s} uses {o}.",
    "IMPROVES_OVER": "{s} improves over {o}.",
    "OUTPERFORMS": "{s} outperforms {o}.",
    "PROPOSED_BY": "{s} is proposed by {o}.",
    "APPLIED_TO": "{s} is applied to {o}.",
    "BASED_ON": "{s} is based on {o}.",
}

# ── Canonical paper-section classifier (single source of truth) ───────────────
SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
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


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()] if str(value).strip() else []


def _dedupe_ci(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


# ── Strict LLM output schemas (all 7 structured tasks) ────────────────────────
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
        rel = RELATION_ALIASES.get(rel, rel)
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

    triples: list[KnowledgeTriple]


class ResearchGapItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    gap: str = Field(min_length=5)
    novelty_score: float = Field(default=5.0, ge=0.0, le=10.0)
    supporting_evidence: str = ""
    suggested_experiment: str = ""
    gap_source: str = "missing_edge"
    source: str = ""
    relation: str = ""
    target: str = ""
    cited_pages: list[int] = Field(default_factory=list)
    plausibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    compatibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    domain_warning: str = ""
    workspace_novelty_score: float | None = Field(default=None, ge=0.0, le=10.0)
    evidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    combined_score: float | None = Field(default=None, ge=0.0, le=10.0)
    nearest_workspace_ref: str = ""

    @field_validator("gap_source", mode="before")
    @classmethod
    def _norm_gap_source(cls, value: Any) -> str:
        s = str(value or "missing_edge").strip().lower()
        return s if s in ("author_stated", "missing_edge", "cross_paper") else "missing_edge"

    @field_validator("novelty_score", mode="before")
    @classmethod
    def _clamp_novelty(cls, value: Any) -> float:
        try:
            return max(0.0, min(10.0, float(value)))
        except (TypeError, ValueError):
            return 5.0

    @field_validator("cited_pages", mode="before")
    @classmethod
    def _clean_pages(cls, value: Any) -> list[int]:
        if not isinstance(value, list):
            return []
        pages: list[int] = []
        for p in value:
            try:
                pi = int(p)
                if pi >= 1 and pi not in pages:
                    pages.append(pi)
            except (TypeError, ValueError):
                continue
        return pages[:10]


class GapInterpretationOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    research_gaps: list[ResearchGapItem] = Field(default_factory=list)
    future_directions: list[str] = Field(default_factory=list)
    overall_novelty_score: float = Field(default=0.0, ge=0.0, le=10.0)

    @field_validator("future_directions", mode="before")
    @classmethod
    def _clean_dirs(cls, value: Any) -> list[str]:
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
    gap_source: str = "cross_paper"
    source: str = ""
    relation: str = ""
    target: str = ""
    cited_pages: list[int] = Field(default_factory=list)
    plausibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    compatibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    domain_warning: str = ""
    workspace_novelty_score: float | None = Field(default=None, ge=0.0, le=10.0)
    evidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    combined_score: float | None = Field(default=None, ge=0.0, le=10.0)
    nearest_workspace_ref: str = ""

    @field_validator("gap_source", mode="before")
    @classmethod
    def _norm_gap_source(cls, value: Any) -> str:
        s = str(value or "cross_paper").strip().lower()
        return s if s in ("author_stated", "missing_edge", "cross_paper") else "cross_paper"

    @field_validator("novelty_score", mode="before")
    @classmethod
    def _clamp_novelty(cls, value: Any) -> float:
        try:
            return max(0.0, min(10.0, float(value)))
        except (TypeError, ValueError):
            return 5.0

    @field_validator("cited_pages", mode="before")
    @classmethod
    def _clean_pages(cls, value: Any) -> list[int]:
        if not isinstance(value, list):
            return []
        pages: list[int] = []
        for p in value:
            try:
                pi = int(p)
                if pi >= 1 and pi not in pages:
                    pages.append(pi)
            except (TypeError, ValueError):
                continue
        return pages[:10]


class CrossPaperGapOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    cross_paper_gaps: list[CrossPaperGapItem] = Field(default_factory=list)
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
            # Split numbered or newline/comma-separated ranking lines safely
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
