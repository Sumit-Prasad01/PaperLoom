"""Knowledge-graph relation taxonomy and triple/gap Pydantic v2 schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ── Canonical knowledge-graph relation taxonomy (single source of truth) ──────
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


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()] if str(value).strip() else []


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


class ResearchGapLLMItem(BaseModel):
    """Slim schema sent to Ollama (excludes Python-computed scoring fields)."""

    model_config = ConfigDict(extra="ignore")

    gap: str = Field(min_length=5, max_length=360)
    novelty_score: float = Field(default=5.0, ge=0.0, le=10.0)
    supporting_evidence: str = Field(default="", max_length=450)
    suggested_experiment: str = Field(default="", max_length=450)
    gap_source: str = "missing_edge"
    source: str = ""
    relation: str = ""
    target: str = ""
    cited_pages: list[int] = Field(default_factory=list, max_length=6)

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


class ResearchGapItem(ResearchGapLLMItem):
    plausibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    compatibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    domain_warning: str = ""
    workspace_novelty_score: float | None = Field(default=None, ge=0.0, le=10.0)
    evidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    combined_score: float | None = Field(default=None, ge=0.0, le=10.0)
    nearest_workspace_ref: str = ""


class GapInterpretationLLMOutput(BaseModel):
    """Slim gap-interpretation schema for LLM JSON-schema decoding."""

    model_config = ConfigDict(extra="ignore")

    research_gaps: list[ResearchGapLLMItem] = Field(default_factory=list, max_length=8)
    future_directions: list[str] = Field(default_factory=list, max_length=5)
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


class CrossPaperGapLLMItem(BaseModel):
    """Slim cross-paper gap schema sent to Ollama (excludes Python-computed fields)."""

    model_config = ConfigDict(extra="ignore")

    gap: str = Field(min_length=5, max_length=360)
    novelty_score: float = Field(default=5.0, ge=0.0, le=10.0)
    paper_1: str = ""
    paper_2: str = ""
    supporting_evidence: str = Field(default="", max_length=450)
    suggested_experiment: str = Field(default="", max_length=450)
    gap_source: str = "cross_paper"
    source: str = ""
    relation: str = ""
    target: str = ""
    cited_pages: list[int] = Field(default_factory=list, max_length=6)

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


class CrossPaperGapItem(CrossPaperGapLLMItem):
    plausibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    compatibility_score: float | None = Field(default=None, ge=0.0, le=1.0)
    domain_warning: str = ""
    workspace_novelty_score: float | None = Field(default=None, ge=0.0, le=10.0)
    evidence_score: float | None = Field(default=None, ge=0.0, le=1.0)
    combined_score: float | None = Field(default=None, ge=0.0, le=10.0)
    nearest_workspace_ref: str = ""


class CrossPaperGapLLMOutput(BaseModel):
    """Slim cross-paper gap schema for LLM JSON-schema decoding."""

    model_config = ConfigDict(extra="ignore")

    cross_paper_gaps: list[CrossPaperGapLLMItem] = Field(default_factory=list, max_length=6)
    field_level_insight: str = Field(default="", max_length=500)
    overall_novelty_score: float = Field(default=0.0, ge=0.0, le=10.0)

    @field_validator("overall_novelty_score", mode="before")
    @classmethod
    def _clamp_score(cls, value: Any) -> float:
        try:
            return max(0.0, min(10.0, float(value)))
        except (TypeError, ValueError):
            return 0.0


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
