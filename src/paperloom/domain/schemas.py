"""Canonical domain constants and strict Pydantic v2 schema re-exports for PaperLoom."""

from __future__ import annotations

from src.paperloom.domain.schemas_graph import (
    RELATION_ALIASES as RELATION_ALIASES,
)
from src.paperloom.domain.schemas_graph import (
    RELATION_TEMPLATES as RELATION_TEMPLATES,
)
from src.paperloom.domain.schemas_graph import (
    VALID_RELATIONS as VALID_RELATIONS,
)
from src.paperloom.domain.schemas_graph import (
    CrossPaperGapItem as CrossPaperGapItem,
)
from src.paperloom.domain.schemas_graph import (
    CrossPaperGapLLMItem as CrossPaperGapLLMItem,
)
from src.paperloom.domain.schemas_graph import (
    CrossPaperGapLLMOutput as CrossPaperGapLLMOutput,
)
from src.paperloom.domain.schemas_graph import (
    CrossPaperGapOutput as CrossPaperGapOutput,
)
from src.paperloom.domain.schemas_graph import (
    GapInterpretationLLMOutput as GapInterpretationLLMOutput,
)
from src.paperloom.domain.schemas_graph import (
    GapInterpretationOutput as GapInterpretationOutput,
)
from src.paperloom.domain.schemas_graph import (
    KnowledgeTriple as KnowledgeTriple,
)
from src.paperloom.domain.schemas_graph import (
    ResearchGapItem as ResearchGapItem,
)
from src.paperloom.domain.schemas_graph import (
    ResearchGapLLMItem as ResearchGapLLMItem,
)
from src.paperloom.domain.schemas_graph import (
    TripleListOutput as TripleListOutput,
)
from src.paperloom.domain.schemas_graph import (
    _coerce_str_list as _coerce_str_list,
)
from src.paperloom.domain.schemas_pipeline import (
    SECTION_PATTERNS as SECTION_PATTERNS,
)
from src.paperloom.domain.schemas_pipeline import (
    ComparisonOutput as ComparisonOutput,
)
from src.paperloom.domain.schemas_pipeline import (
    ComparisonTable as ComparisonTable,
)
from src.paperloom.domain.schemas_pipeline import (
    CriticEvaluation as CriticEvaluation,
)
from src.paperloom.domain.schemas_pipeline import (
    ExtractedEntities as ExtractedEntities,
)
from src.paperloom.domain.schemas_pipeline import (
    LiteratureReviewOutput as LiteratureReviewOutput,
)
from src.paperloom.domain.schemas_pipeline import (
    SummaryPatch as SummaryPatch,
)
from src.paperloom.domain.schemas_pipeline import (
    SummaryPatchOutput as SummaryPatchOutput,
)
from src.paperloom.domain.schemas_pipeline import (
    ThemesOutput as ThemesOutput,
)
from src.paperloom.domain.schemas_pipeline import (
    _dedupe_ci as _dedupe_ci,
)
from src.paperloom.domain.schemas_pipeline import (
    classify_section as classify_section,
)

__all__ = [
    "RELATION_ALIASES",
    "RELATION_TEMPLATES",
    "SECTION_PATTERNS",
    "VALID_RELATIONS",
    "ComparisonOutput",
    "ComparisonTable",
    "CriticEvaluation",
    "CrossPaperGapItem",
    "CrossPaperGapLLMItem",
    "CrossPaperGapLLMOutput",
    "CrossPaperGapOutput",
    "ExtractedEntities",
    "GapInterpretationLLMOutput",
    "GapInterpretationOutput",
    "KnowledgeTriple",
    "LiteratureReviewOutput",
    "ResearchGapItem",
    "ResearchGapLLMItem",
    "SummaryPatch",
    "SummaryPatchOutput",
    "ThemesOutput",
    "TripleListOutput",
    "classify_section",
]
