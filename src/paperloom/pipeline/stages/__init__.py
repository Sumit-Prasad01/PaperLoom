"""Decomposed async pipeline stage functions."""

from src.paperloom.infra.ollama_client import ollama_client
from src.paperloom.pipeline.stages.critic import (
    _apply_surgical_patches,
    _critic_composite_score,
    _grounded_key_entities,
    _missing_entities,
    _retrieve_evidence_chunks,
    critique_and_refine,
)
from src.paperloom.pipeline.stages.entities import extract_entities, extract_paper_year
from src.paperloom.pipeline.stages.gaps import (
    detect_cross_paper_gaps,
    detect_paper_gaps,
    extract_author_limitation_snippets,
    find_cross_paper_candidates,
)
from src.paperloom.pipeline.stages.summary import summarize_paper
from src.paperloom.pipeline.stages.synthesis import compare_papers, generate_literature_review
from src.paperloom.pipeline.stages.triples import _build_triple_windows, extract_triples

__all__ = [
    "_apply_surgical_patches",
    "_build_triple_windows",
    "_critic_composite_score",
    "_grounded_key_entities",
    "_missing_entities",
    "_retrieve_evidence_chunks",
    "compare_papers",
    "critique_and_refine",
    "detect_cross_paper_gaps",
    "detect_paper_gaps",
    "extract_author_limitation_snippets",
    "extract_entities",
    "extract_paper_year",
    "extract_triples",
    "find_cross_paper_candidates",
    "generate_literature_review",
    "ollama_client",
    "summarize_paper",
]
