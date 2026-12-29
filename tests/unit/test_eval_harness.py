"""Unit tests for the AMARIS evaluation harness (all 6 suites in deterministic fake mode)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.datasets.corpus_loader import split_text_into_sections
from evaluation.run import execute_suite


@pytest.mark.asyncio
async def test_all_eval_suites_run_in_fake_mode(tmp_path: Path):
    res = await execute_suite(
        suite="all",
        mode="fake",
        limit=2,
        seed=42,
        out_dir=tmp_path,
        update_docs=False,
    )
    report = res["report"]
    suites = report["suites"]
    for name in ("parser", "retrieval", "answer", "triples", "summary", "cost"):
        assert name in suites, f"missing suite {name}"
        assert suites[name]["markdown"]

    assert Path(res["json_path"]).exists()
    assert Path(res["md_path"]).exists()
    parsed = json.loads(Path(res["json_path"]).read_text(encoding="utf-8"))
    assert set(parsed["suites"].keys()) == {
        "parser",
        "retrieval",
        "answer",
        "triples",
        "summary",
        "cost",
    }
    assert "hybrid_rerank" in parsed["suites"]["retrieval"]["metrics"]
    assert "rag_plus_paper_context" in parsed["suites"]["answer"]["metrics"]
    assert "ollama_plus_critic" in parsed["suites"]["summary"]["metrics"]


def test_corpus_loader_frontmatter_default():
    text = (
        "Paper Title Here\nAuthor Name\n"
        "Abstract\nThis is the abstract text.\n"
        "1. Introduction\nIntro paragraph.\n"
        "References\n[1] Someone 2020.\n"
    )
    secs = split_text_into_sections(text)
    assert "frontmatter" in secs
    assert "Paper Title Here" in secs["frontmatter"]
    assert "Someone 2020" not in secs.get("introduction", "")
