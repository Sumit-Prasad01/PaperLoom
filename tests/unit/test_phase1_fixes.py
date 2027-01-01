"""Focused Phase 1 verification tests for F-03, F-10, and F-30."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from docx import Document
from streamlit.testing.v1 import AppTest

from src.paperloom.domain.prompts import (
    LIT_REVIEW_GENERATE_PROMPT,
    PROMPT_VERSIONS,
)
from src.paperloom.rag import verifier
from src.paperloom.services import paper_service
from src.paperloom.utils.exporters import (
    build_lit_review_docx,
    build_lit_review_latex,
    build_lit_review_markdown,
)
from tests.fakes import FakeCrossEncoder


def _render_overview_script() -> None:
    import streamlit as st

    from frontend import analysis_ui

    analysis = st.session_state["analysis"]
    analysis_ui._render_overview_tab(
        analysis,
        analysis["papers"],
        backend_url="",
        headers=None,
        chat_id="c1",
    )


def test_f03_apptest_renders_summary_sentences_page_and_score(monkeypatch) -> None:
    fake_ce = FakeCrossEncoder(fixed_score=2.0)
    monkeypatch.setattr(
        verifier, "score_pairs", lambda pairs, **_kw: [float(s) for s in fake_ce.predict(pairs)]
    )
    claim_text = "SparseSciBERT achieves 74.2 F1 on SciFact."
    ver = verifier.verify_summary(
        claim_text,
        [{"text": claim_text, "page": 3, "chunk_id": "p1:p3:c0"}],
    )
    assert ver["sentence_details"]
    expected_score = f"{float(ver['sentence_details'][0]['score']):.2f}"

    analysis: dict[str, Any] = {
        "papers": [
            {
                "paper_id": "p1",
                "filename": "sample.pdf",
                "entities": {},
                "summaries": {},
                "refined_summary": claim_text,
                "quality_score": 8.0,
                "faithfulness_score": ver["faithfulness_score"],
                "hallucination_score": ver["hallucination_score"],
                "summary_sentence_support": ver["sentence_details"],
            }
        ],
        "literature_review": {
            "review_text": "First para. [PARA] Second para.",
            "themes": ["Retrieval"],
            "overall_quality": 7.5,
        },
    }

    at = AppTest.from_function(_render_overview_script)
    at.session_state["analysis"] = analysis
    at.run(timeout=15)
    assert not at.exception

    markdown_text = "\n".join(m.value for m in at.markdown)
    assert claim_text in markdown_text
    assert f"p. 3 · score {expected_score}" in markdown_text
    assert "[PARA]" not in markdown_text
    assert "First para.\n\nSecond para." in markdown_text


def test_f10_prompt_version_and_all_exports_strip_para_markers() -> None:
    assert PROMPT_VERSIONS["lit_review_generate"] == "lit_review_generate_v4"
    assert "[PARA]" not in LIT_REVIEW_GENERATE_PROMPT
    assert r"\n\n" in LIT_REVIEW_GENERATE_PROMPT

    lit = {
        "themes": ["Sparse attention"],
        "review_text": "Paragraph one. [PARA] Paragraph two. [PARA] Paragraph three.",
        "research_gaps_summary": "Gap summary.",
        "future_directions": "Future directions.",
        "overall_quality": 8.0,
    }

    md = build_lit_review_markdown(lit)
    assert "[PARA]" not in md
    assert "Paragraph one.\n\nParagraph two.\n\nParagraph three." in md

    tex = build_lit_review_latex(lit)
    assert "[PARA]" not in tex
    assert "Paragraph one.\n\nParagraph two.\n\nParagraph three." in tex

    from src.paperloom.services.export_service import build_lit_review_txt

    txt = build_lit_review_txt(lit)
    assert "[PARA]" not in txt
    assert "Paragraph one.\n\nParagraph two.\n\nParagraph three." in txt

    docx_bytes = build_lit_review_docx(lit)
    doc = Document(io.BytesIO(docx_bytes))
    paras = [p.text for p in doc.paragraphs]
    assert all("[PARA]" not in p for p in paras)
    assert "Paragraph one." in paras
    assert "Paragraph two." in paras
    assert "Paragraph three." in paras


def test_f30_resolve_paper_pdf_path_exact_match_only(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(paper_service, "BASE_DIR", str(tmp_path))
    chat_dir = tmp_path / "chat-1"
    chat_dir.mkdir()
    p1 = chat_dir / "11111111_paper.pdf"
    p2 = chat_dir / "22222222_paper.pdf"
    p1.write_bytes(b"%PDF-1.4\n1")
    p2.write_bytes(b"%PDF-1.4\n2")

    assert paper_service._resolve_paper_pdf_path("chat-1", "11111111_paper.pdf") == str(
        p1.resolve()
    )
    assert paper_service._resolve_paper_pdf_path("chat-1", "22222222_paper.pdf") == str(
        p2.resolve()
    )
    assert paper_service._resolve_paper_pdf_path("chat-1", "paper.pdf") is None
    assert paper_service._resolve_paper_pdf_path("chat-1", "../11111111_paper.pdf") is None
    assert paper_service._resolve_paper_pdf_path("chat-1", "sub/11111111_paper.pdf") is None
    assert paper_service._resolve_paper_pdf_path("chat-1", r"chat-1\11111111_paper.pdf") is None
    assert paper_service._resolve_paper_pdf_path("chat-1", "11111111_paper.pdf\x00.txt") is None
    assert paper_service._resolve_paper_pdf_path("chat-1", ".") is None
    assert paper_service._resolve_paper_pdf_path("../escape", "11111111_paper.pdf") is None
