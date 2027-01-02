"""Analysis results rendering (strictly HTML-escaped, PDF-only local references, zero dupes)."""

from __future__ import annotations

import hashlib
import html
import logging
import math
import re
from collections.abc import Sequence
from typing import Any, TypedDict

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from frontend.export_ui import render_export_button
from frontend.graph_ui import (
    build_interactive_graph_html,
    render_gap_evolution_tab,
    render_knowledge_graph_tab,
)
from frontend.helpers import clean_paper_title
from frontend.page_viewer import fetch_figure_png, render_view_page_button

logger = logging.getLogger(__name__)


def _format_faithfulness(val: Any) -> str:
    """Format a faithfulness score as a percentage, or 'N/A' when missing or non-numeric."""
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return "N/A"
    num = float(val)
    if not math.isfinite(num):
        return "N/A"
    return f"{num:.0%}"


class SentenceSupportItem(TypedDict, total=False):
    claim: str
    score: float
    logit: float
    is_supported: bool
    checks_failed: list[str]
    best_chunk_id: str
    best_page: int | None
    best_evidence: str


def _normalize_review_text(text: str) -> str:
    """Replace legacy [PARA] markers with blank-line paragraph breaks in O(n) time."""
    if "[PARA]" in text:
        parts = text.split("[PARA]")
        last_idx = len(parts) - 1
        trimmed = [
            part.rstrip(" \t")
            if idx == 0
            else part.lstrip(" \t")
            if idx == last_idx
            else part.strip(" \t")
            for idx, part in enumerate(parts)
        ]
        text = "\n\n".join(trimmed)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _render_summary_sentence_support(
    sent_support: Sequence[SentenceSupportItem],
    *,
    p_idx: int,
    chat_id: str,
    paper_id: str,
    backend_url: str,
    headers: dict[str, str] | None,
) -> bool:
    """Render verifier sentence_details (keyed by claim/score). Returns True if any row rendered."""
    rendered_any = False
    for s_idx, item in enumerate(sent_support):
        raw_claim = str(item.get("claim") or "")
        sent_txt = html.escape(raw_claim)
        if not sent_txt:
            continue
        rendered_any = True
        is_sup = bool(item.get("is_supported", True))
        raw_pg = item.get("best_page")
        pg = (
            raw_pg
            if isinstance(raw_pg, int) and not isinstance(raw_pg, bool) and raw_pg >= 1
            else None
        )
        failed_checks = item.get("checks_failed") or []
        score_val = item.get("score")
        score_txt = (
            f" · score {float(score_val):.2f}"
            if isinstance(score_val, (int, float)) and not isinstance(score_val, bool)
            else ""
        )
        if is_sup and pg:
            badge = (
                "<span style='font-size:0.72rem;padding:1px 6px;border-radius:4px;"
                "background:rgba(16,185,129,0.16);color:#10b981;margin-left:6px'>"
                f"p. {int(pg)}{score_txt}</span>"
            )
        elif not is_sup:
            reason_lbl = (
                f"⚠ {html.escape(str(failed_checks[0]))}" if failed_checks else "⚠ Unsupported"
            )
            badge = (
                "<span style='font-size:0.72rem;padding:1px 6px;border-radius:4px;"
                "background:rgba(245,158,11,0.18);color:#f59e0b;margin-left:6px'>"
                f"{reason_lbl}</span>"
            )
        else:
            badge = ""
        st.markdown(f"{sent_txt}{badge}", unsafe_allow_html=True)
        if is_sup and pg and chat_id and paper_id and backend_url and headers:
            render_view_page_button(
                backend_url,
                headers,
                chat_id,
                paper_id,
                int(pg),
                highlight=str(item.get("best_evidence") or raw_claim),
                key=f"sum_{p_idx}_{s_idx}",
                label=f"View p. {int(pg)}",
            )
    return rendered_any


def _render_knowledge_graph(papers: list[dict[str, Any]]) -> None:
    try:
        nodes_map: dict[str, tuple[str, str, str, str]] = {}
        edges: list[tuple[str, str, str, float, float | None]] = []
        for paper in papers:
            for t in paper.get("triples", []):
                s = str(t.get("subject", "")).strip()
                r = str(t.get("relation", "")).strip().upper()
                o = str(t.get("object", "")).strip()
                if s and o:
                    s_id = hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]
                    o_id = hashlib.sha256(o.encode("utf-8")).hexdigest()[:12]
                    nodes_map.setdefault(s_id, (s_id, s, "Model", ""))
                    nodes_map.setdefault(o_id, (o_id, o, "Entity", ""))
                    edges.append(
                        (s_id, o_id, r or "RELATED_TO", float(t.get("confidence", 1.0)), None)
                    )
                    if len(edges) >= 60:
                        break
            if len(edges) >= 60:
                break

        if not edges:
            st.info("No knowledge graph — triples not extracted yet.")
            return

        graph_html = build_interactive_graph_html(
            tuple(nodes_map.values()),
            tuple(edges),
            (),
            height="480px",
        )
        components.html(graph_html, height=500, scrolling=False)
        st.caption(f"⬡ {len(nodes_map)} nodes · {len(edges)} edges · color-coded by relation type")
    except ImportError:
        st.warning("Install `pyvis` to enable graph visualization.")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Graph render error: %s", exc)
        st.error("Unable to render knowledge graph.")


def _normalize_ranking(ranking: Any) -> str:
    if isinstance(ranking, list):
        items = [str(r).strip() for r in ranking if str(r).strip()]
        return ", ".join(f"{i + 1}. {r}" for i, r in enumerate(items))
    if isinstance(ranking, str):
        return ranking.strip()
    return ""


def _safe_dataframe(headers: list[Any], rows: list[Any]) -> pd.DataFrame:
    cols = [str(h) for h in headers]
    width = len(cols)
    norm_rows: list[list[str]] = []
    for row in rows:
        if isinstance(row, list):
            vals = [str(c) for c in row[:width]]
            if len(vals) < width:
                vals.extend([""] * (width - len(vals)))
            norm_rows.append(vals)
    return pd.DataFrame(norm_rows, columns=cols)


def render_analysis(
    analysis: dict[str, Any],
    backend_url: str = "",
    headers: dict[str, str] | None = None,
    chat_id: str = "",
    on_remove_paper=None,
) -> None:
    papers = analysis.get("papers", [])
    if not papers:
        return

    tab_overview, tab_graph, tab_evolution = st.tabs(
        ["📄 Analysis & Synthesis", "🕸️ Knowledge Graph", "📈 Gap Evolution"]
    )

    with tab_graph:
        if backend_url and headers and chat_id:
            render_knowledge_graph_tab(backend_url, headers, chat_id, papers)
        else:
            _render_knowledge_graph(papers=papers)

    with tab_evolution:
        if backend_url and headers and chat_id:
            render_gap_evolution_tab(backend_url, headers, chat_id)
        else:
            st.info("Connect to the backend API to view graph evolution charts.")

    with tab_overview:
        _render_overview_tab(
            analysis, papers, backend_url, headers, chat_id, on_remove_paper=on_remove_paper
        )


def _render_overview_tab(
    analysis: dict[str, Any],
    papers: list[dict[str, Any]],
    backend_url: str,
    headers: dict[str, str] | None,
    chat_id: str,
    on_remove_paper=None,
) -> None:
    if papers:
        card_cols = st.columns(min(len(papers), 3))
        for idx, p in enumerate(papers):
            cname = html.escape(
                clean_paper_title(str(p.get("filename") or "Paper"), default="Paper")
            )
            q_val = float(p.get("quality_score") or 0.0)
            f_txt = _format_faithfulness(p.get("faithfulness_score"))
            p_gaps = p.get("research_gaps") or []
            top_gap_raw = ""
            if p_gaps:
                first_g = p_gaps[0]
                top_gap_raw = str(first_g.get("gap") if isinstance(first_g, dict) else first_g)[
                    :100
                ]
            top_gap_txt = html.escape(top_gap_raw or "No major gaps flagged.")
            with card_cols[idx % len(card_cols)]:
                st.markdown(
                    "<div style='padding:10px 12px;border:1px solid rgba(165,180,252,0.2);"
                    "border-radius:10px;background:rgba(99,102,241,0.06);margin-bottom:10px'>"
                    f"<div style='font-weight:600;font-size:0.86rem;margin-bottom:4px'>{cname}</div>"
                    f"<div style='font-size:0.76rem;color:#a5b4fc;margin-bottom:4px'>"
                    f"Quality {q_val:.1f}/10 · Faithfulness {f_txt} · {len(p_gaps)} gap(s)</div>"
                    f"<div style='font-size:0.74rem;color:#9ea0b8'>{top_gap_txt}</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )

    for p_idx, paper in enumerate(papers):
        fname = str(paper.get("filename") or "Paper")
        paper_id = str(paper.get("paper_id") or "")
        entities = paper.get("entities") or {}
        summary = str(paper.get("refined_summary") or "")
        summaries = paper.get("summaries") or {}
        gaps = paper.get("research_gaps") or []
        dirs = paper.get("future_directions") or []
        quality = float(paper.get("quality_score") or 0.0)
        hall_score = float(paper.get("hallucination_score") or 0.0)
        faith_txt = _format_faithfulness(paper.get("faithfulness_score"))
        hall_sents = paper.get("hallucinated_sentences") or []
        sent_support = paper.get("summary_sentence_support") or []
        clean_name = clean_paper_title(fname, default="Paper")

        hdr_cols = st.columns([0.88, 0.12])
        with hdr_cols[0]:
            st.markdown(
                f"<div class='paper-header'>"
                f"<span style='font-size:1.3rem'>📄</span>"
                f"<span class='paper-title'>{html.escape(clean_name)}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with hdr_cols[1]:
            if (
                callable(on_remove_paper)
                and paper_id
                and chat_id
                and st.button(
                    "🗑 Remove",
                    key=f"rm_paper_{chat_id}_{paper_id}",
                    help=f"Remove {clean_name} from this chat",
                )
            ):
                on_remove_paper(chat_id, paper_id)

        c1, c2, c3 = st.columns(3)
        c1.metric("Quality Score", f"{quality:.1f} / 10")
        c2.metric("Faithfulness", faith_txt)
        c3.metric(
            "Hallucination",
            f"{hall_score:.0%}",
            delta="⚠ High" if hall_score > 0.3 else None,
            delta_color="inverse" if hall_score > 0.3 else "off",
        )

        with st.expander("📋 Summary", expanded=True):
            rendered_support = bool(
                sent_support
                and _render_summary_sentence_support(
                    sent_support,
                    p_idx=p_idx,
                    chat_id=chat_id,
                    paper_id=paper_id,
                    backend_url=backend_url,
                    headers=headers,
                )
            )
            if not rendered_support and summary:
                st.markdown(summary)
            if summaries:
                st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
                for section, text in summaries.items():
                    if text and section not in ("overall", "comprehensive"):
                        st.markdown(
                            f"<div style='margin-bottom:10px'>"
                            f"<span style='font-size:0.72rem;color:#8888aa;"
                            f"text-transform:uppercase;letter-spacing:0.08em'>"
                            f"{html.escape(str(section))}</span><br>"
                            f"<span style='font-size:0.9rem;color:#d0d0e8'>{html.escape(str(text))}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
            if hall_score > 0.3 and hall_sents:
                st.warning(
                    f"⚠️ {len(hall_sents)} sentence(s) may not be fully supported by the source paper."
                )
                for s in hall_sents[:3]:
                    st.markdown(
                        f'<div class="gap-item">❓ {html.escape(str(s))}</div>',
                        unsafe_allow_html=True,
                    )

        with st.expander("🔬 Entities"):
            cols = st.columns(3)
            for col, (label, key) in zip(
                cols,
                [("🤖 Models", "models"), ("📊 Datasets", "datasets"), ("📏 Metrics", "metrics")],
                strict=True,
            ):
                with col:
                    st.markdown(
                        f"<div style='font-size:0.72rem;color:#8888aa;"
                        f"text-transform:uppercase;letter-spacing:0.08em;"
                        f"margin-bottom:8px'>{label}</div>",
                        unsafe_allow_html=True,
                    )
                    for e in entities.get(key, []):
                        st.markdown(
                            f'<span class="entity-tag">{html.escape(str(e))}</span>',
                            unsafe_allow_html=True,
                        )

            for label, key in [("🔧 Methods", "methods"), ("📋 Tasks", "tasks")]:
                items = entities.get(key, [])
                if items:
                    st.markdown(
                        f"<div style='margin-top:12px;font-size:0.72rem;"
                        f"color:#8888aa;text-transform:uppercase;"
                        f"letter-spacing:0.08em;margin-bottom:8px'>{label}</div>",
                        unsafe_allow_html=True,
                    )
                    for e in items:
                        st.markdown(
                            f'<span class="entity-tag">{html.escape(str(e))}</span>',
                            unsafe_allow_html=True,
                        )

        with st.expander("🔍 Research Gaps & Future Directions"):
            if gaps:
                st.markdown(
                    "<div style='font-size:0.72rem;color:#8888aa;"
                    "text-transform:uppercase;letter-spacing:0.08em;"
                    "margin-bottom:12px'>Ranked by novelty score</div>",
                    unsafe_allow_html=True,
                )
                for i, gap in enumerate(gaps, 1):
                    if isinstance(gap, dict):
                        rank_val = (
                            float(gap["combined_score"])
                            if gap.get("combined_score") is not None
                            else float(gap.get("novelty_score") or 0.0)
                        )
                        color = (
                            "#ef4444"
                            if rank_val >= 8
                            else "#f59e0b"
                            if rank_val >= 6
                            else "#6366f1"
                        )
                        g_txt = html.escape(str(gap.get("gap") or ""))
                        ev_txt = html.escape(str(gap.get("supporting_evidence") or ""))
                        ex_txt = html.escape(str(gap.get("suggested_experiment") or ""))
                        score_chips: list[str] = []
                        gsrc = str(gap.get("gap_source") or "").strip().lower()
                        if gsrc == "author_stated":
                            score_chips.append("Author-stated")
                        elif gsrc == "missing_edge":
                            score_chips.append("Missing edge")
                        if gap.get("plausibility_score") is not None:
                            score_chips.append(
                                f"Plausibility {float(gap['plausibility_score']):.2f}"
                            )
                        if gap.get("workspace_novelty_score") is not None:
                            score_chips.append(
                                f"Ref/Chat Novelty {float(gap['workspace_novelty_score']):.1f}/10"
                            )
                        if gap.get("evidence_score") is not None:
                            score_chips.append(f"Evidence {float(gap['evidence_score']):.2f}")
                        pages = gap.get("cited_pages") or []
                        if pages:
                            score_chips.append("p. " + ", ".join(str(int(pg)) for pg in pages[:5]))
                        chips_html = (
                            f'<div style="font-size:0.72rem;color:#a5b4fc;margin-top:3px">'
                            f"{html.escape(' · '.join(score_chips))}</div>"
                            if score_chips
                            else ""
                        )
                        warn_raw = str(gap.get("domain_warning") or "").strip()
                        warn_html = (
                            f'<div style="font-size:0.72rem;color:#f59e0b;margin-top:2px">'
                            f"⚠ {html.escape(warn_raw)}</div>"
                            if warn_raw
                            else ""
                        )
                        ref_raw = str(gap.get("nearest_workspace_ref") or "").strip()
                        ref_html = (
                            f'<div style="font-size:0.72rem;color:#94a3b8;margin-top:2px">'
                            f"Closest chat/ref: {html.escape(ref_raw[:120])}</div>"
                            if ref_raw
                            else ""
                        )
                        st.markdown(
                            f'<div class="gap-item">'
                            f'<div style="display:flex;justify-content:space-between;margin-bottom:4px">'
                            f'<span style="font-weight:600;font-size:0.88rem">#{i} {g_txt}</span>'
                            f'<span style="font-family:monospace;font-size:0.8rem;color:{color}">{rank_val:.1f}</span>'
                            f"</div>"
                            f"{chips_html}"
                            f"{warn_html}"
                            f'<div style="font-size:0.78rem;color:#8888aa;margin-top:4px">📎 {ev_txt}</div>'
                            f'<div style="font-size:0.78rem;color:#6366f1;margin-top:2px">🧪 {ex_txt}</div>'
                            f"{ref_html}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="gap-item">{html.escape(str(gap))}</div>',
                            unsafe_allow_html=True,
                        )
            else:
                st.info("No research gaps detected.")

            if dirs:
                st.markdown(
                    "<div style='margin-top:16px;font-size:0.72rem;color:#8888aa;"
                    "text-transform:uppercase;letter-spacing:0.08em;"
                    "margin-bottom:8px'>Future Directions</div>",
                    unsafe_allow_html=True,
                )
                for d in dirs:
                    st.markdown(f"→ {d}")

        figures = paper.get("figures") or []
        if figures:
            with st.expander(f"🖼️ Figures ({len(figures)})"):
                for fig in figures:
                    f_id = str(fig.get("id") or "")
                    f_page = int(fig.get("page") or 1)
                    f_cap = html.escape(str(fig.get("caption") or f"Figure on page {f_page}"))
                    st.markdown(f"**p. {f_page}** — {f_cap}", unsafe_allow_html=True)
                    if fig.get("has_image") and f_id and backend_url and headers and chat_id:
                        from frontend import state

                        img_bytes = fetch_figure_png(
                            backend_url, state.get_user_scope(), headers, chat_id, paper_id, f_id
                        )
                        if img_bytes:
                            st.image(img_bytes, caption=f"Page {f_page}", use_container_width=True)
                    desc = str(fig.get("ocr_text") or fig.get("description") or "").strip()
                    if desc:
                        st.caption(desc)

        refs = paper.get("references") or []
        if refs:
            linked_n = sum(1 for r in refs if r.get("linked_paper_id"))
            with st.expander(f"📑 References ({len(refs)} parsed · {linked_n} in this chat)"):
                for idx_r, r in enumerate(refs, 1):
                    r_title = html.escape(
                        str(r.get("title") or r.get("raw_text") or "Untitled")[:240]
                    )
                    r_year = f" ({int(r['year'])})" if r.get("year") else ""
                    badge = (
                        "<span style='font-size:0.7rem;padding:1px 6px;border-radius:4px;"
                        "background:rgba(16,185,129,0.16);color:#10b981;margin-left:6px'>"
                        "In this chat</span>"
                        if r.get("linked_paper_id")
                        else ""
                    )
                    meta_parts: list[str] = []
                    if r.get("doi"):
                        meta_parts.append(f"DOI: {html.escape(str(r['doi']))}")
                    elif r.get("arxiv_id"):
                        meta_parts.append(f"arXiv:{html.escape(str(r['arxiv_id']))}")
                    st.markdown(
                        f"<div style='padding:5px 0;border-bottom:1px solid #1e1e2a;"
                        f"font-size:0.82rem'><b>[{idx_r}]</b> {r_title}{r_year}{badge}"
                        f"<div style='font-size:0.74rem;color:#8888aa'>{' · '.join(meta_parts)}</div></div>",
                        unsafe_allow_html=True,
                    )

    cross = analysis.get("cross_paper_gaps") or {}
    if cross and cross.get("gaps"):
        with st.expander("🔀 Cross-Paper Research Gaps"):
            if cross.get("field_insight"):
                st.markdown(
                    "<div style='margin-bottom:12px;padding:12px 16px;"
                    "background:rgba(99,102,241,0.06);border-radius:8px;"
                    f"font-size:0.88rem'>💡 {html.escape(str(cross['field_insight']))}</div>",
                    unsafe_allow_html=True,
                )
            for i, gap in enumerate(cross["gaps"], 1):
                gs = (
                    float(gap["combined_score"])
                    if gap.get("combined_score") is not None
                    else float(gap.get("novelty_score") or 0.0)
                )
                chips: list[str] = []
                if gap.get("plausibility_score") is not None:
                    chips.append(f"Plausibility {float(gap['plausibility_score']):.2f}")
                if gap.get("workspace_novelty_score") is not None:
                    chips.append(f"Ref/Chat Novelty {float(gap['workspace_novelty_score']):.1f}/10")
                if gap.get("evidence_score") is not None:
                    chips.append(f"Evidence {float(gap['evidence_score']):.2f}")
                chips_line = (
                    f"<small style='color:#a5b4fc'>{html.escape(' · '.join(chips))}</small><br>"
                    if chips
                    else ""
                )
                warn_raw = str(gap.get("domain_warning") or "").strip()
                warn_line = (
                    f"<small style='color:#f59e0b'>⚠ {html.escape(warn_raw)}</small><br>"
                    if warn_raw
                    else ""
                )
                st.markdown(
                    f'<div class="gap-item">'
                    f"<b>#{i} [{gs:.1f}/10]</b> {html.escape(str(gap.get('gap') or ''))}<br>"
                    f"{chips_line}"
                    f"{warn_line}"
                    f"<small>📄 {html.escape(str(gap.get('paper_1', '')))} × {html.escape(str(gap.get('paper_2', '')))}</small><br>"
                    f"<small>📎 {html.escape(str(gap.get('supporting_evidence', '')))}</small><br>"
                    f"<small>🧪 {html.escape(str(gap.get('suggested_experiment', '')))}</small>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    comp = analysis.get("comparison") or {}
    if comp:
        with st.expander("📊 Comparison"):
            if comp.get("positioning"):
                st.markdown(
                    f"<div style='margin-bottom:12px;padding:12px 16px;"
                    f"background:rgba(99,102,241,0.06);border-radius:8px;font-size:0.88rem'>"
                    f"<b style='color:#a5b4fc'>Positioning:</b> {html.escape(str(comp['positioning']))}</div>",
                    unsafe_allow_html=True,
                )
            if comp.get("evolution_trends"):
                st.markdown(
                    f"<div style='margin-bottom:16px;font-size:0.88rem;color:#8888aa'>"
                    f"<b style='color:#d0d0e8'>Evolution:</b> {html.escape(str(comp['evolution_trends']))}</div>",
                    unsafe_allow_html=True,
                )
            table = comp.get("comparison_table") or {}
            if table.get("headers") and table.get("rows"):
                st.dataframe(
                    _safe_dataframe(table["headers"], table["rows"]),
                    use_container_width=True,
                    hide_index=True,
                )
            ranking_str = _normalize_ranking(comp.get("ranking", ""))
            if ranking_str:
                st.markdown(
                    f"<div style='margin-top:12px;padding:10px 14px;"
                    f"background:rgba(99,102,241,0.04);border-radius:8px;"
                    f"font-size:0.85rem;color:#d0d0e8'>"
                    f"<span style='font-size:0.7rem;color:#55556a;"
                    f"text-transform:uppercase;letter-spacing:0.08em;"
                    f"display:block;margin-bottom:6px'>Ranking</span>"
                    f"{html.escape(ranking_str)}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    lit = analysis.get("literature_review") or {}
    if lit and lit.get("review_text"):
        with st.expander("📚 Literature Review"):
            themes = lit.get("themes") or []
            if themes:
                theme_html = " <span style='color:#55556a'>·</span> ".join(
                    f"<span style='color:#a5b4fc'>"
                    f"{html.escape(str(t if isinstance(t, str) else t.get('gap', t)))}"
                    f"</span>"
                    for t in themes
                )
                st.markdown(
                    f"<div style='margin-bottom:14px;font-size:0.82rem'>"
                    f"<span style='color:#55556a;text-transform:uppercase;"
                    f"font-size:0.7rem;letter-spacing:0.08em'>Themes</span><br>"
                    f"{theme_html}</div>",
                    unsafe_allow_html=True,
                )
            st.markdown(_normalize_review_text(str(lit["review_text"])))
            if lit.get("research_gaps_summary"):
                st.markdown(
                    f"<div style='margin-top:14px;padding:12px 16px;"
                    f"background:rgba(99,102,241,0.06);border-radius:8px;font-size:0.85rem'>"
                    f"<b style='color:#a5b4fc'>Gaps:</b> {html.escape(str(lit['research_gaps_summary']))}</div>",
                    unsafe_allow_html=True,
                )
            if lit.get("future_directions"):
                st.markdown(
                    f"<div style='margin-top:10px;font-size:0.85rem;color:#8888aa'>"
                    f"<b style='color:#d0d0e8'>Future:</b> {html.escape(str(lit['future_directions']))}</div>",
                    unsafe_allow_html=True,
                )
            bibliography = lit.get("bibliography") or []
            if bibliography:
                st.markdown(
                    "<div style='margin-top:14px;font-size:0.72rem;color:#8888aa;"
                    "text-transform:uppercase;letter-spacing:0.08em;"
                    "margin-bottom:6px'>Bibliography</div>",
                    unsafe_allow_html=True,
                )
                for b in bibliography:
                    line = html.escape(str(b.get("formatted") or b.get("title") or ""))
                    st.markdown(
                        f"<div style='font-size:0.8rem;color:#b8b8cc;margin-bottom:3px'>{line}</div>",
                        unsafe_allow_html=True,
                    )

    render_export_button(analysis, backend_url=backend_url, chat_id=chat_id)
