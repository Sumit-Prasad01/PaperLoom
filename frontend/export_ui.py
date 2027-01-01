"""Thin server-backed export panel for PaperLoom (zero python-docx/ZIP/src imports)."""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

from frontend import state
from frontend.api_client import api_request
from frontend.helpers import clean_paper_title

logger = logging.getLogger(__name__)


def clean_paper_name(filename: str, default: str = "paper") -> str:
    return clean_paper_title(filename, default=default)


def _fetch_export(backend_url: str, chat_id: str, fmt: str) -> tuple[bytes, str] | None:
    if not backend_url or not chat_id:
        return None
    r = api_request(backend_url, "GET", f"/chats/{chat_id}/export/{fmt}", timeout=60.0)
    if r is None or r.status_code != 200:
        return None
    cd = r.headers.get("content-disposition") or ""
    fname = f"paperloom_{fmt}"
    if 'filename="' in cd:
        fname = cd.split('filename="', 1)[1].split('"', 1)[0] or fname
    return r.content, fname


def render_export_button(
    analysis: dict[str, Any],
    *,
    backend_url: str = "",
    chat_id: str = "",
) -> None:
    """Render lazy server-side export buttons (no eager JSON/ZIP rebuild on every rerun)."""
    papers = analysis.get("papers") or []
    lit = analysis.get("literature_review") or {}
    if not papers:
        return

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    cache: dict[str, tuple[bytes, str]] = st.session_state.setdefault(
        state.SessionKeys.EXPORT_CACHE, {}
    )
    active_cid = chat_id or str(state.get_current_chat_id() or "")

    with st.expander("📦 Export Results & Local Bibliography Import"):
        if not backend_url or not active_cid:
            st.caption("Connect to the PaperLoom API to download server-generated exports.")
            return

        st.markdown(
            "<div style='color:#8888aa;font-size:0.85rem;margin-bottom:10px'>"
            "Exports are built lazily on the server (ZIP bundle, BibTeX, RIS, Markdown, DOCX, "
            "LaTeX, GraphML, JSON).</div>",
            unsafe_allow_html=True,
        )

        formats = [
            ("zip", "Prepare ZIP Bundle", "application/zip"),
            ("bibtex", "Prepare BibTeX", "application/x-bibtex"),
            ("ris", "Prepare RIS", "application/x-research-info-systems"),
        ]
        if lit and lit.get("review_text"):
            formats.extend(
                [
                    ("markdown", "Prepare Review (.md)", "text/markdown"),
                    (
                        "docx",
                        "Prepare Review (.docx)",
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                    ("latex", "Prepare Review (.tex)", "application/x-tex"),
                ]
            )

        cols = st.columns(3)
        for idx, (fmt, label, mime) in enumerate(formats):
            key = f"{active_cid}:{fmt}"
            with cols[idx % 3]:
                if st.button(label, key=f"prep_exp_{active_cid}_{fmt}", use_container_width=True):
                    with st.spinner(f"Building {fmt} …"):
                        fetched = _fetch_export(backend_url, active_cid, fmt)
                    if fetched is not None:
                        cache[key] = fetched
                if key in cache:
                    data, fname = cache[key]
                    st.download_button(
                        f"⬇ {fname}",
                        data=data,
                        file_name=fname,
                        mime=mime,
                        key=f"dl_exp_{active_cid}_{fmt}",
                        use_container_width=True,
                    )

        st.divider()
        st.caption("Optional: Validate/import a local BibTeX (.bib) or CSV (.csv) bibliography.")
        z_file = st.file_uploader(
            "Import local BibTeX or CSV",
            type=["bib", "csv"],
            key=f"bib_up_{active_cid}",
            label_visibility="collapsed",
        )
        if z_file is not None and st.button("Parse Bibliography", key=f"parse_bib_{active_cid}"):
            if getattr(z_file, "size", 0) and int(z_file.size) > 2_000_000:
                st.error("Bibliography file exceeds 2 MB limit.")
                return
            raw_bytes = z_file.getvalue()
            if len(raw_bytes) > 2_000_000:
                st.error("Bibliography file exceeds 2 MB limit.")
                return
            raw = raw_bytes.decode("utf-8", errors="replace")
            r = api_request(
                backend_url,
                "POST",
                f"/chats/{active_cid}/bibliography/import",
                json={"filename": z_file.name, "content": raw},
            )
            if r is not None and r.status_code == 200:
                payload = r.json()
                st.session_state[f"bib_seeded_{active_cid}"] = payload.get("items") or []
                st.success(f"Imported {payload.get('count', 0)} reference(s) from {z_file.name}.")
