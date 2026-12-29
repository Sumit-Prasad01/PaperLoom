"""Shared user-scoped cached PDF page and figure preview helpers for Streamlit UI."""

from __future__ import annotations

import logging
from typing import Dict, Optional

import streamlit as st

from frontend import state
from frontend.api_client import get_http_session

logger = logging.getLogger(__name__)


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def fetch_page_png(
    backend_url: str,
    user_scope: str,
    _headers: Dict[str, str],
    chat_id: str,
    paper_id: str,
    page_number: int,
    highlight: str = "",
) -> Optional[bytes]:
    _ = user_scope
    if not chat_id or not paper_id or page_number < 1:
        return None
    params = {"highlight": highlight[:300]} if highlight else {}
    try:
        resp = get_http_session().get(
            f"{backend_url}/chats/{chat_id}/papers/{paper_id}/page/{page_number}.png",
            headers=_headers,
            params=params,
            timeout=15,
        )
        if resp.status_code == 200 and resp.content:
            return resp.content
        logger.warning("fetch_page_png HTTP %s", resp.status_code)
    except Exception as exc:
        logger.warning("fetch_page_png error: %s", exc)
    return None


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def fetch_figure_png(
    backend_url: str,
    user_scope: str,
    _headers: Dict[str, str],
    chat_id: str,
    paper_id: str,
    figure_id: str,
) -> Optional[bytes]:
    _ = user_scope
    if not chat_id or not paper_id or not figure_id:
        return None
    try:
        resp = get_http_session().get(
            f"{backend_url}/chats/{chat_id}/papers/{paper_id}/figures/{figure_id}.png",
            headers=_headers,
            timeout=15,
        )
        if resp.status_code == 200 and resp.content:
            return resp.content
        logger.warning("fetch_figure_png HTTP %s", resp.status_code)
    except Exception as exc:
        logger.warning("fetch_figure_png error: %s", exc)
    return None


def render_view_page_button(
    backend_url: str,
    headers: Dict[str, str],
    chat_id: str,
    paper_id: str,
    page_number: int,
    highlight: str = "",
    key: str = "",
    label: Optional[str] = None,
) -> None:
    if not chat_id or not paper_id or not page_number:
        return
    state_key = f"_show_page_{key}"
    if st.button(label or f"View page {page_number}", key=f"btn_{key}"):
        st.session_state[state_key] = not st.session_state.get(state_key, False)
    if st.session_state.get(state_key, False):
        with st.spinner(f"Loading page {page_number} …"):
            png = fetch_page_png(
                backend_url,
                state.get_user_scope(),
                headers,
                chat_id,
                paper_id,
                int(page_number),
                highlight or "",
            )
        if png:
            st.image(png, caption=f"Page {page_number}", use_container_width=True)
        else:
            st.caption("Page preview unavailable.")
