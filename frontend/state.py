"""Centralized Streamlit session_state keys and typed accessors (PDF-only, multi-user)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.research_intelligence_system.config.settings import settings


class SessionKeys:
    TOKEN = "token"
    REFRESH_TOKEN = "refresh_token"
    USER = "user"
    USER_ID = "user_id"
    SESSION_EXPIRED = "session_expired"
    CURRENT_CHAT_ID = "current_chat_id"
    CHATS = "chats"
    CHATS_LOADED = "chats_loaded"
    LLM_ID = "llm_id"
    ANALYSIS_CACHE = "analysis_cache"
    POLL_INGEST_CHAT_ID = "poll_ingest_chat_id"
    POLL_ANALYSIS_CHAT_ID = "poll_analysis_chat_id"
    LAST_ANALYSIS_ERROR = "last_analysis_error"
    CHAT_SEARCH = "chat_history_search"
    EXPORT_ZIP_CACHE = "_export_zip_cache"


def init_state(default_llm_id: str | None = None) -> None:
    resolved_default = default_llm_id or settings.OLLAMA_MODEL
    defaults: dict[str, Any] = {
        SessionKeys.TOKEN: None,
        SessionKeys.REFRESH_TOKEN: None,
        SessionKeys.USER: None,
        SessionKeys.USER_ID: "",
        SessionKeys.SESSION_EXPIRED: False,
        SessionKeys.CURRENT_CHAT_ID: None,
        SessionKeys.CHATS: {},
        SessionKeys.CHATS_LOADED: False,
        SessionKeys.LLM_ID: resolved_default,
        SessionKeys.ANALYSIS_CACHE: {},
        SessionKeys.POLL_INGEST_CHAT_ID: None,
        SessionKeys.POLL_ANALYSIS_CHAT_ID: None,
        SessionKeys.LAST_ANALYSIS_ERROR: "",
        SessionKeys.CHAT_SEARCH: "",
        SessionKeys.EXPORT_ZIP_CACHE: None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def get_token() -> str | None:
    return st.session_state.get(SessionKeys.TOKEN)


def get_refresh_token() -> str | None:
    return st.session_state.get(SessionKeys.REFRESH_TOKEN)


def set_auth(
    token: str,
    refresh_token: str | None,
    user: str | None = None,
    user_id: str | None = None,
) -> None:
    st.session_state[SessionKeys.TOKEN] = token
    st.session_state[SessionKeys.REFRESH_TOKEN] = refresh_token
    if user is not None:
        st.session_state[SessionKeys.USER] = user
    if user_id is not None:
        st.session_state[SessionKeys.USER_ID] = str(user_id)
    st.session_state[SessionKeys.SESSION_EXPIRED] = False


def clear_auth(expired: bool = False) -> None:
    st.session_state[SessionKeys.TOKEN] = None
    st.session_state[SessionKeys.REFRESH_TOKEN] = None
    st.session_state[SessionKeys.USER] = None
    st.session_state[SessionKeys.USER_ID] = ""
    st.session_state[SessionKeys.SESSION_EXPIRED] = expired
    st.session_state[SessionKeys.CHATS] = {}
    st.session_state[SessionKeys.CHATS_LOADED] = False
    st.session_state[SessionKeys.CURRENT_CHAT_ID] = None
    st.session_state[SessionKeys.ANALYSIS_CACHE] = {}
    st.session_state[SessionKeys.POLL_INGEST_CHAT_ID] = None
    st.session_state[SessionKeys.POLL_ANALYSIS_CHAT_ID] = None
    st.session_state[SessionKeys.LAST_ANALYSIS_ERROR] = ""
    st.session_state[SessionKeys.CHAT_SEARCH] = ""
    st.session_state[SessionKeys.EXPORT_ZIP_CACHE] = None
    # Clear per-chat dynamic UI keys so logout leaves zero residual user data
    st.session_state.pop("sidebar_chat_filter", None)
    prefixes = (
        "zotero_seeded_",
        "_show_page_",
        "_kg_limit_",
        "bib_seeded_",
        f"{SessionKeys.CHAT_SEARCH}_",
        "up_",
        "kg_",
        "pg_min_",
        "bib_up_",
    )
    for k in list(st.session_state.keys()):
        if str(k).startswith(prefixes):
            st.session_state.pop(k, None)


def is_session_expired() -> bool:
    return bool(st.session_state.get(SessionKeys.SESSION_EXPIRED, False))


def get_user() -> str:
    return str(st.session_state.get(SessionKeys.USER) or "")


def get_user_scope() -> str:
    """Stable non-secret user identifier for `@st.cache_data` isolation across accounts."""
    return str(st.session_state.get(SessionKeys.USER_ID) or get_user() or "anon")


def get_chats() -> dict[str, dict[str, Any]]:
    return st.session_state.setdefault(SessionKeys.CHATS, {})


def get_current_chat_id() -> str | None:
    return st.session_state.get(SessionKeys.CURRENT_CHAT_ID)


def set_current_chat_id(cid: str | None) -> None:
    st.session_state[SessionKeys.CURRENT_CHAT_ID] = cid


def get_chats_loaded() -> bool:
    return bool(st.session_state.get(SessionKeys.CHATS_LOADED, False))


def set_chats_loaded(loaded: bool) -> None:
    st.session_state[SessionKeys.CHATS_LOADED] = loaded


def get_llm_id(fallback: str | None = None) -> str:
    return str(st.session_state.get(SessionKeys.LLM_ID) or fallback or settings.OLLAMA_MODEL)


def set_llm_id(llm_id: str) -> None:
    st.session_state[SessionKeys.LLM_ID] = llm_id


def get_analysis_cache() -> dict[str, dict[str, Any]]:
    return st.session_state.setdefault(SessionKeys.ANALYSIS_CACHE, {})


def invalidate_chat_analysis(cid: str) -> None:
    get_analysis_cache().pop(cid, None)
    st.session_state[SessionKeys.EXPORT_ZIP_CACHE] = None


def get_poll_ingest_chat_id() -> str | None:
    return st.session_state.get(SessionKeys.POLL_INGEST_CHAT_ID)


def set_poll_ingest_chat_id(cid: str | None) -> None:
    st.session_state[SessionKeys.POLL_INGEST_CHAT_ID] = cid


def get_poll_analysis_chat_id() -> str | None:
    return st.session_state.get(SessionKeys.POLL_ANALYSIS_CHAT_ID)


def set_poll_analysis_chat_id(cid: str | None) -> None:
    st.session_state[SessionKeys.POLL_ANALYSIS_CHAT_ID] = cid


def get_last_analysis_error() -> str:
    return str(st.session_state.get(SessionKeys.LAST_ANALYSIS_ERROR) or "")


def set_last_analysis_error(err: str) -> None:
    st.session_state[SessionKeys.LAST_ANALYSIS_ERROR] = err or ""


def filter_chat_messages(messages: list, query: str) -> list:
    q = (query or "").strip().lower()
    if not q:
        return list(messages)
    return [m for m in messages if q in str(m.get("content") or "").lower()]
