"""Resilient Streamlit API client with retries, auto JWT refresh, and user-scoped caches."""

from __future__ import annotations

import logging
import time
from typing import Any

import requests
import streamlit as st

from frontend import state

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = frozenset({502, 503, 504})
_DEFAULT_GET_TIMEOUT = 15.0
_DEFAULT_MUTATION_TIMEOUT = 60.0
_GET_RETRIES = 2


@st.cache_resource
def get_http_session() -> requests.Session:
    return requests.Session()


def auth_headers() -> dict[str, str]:
    tok = state.get_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _notify_error(message: str, icon: str = "⚠️") -> None:
    toast = getattr(st, "toast", None)
    if callable(toast):
        try:
            toast(message, icon=icon)
            return
        except Exception as exc:  # noqa: BLE001
            logger.debug("toast unavailable: %s", exc)
    st.error(message)


def refresh_access_token(backend_url: str, session: requests.Session | None = None) -> bool:
    refresh_tok = state.get_refresh_token()
    sess = session or get_http_session()
    payload: dict[str, Any] = {"refresh_token": refresh_tok} if refresh_tok else {}
    try:
        r = sess.post(
            f"{backend_url}/auth/refresh",
            json=payload,
            timeout=10,
        )
        if r.status_code == 200:
            data = r.json()
            user_obj = data.get("user") if isinstance(data.get("user"), dict) else {}
            state.set_auth(
                token=data["access_token"],
                refresh_token=data.get("refresh_token", refresh_tok),
                user=user_obj.get("username") if user_obj else None,
                user_id=user_obj.get("id") if user_obj else None,
            )
            return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Token refresh failed: %s", exc)
    state.clear_auth(expired=True)
    return False


def api_request(
    backend_url: str,
    method: str,
    path: str,
    show_error: bool = True,
    retries: int | None = None,
    timeout: float | None = None,
    session: requests.Session | None = None,
    include_auth: bool = True,
    **kw: Any,
) -> requests.Response | None:
    meth = method.lower()
    is_get = meth == "get"
    max_retries = _GET_RETRIES if (retries is None and is_get) else int(retries or 0)
    req_timeout = (
        timeout
        if timeout is not None
        else (_DEFAULT_GET_TIMEOUT if is_get else _DEFAULT_MUTATION_TIMEOUT)
    )
    sess = session or get_http_session()
    url = f"{backend_url}{path}"

    last_exc: Exception | None = None
    refreshed = False
    for attempt in range(max_retries + 1):
        try:
            headers = auth_headers() if include_auth else {}
            resp = getattr(sess, meth)(
                url,
                headers=headers,
                timeout=req_timeout,
                **kw,
            )
            if include_auth and resp.status_code == 401 and not refreshed:
                refreshed = True
                if refresh_access_token(backend_url, session=sess):
                    continue
                if show_error:
                    _notify_error("Session expired — please sign in again.", icon="🔒")
                return resp

            if is_get and resp.status_code in _RETRYABLE_STATUS and attempt < max_retries:
                time.sleep(0.25 * (attempt + 1))
                continue

            if show_error and resp.status_code >= 400 and resp.status_code != 401:
                detail = ""
                try:
                    detail = str(resp.json().get("detail") or "")
                except ValueError:
                    detail = ""
                label = "Server error" if resp.status_code >= 500 else "Request error"
                _notify_error(detail or f"{label} ({resp.status_code}) on {path}")
            return resp
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if is_get and attempt < max_retries:
                time.sleep(0.25 * (attempt + 1))
                continue
            break

    if show_error and last_exc is not None:
        _notify_error(f"Connection error: {last_exc}")
    return None


def _cached_get_json(backend_url: str, path: str, token: str) -> Any | None:
    """GET JSON helper with bounded retries and 401 refresh for cached UI reads."""
    sess = get_http_session()
    cur_token = token
    refreshed = False
    for attempt in range(_GET_RETRIES + 1):
        try:
            r = sess.get(
                f"{backend_url}{path}",
                headers={"Authorization": f"Bearer {cur_token}"},
                timeout=_DEFAULT_GET_TIMEOUT,
            )
            if r.status_code == 401 and not refreshed:
                refreshed = True
                if refresh_access_token(backend_url, session=sess):
                    cur_token = state.get_token() or cur_token
                    continue
                return None
            if r.status_code in _RETRYABLE_STATUS and attempt < _GET_RETRIES:
                time.sleep(0.25 * (attempt + 1))
                continue
            if r.status_code == 200:
                return r.json()
            logger.warning("cached GET %s HTTP %s", path, r.status_code)
            return None
        except Exception as exc:  # noqa: BLE001
            if attempt < _GET_RETRIES:
                time.sleep(0.25 * (attempt + 1))
                continue
            logger.warning("cached GET %s error: %s", path, exc)
    return None


@st.cache_data(ttl=30, max_entries=16, show_spinner=False)
def fetch_chats_cached(
    backend_url: str,
    user_scope: str,
    _token: str,
) -> list[dict[str, Any]] | None:
    _ = user_scope
    return _cached_get_json(backend_url, "/chats", _token)


@st.cache_data(ttl=60, max_entries=32, show_spinner=False)
def fetch_analysis_cached(
    backend_url: str,
    user_scope: str,
    _token: str,
    chat_id: str,
) -> dict[str, Any] | None:
    _ = user_scope
    return _cached_get_json(backend_url, f"/chats/{chat_id}/analysis", _token)


def invalidate_data_caches() -> None:
    """Clear all short-TTL user-facing caches after mutations or logout (fixes H-20)."""
    fetch_chats_cached.clear()
    fetch_analysis_cached.clear()
    try:
        from frontend.graph_ui import fetch_evolution, fetch_graph, fetch_persistent_gaps

        fetch_graph.clear()
        fetch_evolution.clear()
        fetch_persistent_gaps.clear()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed clearing graph caches: %s", exc)
    try:
        from frontend.page_viewer import fetch_figure_png, fetch_page_png

        fetch_page_png.clear()
        fetch_figure_png.clear()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed clearing page viewer caches: %s", exc)
