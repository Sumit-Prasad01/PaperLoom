"""Resilient httpx API client for PaperLoom Streamlit UI (single retry/refresh path)."""

from __future__ import annotations

import http.cookiejar
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import streamlit as st

from frontend import state

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = frozenset({502, 503, 504})
_DEFAULT_GET_TIMEOUT = 15.0
_DEFAULT_MUTATION_TIMEOUT = 60.0
_GET_RETRIES = 2


class _RejectAllCookies(http.cookiejar.DefaultCookiePolicy):
    """Prevent cross-session refresh-cookie leakage across Streamlit users."""

    def set_ok(self, cookie: Any, request: Any) -> bool:
        return False

    def return_ok(self, cookie: Any, request: Any) -> bool:
        return False


@st.cache_resource
def get_http_session() -> httpx.Client:
    client = httpx.Client(timeout=_DEFAULT_MUTATION_TIMEOUT)
    client.cookies.jar.set_policy(_RejectAllCookies())
    return client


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


def refresh_access_token(backend_url: str, session: httpx.Client | None = None) -> bool:
    refresh_tok = state.get_refresh_token()
    sess = session or get_http_session()
    payload: dict[str, Any] = {"refresh_token": refresh_tok} if refresh_tok else {}
    try:
        r = sess.post(f"{backend_url}/auth/refresh", json=payload, timeout=10.0)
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
    session: httpx.Client | None = None,
    include_auth: bool = True,
    auth_token_override: str | None = None,
    **kw: Any,
) -> httpx.Response | None:
    meth = method.upper()
    is_get = meth == "GET"
    max_retries = _GET_RETRIES if (retries is None and is_get) else int(retries or 0)
    req_timeout = (
        timeout
        if timeout is not None
        else (_DEFAULT_GET_TIMEOUT if is_get else _DEFAULT_MUTATION_TIMEOUT)
    )
    sess = session or get_http_session()
    url = f"{backend_url}{path}"
    cur_token = auth_token_override
    raw_extra_headers = kw.pop("headers", None)
    extra_headers = dict(raw_extra_headers) if isinstance(raw_extra_headers, dict) else None

    last_exc: Exception | None = None
    refreshed = False
    for attempt in range(max_retries + 1):
        try:
            if not include_auth:
                headers: dict[str, str] = {}
            elif cur_token is not None:
                headers = {"Authorization": f"Bearer {cur_token}"}
            else:
                headers = auth_headers()
            if extra_headers is not None:
                headers = {**headers, **extra_headers}
            resp = sess.request(meth, url, headers=headers, timeout=req_timeout, **kw)
            if include_auth and resp.status_code == 401 and not refreshed:
                refreshed = True
                if refresh_access_token(backend_url, session=sess):
                    cur_token = state.get_token() or cur_token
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

    if last_exc is not None:
        logger.warning("API request %s %s failed: %s", meth, path, last_exc)
        if show_error:
            _notify_error("Connection error. Check that the backend server is running.")
    return None


@contextmanager
def open_authed_stream(
    backend_url: str,
    path: str,
    json_body: dict[str, Any],
    *,
    timeout: float = 120.0,
    session: httpx.Client | None = None,
) -> Iterator[httpx.Response]:
    """Open an authenticated streaming POST with a single 401 token refresh and retry."""
    sess = session or get_http_session()
    url = f"{backend_url}{path}"
    with sess.stream(
        "POST",
        url,
        headers=auth_headers(),
        json=json_body,
        timeout=timeout,
    ) as resp:
        if resp.status_code == 401 and refresh_access_token(backend_url, session=sess):
            with sess.stream(
                "POST",
                url,
                headers=auth_headers(),
                json=json_body,
                timeout=timeout,
            ) as retried:
                yield retried
            return
        yield resp


def _cached_get_json(backend_url: str, path: str, token: str) -> Any | None:
    r = api_request(
        backend_url,
        "GET",
        path,
        show_error=False,
        auth_token_override=token,
    )
    if r is None:
        return None
    if r.status_code == 200:
        return r.json()
    logger.warning("cached GET %s HTTP %s", path, r.status_code)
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


@st.cache_data(ttl=60, max_entries=4, show_spinner=False)
def fetch_health_cached(backend_url: str) -> dict[str, Any] | None:
    r = api_request(
        backend_url, "GET", "/health", show_error=False, include_auth=False, timeout=5.0
    )
    if r is not None and r.status_code == 200:
        return r.json()
    return None


_MODELS_CACHE_TTL = 60.0
_MODELS_CACHE_MAX = 4


class _ModelsCache:
    """Monotonic TTL cache that skips caching None (e.g. pre-login or transient failures)."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[dict[str, Any], float]] = {}

    def __call__(self, backend_url: str) -> dict[str, Any] | None:
        now = time.monotonic()
        cached = self._entries.get(backend_url)
        if cached is not None:
            payload, ts = cached
            if now - ts < _MODELS_CACHE_TTL:
                return payload
            self._entries.pop(backend_url, None)
        r = api_request(
            backend_url,
            "GET",
            "/models",
            show_error=False,
            timeout=5.0,
        )
        if r is not None and r.status_code == 200:
            try:
                data = r.json()
            except ValueError:
                return None
            if isinstance(data, dict):
                if len(self._entries) >= _MODELS_CACHE_MAX:
                    oldest = min(self._entries, key=lambda k: self._entries[k][1])
                    self._entries.pop(oldest, None)
                self._entries[backend_url] = (data, now)
                return data
        return None

    def clear(self) -> None:
        self._entries.clear()


fetch_models_cached = _ModelsCache()


def invalidate_data_caches() -> None:
    fetch_chats_cached.clear()
    fetch_analysis_cached.clear()
    fetch_models_cached.clear()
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
