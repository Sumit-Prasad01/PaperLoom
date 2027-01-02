"""Main Streamlit entrypoint (PDF-only local Ollama, native SSE parser, XSS-safe rendering)."""

from __future__ import annotations

import html
import json
import logging
import sys
import uuid
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st  # noqa: E402

from frontend import state  # noqa: E402
from frontend.analysis_ui import render_analysis  # noqa: E402
from frontend.api_client import (  # noqa: E402
    api_request,
    auth_headers,
    fetch_analysis_cached,
    fetch_chats_cached,
    fetch_models_cached,
    invalidate_data_caches,
    open_authed_stream,
)
from frontend.auth_ui import render_login_page  # noqa: E402
from frontend.config import BACKEND_ORIGIN_URL, DEFAULT_LLM_OPTIONS  # noqa: E402
from frontend.export_ui import clean_paper_name  # noqa: E402
from frontend.page_viewer import render_view_page_button  # noqa: E402
from frontend.sidebar_ui import render_sidebar  # noqa: E402
from frontend.state import filter_chat_messages  # noqa: E402
from frontend.styles import GLOBAL_CSS, THINKING_HTML  # noqa: E402

logger = logging.getLogger(__name__)
BACKEND = BACKEND_ORIGIN_URL
LLM_OPTIONS = DEFAULT_LLM_OPTIONS
_ALLOWED_SSE_EVENTS = frozenset({"message", "delta", "sources", "error"})


def _resolve_llm_options() -> list[str]:
    """Return backend-advertised Ollama models with default first, else static fallback."""
    payload = fetch_models_cached(BACKEND)
    if not isinstance(payload, dict):
        return list(LLM_OPTIONS)
    allowed = payload.get("allowed_models")
    default_model = str(payload.get("default_model") or "").strip()
    options: list[str] = []
    if isinstance(allowed, list):
        for item in allowed:
            model_id = str(item or "").strip()
            if model_id and model_id not in options:
                options.append(model_id)
    if default_model:
        if default_model in options:
            options.remove(default_model)
        options.insert(0, default_model)
    return options or list(LLM_OPTIONS)


def _api(method: str, path: str, show_error: bool = True, **kw: Any):
    return api_request(BACKEND, method, path, show_error=show_error, **kw)


def _stage_badge(status: str) -> str:
    return {
        "succeeded": "✅",
        "complete": "✅",
        "partial": "⚠️",
        "skipped": "⏭️",
        "running": "⏳",
        "failed": "❌",
        "cancelled": "🛑",
    }.get(status, "○")


def _apply_inline_statuses(cid: str, chat: dict[str, Any], item: dict[str, Any]) -> None:
    """Apply bulk job statuses returned inline by `GET /chats` (eliminates 2N startup polls)."""
    ing = item.get("ingest_status")
    ana = item.get("analysis_status")
    if ing == "succeeded":
        chat["ready"] = True
    elif ing in ("queued", "running"):
        state.set_poll_ingest_chat_id(cid)
    if ana in ("succeeded", "partial"):
        chat["ready"] = True
        chat["analyzed"] = True
    elif ana in ("queued", "running"):
        chat["ready"] = True
        state.set_poll_analysis_chat_id(cid)
    elif ana in ("failed", "cancelled"):
        chat["ready"] = True


def _sync_chat_status(cid: str, chat: dict[str, Any]) -> None:
    if chat.get("ready") and chat.get("analyzed"):
        return
    r2 = _api("get", f"/chats/{cid}/analysis-status", show_error=False)
    if r2 and r2.status_code == 200:
        data = r2.json()
        status = data.get("status", "")
        if status in ("complete", "partial"):
            chat["ready"] = chat["analyzed"] = True
            if status == "partial" and data.get("error"):
                chat["analysis_error"] = data["error"]
            return
        if status == "running":
            chat["ready"] = True
            state.set_poll_analysis_chat_id(cid)
            return
        if status == "failed":
            chat["ready"] = True
            if data.get("error"):
                chat["analysis_error"] = data["error"]
            return
    if not chat.get("ready"):
        r3 = _api("get", f"/chats/{cid}/status", show_error=False)
        if r3 and r3.status_code == 200:
            s = r3.json().get("status", "")
            if s == "ready":
                chat["ready"] = True
            elif s == "processing":
                state.set_poll_ingest_chat_id(cid)


def _load_chats() -> None:
    tok = state.get_token()
    if not tok:
        return
    items = fetch_chats_cached(BACKEND, state.get_user_scope(), tok)
    if items is None:
        return
    chats = state.get_chats()
    for c in items:
        cid = c["id"]
        if cid not in chats:
            chats[cid] = {
                "title": c.get("title") or "New Chat",
                "messages": [],
                "ready": False,
                "analyzed": False,
                "llm_id": c.get("llm_id", LLM_OPTIONS[0]),
            }
        else:
            if c.get("title") and c["title"] != "New Chat":
                chats[cid]["title"] = c["title"]
            chats[cid]["llm_id"] = c.get("llm_id", chats[cid].get("llm_id", LLM_OPTIONS[0]))
        _apply_inline_statuses(cid, chats[cid], c)
    state.set_chats_loaded(True)


def _new_chat() -> None:
    r = _api(
        "post",
        "/chats",
        json={"title": "New Chat", "llm_id": state.get_llm_id(LLM_OPTIONS[0])},
    )
    if r and r.status_code == 201:
        data = r.json()
        cid = data["id"]
        state.get_chats()[cid] = {
            "title": data["title"],
            "messages": [],
            "ready": False,
            "analyzed": False,
            "llm_id": data["llm_id"],
        }
        state.set_current_chat_id(cid)
        invalidate_data_caches()
        st.rerun()


def _delete_chat(cid: str) -> None:
    r = _api("delete", f"/chats/{cid}")
    if r is None or r.status_code not in (200, 204):
        return
    state.get_chats().pop(cid, None)
    state.invalidate_chat_analysis(cid)
    if state.get_current_chat_id() == cid:
        state.set_current_chat_id(None)
    if state.get_poll_analysis_chat_id() == cid:
        state.set_poll_analysis_chat_id(None)
    if state.get_poll_ingest_chat_id() == cid:
        state.set_poll_ingest_chat_id(None)
    invalidate_data_caches()
    st.rerun()


def _switch_chat(cid: str) -> None:
    state.set_current_chat_id(cid)
    chat = state.get_chats()[cid]
    state.set_llm_id(chat.get("llm_id", LLM_OPTIONS[0]))
    if not chat["messages"]:
        r = _api("get", f"/chats/{cid}/history")
        if r and r.status_code == 200:
            chat["messages"] = r.json()
    _sync_chat_status(cid, chat)
    st.rerun()


def _update_chat_settings(cid: str, llm_id: str) -> None:
    r = _api("patch", f"/chats/{cid}", json={"llm_id": llm_id}, show_error=False)
    if r and r.status_code == 200:
        chat = state.get_chats().get(cid)
        if chat is not None:
            chat["llm_id"] = r.json().get("llm_id", llm_id)
        invalidate_data_caches()


def _remove_paper(cid: str, paper_id: str) -> None:
    r = _api("delete", f"/chats/{cid}/papers/{paper_id}")
    if r and r.status_code == 200:
        state.invalidate_chat_analysis(cid)
        invalidate_data_caches()
        refreshed = _fetch_analysis(cid, force_refresh=True)
        chat = state.get_chats().get(cid)
        if refreshed and refreshed.get("papers"):
            state.get_analysis_cache()[cid] = refreshed
        elif chat is not None:
            chat["analyzed"] = False
            _sync_chat_status(cid, chat)
        st.rerun()


def _upload(cid: str, file: Any) -> tuple[str, str]:
    r = _api(
        "post",
        f"/chats/{cid}/upload",
        files={"file": (file.name, file, "application/pdf")},
    )
    if r is None:
        return "error", "Connection failed."
    if r.status_code in (200, 202):
        return "ok", ""
    try:
        detail = str(r.json().get("detail", r.text))
    except ValueError:
        detail = r.text
    if r.status_code == 409:
        return "duplicate", detail
    return "error", detail


def _start_analysis(cid: str, resume: bool = True, force: bool = False) -> bool:
    r = _api(
        "post",
        f"/chats/{cid}/analyze",
        params={"resume": str(resume).lower(), "force": str(force).lower()},
        show_error=True,
    )
    if r and r.status_code == 200:
        state.set_poll_analysis_chat_id(cid)
        state.set_last_analysis_error("")
        chat = state.get_chats().get(cid)
        if chat is not None:
            chat.pop("analysis_error", None)
        return True
    if r is not None:
        try:
            detail = r.json().get("detail", f"HTTP {r.status_code}")
        except ValueError:
            detail = f"HTTP {r.status_code}"
        st.error(f"Failed to start analysis: {detail}")
    return False


def _cancel_analysis(cid: str) -> None:
    r = _api("post", f"/chats/{cid}/analysis/cancel", show_error=True)
    if r and r.status_code == 200:
        st.info("Cancellation requested — stopping after the current stage.")


def _fetch_analysis(cid: str, force_refresh: bool = False) -> dict[str, Any] | None:
    tok = state.get_token()
    if not tok:
        return None
    if force_refresh:
        fetch_analysis_cached.clear()
    return fetch_analysis_cached(BACKEND, state.get_user_scope(), tok, cid)


@st.fragment(run_every="2s")
def _ingest_status_fragment(cid: str) -> None:
    r = _api("get", f"/chats/{cid}/status", show_error=False)
    if not r or r.status_code != 200:
        st.caption("⏳ Checking PDF processing status …")
        return
    data = r.json()
    s = data.get("status", "unknown")
    if s == "ready":
        chat = state.get_chats().get(cid)
        if chat is not None:
            chat["ready"] = True
        state.set_poll_ingest_chat_id(None)
        invalidate_data_caches()
        st.success("✅ PDF indexed and ready!")
        st.rerun()
    elif s == "failed":
        state.set_poll_ingest_chat_id(None)
        st.error(f"❌ Indexing failed: {data.get('error') or 'unknown error'}")
        st.rerun()
    else:
        st.info("⏳ Indexing PDF in background — you can browse other chats while waiting.")


@st.fragment(run_every="3s")
def _analysis_status_fragment(cid: str) -> None:
    r = _api("get", f"/chats/{cid}/analysis-status", show_error=False)
    if not r or r.status_code != 200:
        st.caption("🤖 Checking analysis progress …")
        return
    data = r.json()
    status = data.get("status", "unknown")
    job_status = data.get("job_status", status)
    stages = data.get("stages") or []

    done_n = sum(1 for stg in stages if stg.get("status") in ("succeeded", "complete", "skipped"))
    total_n = max(len(stages), 1)
    if job_status == "queued":
        st.progress(0, text="🤖 Analysis queued — waiting to start …")
        if st.button("🛑 Cancel Analysis", key=f"cancel_btn_{cid}"):
            _cancel_analysis(cid)
        return

    if status == "running":
        st.progress(
            min(int(done_n / total_n * 100), 95),
            text=f"🤖 Running analysis ({done_n}/{len(stages)} stages finished)",
        )
        if stages:
            with st.expander("Stage progress", expanded=True):
                for stg in stages[-12:]:
                    dur = stg.get("duration_ms")
                    dur_txt = f" ({dur / 1000:.1f}s)" if isinstance(dur, (int, float)) else ""
                    st.caption(
                        f"{_stage_badge(str(stg.get('status') or ''))} "
                        f"`{stg.get('stage', '')}`{dur_txt}"
                    )
        if st.button("🛑 Cancel Analysis", key=f"cancel_btn_{cid}"):
            _cancel_analysis(cid)
        return

    if status in ("complete", "partial"):
        chat = state.get_chats().get(cid)
        if chat is not None:
            chat["analyzed"] = True
            if status == "partial" and data.get("error"):
                chat["analysis_error"] = str(data["error"])
            else:
                chat.pop("analysis_error", None)
        state.set_poll_analysis_chat_id(None)
        invalidate_data_caches()
        data_payload = _fetch_analysis(cid, force_refresh=True)
        if data_payload:
            state.get_analysis_cache()[cid] = data_payload
        if status == "partial":
            st.warning(
                f"⚠️ Analysis completed partially: {data.get('error') or 'some stages failed.'}"
            )
        else:
            st.success("✅ Analysis complete!")
        st.rerun()

    # Stop polling on failed, cancelled, pending, or not_started (fixes M-19)
    if status in ("failed", "cancelled", "pending", "not_started") or job_status == "cancelled":
        err_msg = str(
            data.get("error")
            or (
                "Analysis cancelled." if job_status == "cancelled" else "Analysis did not complete."
            )
        )
        chat = state.get_chats().get(cid)
        if chat is not None and status in ("failed", "cancelled"):
            chat["analysis_error"] = err_msg
        state.set_poll_analysis_chat_id(None)
        if status in ("failed", "cancelled"):
            state.set_last_analysis_error(err_msg)
            st.error(f"❌ Analysis stopped: {err_msg}")
        st.rerun()


def parse_sse_lines(lines: Any) -> Any:
    """Minimal RFC-compliant SSE parser yielding `(event_name, data_str)` tuples."""
    event_name = "message"
    data_lines: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        line = line.rstrip("\r\n")
        if not line:
            if data_lines:
                yield event_name, "\n".join(data_lines)
            event_name = "message"
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip() or "message"
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    if data_lines:
        yield event_name, "\n".join(data_lines)


def _read_stream_error_detail(resp: Any, fallback: str) -> str:
    try:
        if callable(getattr(resp, "read", None)):
            resp.read()
        data = resp.json()
        if isinstance(data, dict) and data.get("detail"):
            return str(data["detail"])
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to read stream error detail: %s", exc)
    return fallback


def _read_sse_stream(resp: Any, placeholder: Any) -> tuple[str, list[dict[str, Any]], str, bool]:
    full = ""
    sources: list[dict[str, Any]] = []
    final_answer = ""
    query_type = ""
    for event_name, data in parse_sse_lines(resp.iter_lines()):
        if data == "[DONE]":
            break
        if event_name not in _ALLOWED_SSE_EVENTS:
            continue
        if event_name == "sources":
            try:
                payload = json.loads(data)
                if isinstance(payload, dict):
                    sources = list(payload.get("sources") or [])
                    final_answer = str(payload.get("answer") or "")
                    qt = str(payload.get("query_type") or "")
                    if qt:
                        query_type = qt
            except json.JSONDecodeError as exc:
                logger.warning("Malformed SSE sources event: %s", exc)
            continue
        if event_name == "error":
            try:
                payload = json.loads(data)
            except json.JSONDecodeError as exc:
                logger.warning("Malformed SSE error event: %s", exc)
                return "Stream error.", [], "", True
            if isinstance(payload, dict):
                return str(payload.get("detail") or "Stream error."), [], "", True
            return "Stream error.", [], "", True
        try:
            payload = json.loads(data)
            delta = str(payload.get("delta") or "") if isinstance(payload, dict) else data
        except json.JSONDecodeError:
            delta = data
        full += delta
        # Never render untrusted streamed tokens with unsafe_allow_html (fixes H-20)
        placeholder.markdown(full + "▌")
    return final_answer or full, sources, query_type, False


def _stream_answer(
    cid: str, message: str, llm_id: str
) -> tuple[str, list[dict[str, Any]], str, bool]:
    placeholder = st.empty()
    placeholder.markdown(THINKING_HTML, unsafe_allow_html=True)
    try:
        with open_authed_stream(
            BACKEND,
            f"/chats/{cid}/stream",
            {"message": message, "llm_id": llm_id},
            timeout=120.0,
        ) as resp:
            if resp.status_code in (401, 429):
                default_msg = (
                    "Session expired — please sign in again."
                    if resp.status_code == 401
                    else "Rate limit reached — please wait a moment and try again."
                )
                msg = _read_stream_error_detail(resp, default_msg)
                placeholder.empty()
                st.error(msg)
                return msg, [], "", True
            if resp.status_code != 200:
                raise RuntimeError(f"Stream HTTP {resp.status_code}")
            full, sources, query_type, is_error = _read_sse_stream(resp, placeholder)
        if is_error:
            placeholder.empty()
            st.error(full)
            return full, [], "", True
        placeholder.markdown(full)
        return full, sources, query_type, False
    except Exception as exc:  # noqa: BLE001
        logger.warning("SSE stream failed, falling back to /message: %s", exc)
        r = _api("post", f"/chats/{cid}/message", json={"message": message, "llm_id": llm_id})
        if r is not None and r.status_code == 200:
            data = r.json()
            answer = str(data.get("answer") or "Error.")
            sources = list(data.get("sources") or [])
            query_type = str(data.get("query_type") or "")
            placeholder.markdown(answer)
            return answer, sources, query_type, False
        if r is not None and r.status_code in (401, 429):
            default_msg = (
                "Session expired — please sign in again."
                if r.status_code == 401
                else "Rate limit reached — please wait a moment and try again."
            )
            msg = _read_stream_error_detail(r, default_msg)
        else:
            msg = "Failed to get a response from the server."
        placeholder.empty()
        st.error(msg)
        return msg, [], "", True


def _render_sources_expander(
    chat_id: str, sources: list[dict[str, Any]], msg_key: str | int
) -> None:
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s_idx, source in enumerate(sources, 1):
            cite_num = source.get("index", s_idx)
            fname = clean_paper_name(str(source.get("filename") or "Paper"))
            page_num = source.get("page", 1)
            snippet = str(source.get("snippet") or "").strip()
            score = source.get("score")
            score_txt = f" · score {score:.2f}" if isinstance(score, (int, float)) else ""
            st.markdown(f"**[{cite_num}] {fname}** · p. {page_num}{score_txt}")
            if snippet:
                st.caption(snippet)
            paper_id = str(source.get("paper_id") or "")
            if paper_id and page_num:
                render_view_page_button(
                    BACKEND,
                    auth_headers(),
                    chat_id,
                    paper_id,
                    int(page_num),
                    highlight=snippet,
                    key=f"chat_{chat_id}_{msg_key}_{cite_num}_{s_idx}",
                )


# ══════════════════════════════════════════════════════════════════════════════
def _render_page() -> None:
    if not state.get_token():
        if state.is_session_expired():
            st.warning("🔒 Your session expired — please sign in again.")
        render_login_page(BACKEND)
        st.stop()

    if not state.get_chats_loaded():
        _load_chats()

    llm_options = _resolve_llm_options()
    action = render_sidebar(llm_options, _api, on_settings_change=_update_chat_settings)
    if action == "__new__":
        _new_chat()
    elif action and action.startswith("__select__"):
        _switch_chat(action.replace("__select__", ""))
    elif action and action.startswith("__delete__"):
        _delete_chat(action.replace("__delete__", ""))

    cid = state.get_current_chat_id()
    if not cid or cid not in state.get_chats():
        st.markdown(
            """
        <div style='display:flex;flex-direction:column;align-items:center;
                    justify-content:center;min-height:60vh;text-align:center'>
            <div style='font-family:monospace;font-size:3rem;
                        font-weight:700;letter-spacing:-0.04em;
                        background:linear-gradient(135deg,#6366f1,#a5b4fc,#10b981);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                        margin-bottom:16px'>
                PaperLoom
            </div>
            <div style='color:#8888aa;font-size:1rem;max-width:480px;line-height:1.7;
                        margin-bottom:32px'>
                Upload scientific PDFs and run local AI-powered analysis —
                summaries, entities, research gaps, knowledge graphs, and more.
            </div>
            <div style='color:#55556a;font-size:0.82rem'>
                ← Create a new chat to get started
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
        st.stop()

    chat = state.get_chats()[cid]

    st.markdown(
        f"<h1 style='font-family:monospace;font-size:1.4rem;"
        f"font-weight:700;letter-spacing:-0.03em;margin-bottom:4px'>"
        f"{html.escape(str(chat.get('title') or 'Chat'))}</h1>",
        unsafe_allow_html=True,
    )

    with st.expander("📎 Upload PDF(s)", expanded=not chat["ready"]):
        files = st.file_uploader(
            "Drop research papers here",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"up_{cid}",
            label_visibility="collapsed",
        )
        if files and st.button("Upload & Process", type="primary"):
            any_queued = False
            for f in files:
                with st.spinner(f"Uploading {f.name} …"):
                    outcome, detail = _upload(cid, f)
                if outcome == "duplicate":
                    chat["ready"] = True
                    st.warning(f"ℹ️ Duplicate skipped: {f.name} is already uploaded in this chat.")
                    continue
                if outcome != "ok":
                    st.error(f"Upload failed ({f.name}): {detail}")
                    continue
                any_queued = True
                st.toast(f"Queued {f.name} for indexing.", icon="📄")
            if any_queued:
                state.set_poll_ingest_chat_id(cid)
                invalidate_data_caches()
                st.rerun()

    if state.get_poll_ingest_chat_id() == cid:
        _ingest_status_fragment(cid)

    if not chat["ready"]:
        st.markdown(
            "<div style='text-align:center;padding:40px;color:#55556a;"
            "font-size:0.9rem'>Upload at least one PDF to begin.</div>",
            unsafe_allow_html=True,
        )
        st.stop()

    if state.get_poll_analysis_chat_id() == cid:
        _analysis_status_fragment(cid)
    elif not chat.get("analyzed"):
        st.markdown(
            '<div class="analysis-banner">'
            "✅ Paper ready — run the full local analysis pipeline to extract "
            "entities, summaries, references, research gaps, knowledge graph, comparison, "
            "and literature review."
            "</div>",
            unsafe_allow_html=True,
        )
        prev_err = chat.get("analysis_error") or state.get_last_analysis_error()
        if prev_err:
            st.warning(f"Previous run stopped: {prev_err}")
            a1, a2 = st.columns(2)
            with a1:
                if st.button(
                    "↻ Resume Failed Analysis", type="primary", use_container_width=True
                ) and _start_analysis(cid, resume=True, force=False):
                    st.rerun()
            with a2:
                if st.button("⬡ Rerun From Scratch", use_container_width=True) and _start_analysis(
                    cid, resume=False, force=True
                ):
                    st.rerun()
        elif st.button(
            "⬡ Run Analysis", type="primary", use_container_width=True
        ) and _start_analysis(cid, resume=True, force=False):
            st.rerun()

    if chat.get("analyzed"):
        analysis = state.get_analysis_cache().get(cid)
        if not analysis:
            analysis = _fetch_analysis(cid)
            if analysis:
                state.get_analysis_cache()[cid] = analysis
        if analysis:
            render_analysis(
                analysis,
                backend_url=BACKEND,
                headers=auth_headers(),
                chat_id=cid,
                on_remove_paper=_remove_paper,
            )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    history_query = ""
    if chat["messages"]:
        history_query = st.text_input(
            "Search chat history",
            placeholder="Search messages in this chat …",
            key=f"{state.SessionKeys.CHAT_SEARCH}_{cid}",
        )

    raw_messages = chat["messages"]
    orig_indices = {id(m): idx for idx, m in enumerate(raw_messages)}
    visible_messages = filter_chat_messages(raw_messages, history_query)
    if history_query.strip() and not visible_messages:
        st.caption(f"No messages matching `{history_query.strip()}`.")

    for fallback_idx, msg in enumerate(visible_messages):
        orig_idx = orig_indices.get(id(msg), fallback_idx)
        msg_key = str(msg.get("id") or orig_idx)
        with st.chat_message(msg["role"]):
            st.markdown(str(msg.get("content") or ""))
            if msg["role"] == "assistant":
                if msg.get("sources"):
                    _render_sources_expander(cid, msg["sources"], msg_key)
                if msg.get("source"):
                    qtype = str(msg.get("query_type") or "")
                    route_txt = f" · 🧭 {qtype}" if qtype else ""
                    st.caption(
                        f"📌 {msg['source']}{route_txt} · 🎯 confidence {msg.get('confidence', '')}"
                    )

    user_input = st.chat_input("Ask anything about your research paper …")
    if user_input:
        chat["messages"].append({"id": uuid.uuid4().hex, "role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            answer, sources, query_type, is_error = _stream_answer(
                cid, user_input, state.get_llm_id(llm_options[0])
            )

        if not is_error:
            chat["messages"].append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": answer,
                    "source": "stream",
                    "sources": sources,
                    "query_type": query_type,
                }
            )
            st.rerun()


if __name__ == "__main__":
    st.set_page_config(
        page_title="PaperLoom",
        page_icon="⬡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    state.init_state(LLM_OPTIONS[0])
    _render_page()
