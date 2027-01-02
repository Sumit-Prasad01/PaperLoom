"""Comprehensive unit tests for all modules in `frontend/` (no network, GPU, or live backend)."""

from __future__ import annotations

import io
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import httpx
import plotly.graph_objects as go
import pytest

from frontend import (
    analysis_ui,
    api_client,
    auth_ui,
    export_ui,
    graph_ui,
    page_viewer,
    sidebar_ui,
    state,
)
from frontend import app as fe_app
from src.paperloom.config.settings import settings
from src.paperloom.constants import LLM_OPTIONS


class _RerunSignal(Exception):
    """Sentinel raised by FakeStreamlit.rerun() to match Streamlit control flow."""


class _StopSignal(Exception):
    """Sentinel raised by FakeStreamlit.stop() to match Streamlit control flow."""


class _Ctx:
    """Reusable context manager representing Streamlit layout containers."""

    def __init__(self, st_ref: FakeStreamlit, kind: str = "generic") -> None:
        self._st = st_ref
        self._kind = kind

    def __enter__(self) -> _Ctx:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False

    def markdown(self, body: str, unsafe_allow_html: bool = False) -> None:
        self._st.markdown(body, unsafe_allow_html=unsafe_allow_html)

    def caption(self, body: str) -> None:
        self._st.caption(body)

    def metric(
        self,
        label: str,
        value: Any,
        delta: Any = None,
        delta_color: str = "normal",
    ) -> None:
        self._st.metric(label, value, delta=delta, delta_color=delta_color)

    def button(self, label: str, **kwargs: Any) -> bool:
        return self._st.button(label, **kwargs)


class _Placeholder:
    def __init__(self) -> None:
        self.markdown_calls: list[tuple[str, bool]] = []
        self.cleared = False

    def markdown(self, body: str, unsafe_allow_html: bool = False) -> None:
        self.markdown_calls.append((body, unsafe_allow_html))

    def empty(self) -> None:
        self.cleared = True


class _FakeComponentsV1:
    def __init__(self) -> None:
        self.html_calls: list[tuple[str, dict[str, Any]]] = []

    def html(self, content: str, **kwargs: Any) -> None:
        self.html_calls.append((content, kwargs))


class _FakeComponents:
    def __init__(self) -> None:
        self.v1 = _FakeComponentsV1()


class FakeStreamlit:
    """Deterministic fake Streamlit surface for testing frontend renderers."""

    def __init__(self) -> None:
        self.session_state: dict[str, Any] = {}
        self.sidebar = _Ctx(self, "sidebar")
        self.components = _FakeComponents()

        self.buttons: dict[str, bool] = {}
        self.inputs: dict[str, Any] = {}
        self.on_change_trigger: set[str] = set()
        self.button_calls: list[tuple[str, str | None]] = []

        self.markdown_calls: list[tuple[str, bool]] = []
        self.write_calls: list[Any] = []
        self.error_calls: list[str] = []
        self.warning_calls: list[str] = []
        self.info_calls: list[str] = []
        self.success_calls: list[str] = []
        self.toast_calls: list[tuple[str, str | None]] = []
        self.caption_calls: list[str] = []
        self.metric_calls: list[tuple[str, Any, Any, str]] = []
        self.dataframe_calls: list[Any] = []
        self.code_calls: list[str] = []
        self.image_calls: list[tuple[bytes, str | None]] = []
        self.download_calls: list[dict[str, Any]] = []
        self.progress_calls: list[tuple[int, str | None]] = []
        self.plotly_calls: list[Any] = []
        self.placeholders: list[_Placeholder] = []
        self.divider_count = 0
        self.rerun_count = 0
        self.stop_count = 0

    def _lookup(self, mapping: dict[str, Any], key: str | None, label: str, default: Any) -> Any:
        if key is not None and key in mapping:
            return mapping[key]
        if label in mapping:
            return mapping[label]
        return default

    def columns(self, spec: int | list[int] | list[float], **_kw: Any) -> list[_Ctx]:
        count = spec if isinstance(spec, int) else len(spec)
        return [_Ctx(self, "col") for _ in range(count)]

    def tabs(self, labels: list[str]) -> list[_Ctx]:
        return [_Ctx(self, lbl) for lbl in labels]

    def expander(self, label: str, **_kw: Any) -> _Ctx:
        return _Ctx(self, label)

    def chat_message(self, role: str, **_kw: Any) -> _Ctx:
        return _Ctx(self, role)

    def spinner(self, _text: str = "") -> _Ctx:
        return _Ctx(self, "spinner")

    def form(self, key: str, **_kw: Any) -> _Ctx:
        return _Ctx(self, key)

    def empty(self) -> _Placeholder:
        ph = _Placeholder()
        self.placeholders.append(ph)
        return ph

    def button(self, label: str, key: str | None = None, **_kw: Any) -> bool:
        self.button_calls.append((label, key))
        return bool(self._lookup(self.buttons, key, label, False))

    def text_input(self, label: str, value: str = "", key: str | None = None, **_kw: Any) -> str:
        val = str(self._lookup(self.inputs, key, label, value))
        if key is not None:
            self.session_state[key] = val
        return val

    def selectbox(
        self,
        label: str,
        options: list[Any],
        index: int = 0,
        key: str | None = None,
        on_change: Callable[[], None] | None = None,
        **_kw: Any,
    ) -> Any:
        default = options[index] if options else None
        val = self._lookup(self.inputs, key, label, default)
        if key is not None:
            self.session_state[key] = val
        if callable(on_change) and (
            (key is not None and key in self.on_change_trigger) or label in self.on_change_trigger
        ):
            on_change()
        return val

    def multiselect(
        self,
        label: str,
        options: list[Any],
        default: list[Any] | None = None,
        key: str | None = None,
        **_kw: Any,
    ) -> list[Any]:
        _ = options
        return list(self._lookup(self.inputs, key, label, default or []))

    def radio(
        self,
        label: str,
        options: list[Any],
        index: int = 0,
        key: str | None = None,
        **_kw: Any,
    ) -> Any:
        default = options[index] if options else None
        return self._lookup(self.inputs, key, label, default)

    def checkbox(self, label: str, value: bool = False, key: str | None = None, **_kw: Any) -> bool:
        return bool(self._lookup(self.inputs, key, label, value))

    def toggle(self, label: str, value: bool = False, key: str | None = None, **_kw: Any) -> bool:
        return bool(self._lookup(self.inputs, key, label, value))

    def slider(
        self,
        label: str,
        min_value: float = 0.0,
        max_value: float = 1.0,
        value: float = 0.0,
        key: str | None = None,
        **_kw: Any,
    ) -> float:
        _ = (min_value, max_value)
        return float(self._lookup(self.inputs, key, label, value))

    def number_input(
        self,
        label: str,
        min_value: int | float = 0,
        max_value: int | float = 10,
        value: int | float = 1,
        key: str | None = None,
        **_kw: Any,
    ) -> int | float:
        _ = (min_value, max_value)
        return self._lookup(self.inputs, key, label, value)

    def file_uploader(self, label: str, key: str | None = None, **_kw: Any) -> Any:
        return self._lookup(self.inputs, key, label, None)

    def chat_input(self, label: str, key: str | None = None, **_kw: Any) -> str | None:
        return self._lookup(self.inputs, key, label, None)

    def markdown(self, body: str, unsafe_allow_html: bool = False) -> None:
        self.markdown_calls.append((str(body), bool(unsafe_allow_html)))

    def write(self, *args: Any) -> None:
        self.write_calls.extend(args)

    def error(self, body: str) -> None:
        self.error_calls.append(str(body))

    def warning(self, body: str) -> None:
        self.warning_calls.append(str(body))

    def info(self, body: str) -> None:
        self.info_calls.append(str(body))

    def success(self, body: str) -> None:
        self.success_calls.append(str(body))

    def toast(self, body: str, icon: str | None = None) -> None:
        self.toast_calls.append((str(body), icon))

    def caption(self, body: str) -> None:
        self.caption_calls.append(str(body))

    def metric(
        self,
        label: str,
        value: Any,
        delta: Any = None,
        delta_color: str = "normal",
    ) -> None:
        self.metric_calls.append((label, value, delta, delta_color))

    def dataframe(self, data: Any, **_kw: Any) -> None:
        self.dataframe_calls.append(data)

    def code(self, body: str, **_kw: Any) -> None:
        self.code_calls.append(str(body))

    def image(self, data: bytes, caption: str | None = None, **_kw: Any) -> None:
        self.image_calls.append((data, caption))

    def download_button(self, label: str, data: Any = None, **kwargs: Any) -> bool:
        self.download_calls.append({"label": label, "data": data, **kwargs})
        return False

    def progress(self, value: int, text: str | None = None) -> None:
        self.progress_calls.append((value, text))

    def plotly_chart(self, fig: Any, **_kw: Any) -> None:
        self.plotly_calls.append(fig)

    def divider(self) -> None:
        self.divider_count += 1

    def rerun(self) -> None:
        self.rerun_count += 1
        raise _RerunSignal()

    def stop(self) -> None:
        self.stop_count += 1
        raise _StopSignal()

    def cache_data(
        self, *_args: Any, **_kw: Any
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            fn.clear = lambda: None  # type: ignore[attr-defined]
            return fn

        return _decorator

    def cache_resource(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        fn.clear = lambda: None  # type: ignore[attr-defined]
        return fn

    def fragment(
        self, *_args: Any, **_kw: Any
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        json_data: Any = None,
        content: bytes = b"",
        text: str = "",
        json_error: bool = False,
        lines: list[str | bytes] | None = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self.content = content
        self.text = text
        self._json_error = json_error
        self._lines = lines or []

    def json(self) -> Any:
        if self._json_error:
            raise ValueError("not json")
        return self._json_data

    def iter_lines(self, decode_unicode: bool = True) -> Any:
        _ = decode_unicode
        yield from self._lines

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False


class _FakeUploadFile(io.BytesIO):
    def __init__(self, name: str, data: bytes) -> None:
        super().__init__(data)
        self.name = name


_REAL_CACHE_CLEARS = (
    api_client.fetch_chats_cached.clear,
    api_client.fetch_analysis_cached.clear,
    api_client.fetch_models_cached.clear,
    graph_ui.fetch_graph.clear,
    graph_ui.fetch_evolution.clear,
    graph_ui.fetch_persistent_gaps.clear,
    graph_ui.build_interactive_graph_html.clear,
    page_viewer.fetch_page_png.clear,
    page_viewer.fetch_figure_png.clear,
)


def _clear_all_frontend_caches() -> None:
    for clear_fn in _REAL_CACHE_CLEARS:
        clear_fn()


@pytest.fixture
def fake_st(monkeypatch: pytest.MonkeyPatch) -> FakeStreamlit:
    fake = FakeStreamlit()
    for mod in (
        state,
        api_client,
        auth_ui,
        sidebar_ui,
        analysis_ui,
        graph_ui,
        export_ui,
        page_viewer,
        fe_app,
    ):
        monkeypatch.setattr(mod, "st", fake)
    monkeypatch.setattr(analysis_ui, "components", fake.components.v1)
    monkeypatch.setattr(graph_ui, "components", fake.components.v1)
    monkeypatch.setattr(api_client.time, "sleep", lambda _s: None)
    _clear_all_frontend_caches()
    yield fake
    _clear_all_frontend_caches()


def _sample_analysis() -> dict[str, Any]:
    return {
        "papers": [
            {
                "paper_id": "p1",
                "filename": "2024_attention_<script>alert(1)</script>.pdf",
                "quality_score": 8.4,
                "faithfulness_score": 0.9,
                "hallucination_score": 0.4,
                "hallucinated_sentences": ["Bad <img src=x onerror=alert(1)> claim."],
                "refined_summary": "Fallback summary.",
                "summary_sentence_support": [
                    {
                        "claim": "Supported <b>claim</b>.",
                        "is_supported": True,
                        "best_page": 2,
                        "score": 0.93,
                        "best_evidence": "Evidence quote.",
                    },
                    {
                        "claim": "Flagged claim.",
                        "is_supported": False,
                        "checks_failed": ["numeric_<script>"],
                    },
                    {
                        "claim": "Unsupported without reason.",
                        "is_supported": False,
                    },
                    {
                        "claim": "",
                        "is_supported": True,
                    },
                    {
                        "claim": "Supported without page.",
                        "is_supported": True,
                        "best_page": None,
                    },
                ],
                "summaries": {
                    "overall": "skip me",
                    "comprehensive": "skip me too",
                    "methods": "Uses <i>LoRA</i>.",
                },
                "entities": {
                    "title": "Attention Paper",
                    "authors": ["Alice Smith", "Bob Jones"],
                    "year": 2024,
                    "doi": "10.1000/xyz",
                    "models": ["BERT", "<script>XSS</script>"],
                    "datasets": ["SciFact"],
                    "metrics": ["F1"],
                    "methods": ["LoRA"],
                    "tasks": ["Verification"],
                },
                "triples": [
                    {
                        "subject": "BERT",
                        "relation": "EVALUATED_ON",
                        "object": "SciFact",
                        "confidence": 0.9,
                    },
                    {
                        "subject": "<script>N</script>",
                        "relation": "USES",
                        "object": "LoRA",
                        "confidence": 0.7,
                    },
                ],
                "tables": [{"rows": [["Model", "F1"], ["BERT", "0.88"]]}],
                "figures": [
                    {
                        "id": "fig1",
                        "page": 3,
                        "caption": "Architecture <b>fig</b>",
                        "has_image": True,
                        "ocr_text": "Layer 1 -> Layer 2",
                    },
                    {
                        "id": "fig2",
                        "page": 4,
                        "caption": "No image figure",
                        "has_image": False,
                    },
                ],
                "references": [
                    {
                        "title": "Ref One <script>",
                        "year": 2020,
                        "doi": "10.1000/ref1",
                        "linked_paper_id": "p2",
                    },
                    {
                        "title": "Ref Two",
                        "arxiv_id": "2301.00001",
                    },
                ],
                "research_gaps": [
                    {
                        "gap": "High novelty <gap>",
                        "novelty_score": 8.5,
                        "supporting_evidence": "Ev1",
                        "suggested_experiment": "Exp1",
                    },
                    {
                        "gap": "Medium novelty",
                        "novelty_score": 6.5,
                        "supporting_evidence": "Ev2",
                        "suggested_experiment": "Exp2",
                    },
                    {
                        "gap": "Low novelty",
                        "novelty_score": 3.0,
                        "supporting_evidence": "Ev3",
                        "suggested_experiment": "Exp3",
                    },
                    "Plain string gap <x>",
                ],
                "future_directions": ["Explore quantization"],
            }
        ],
        "cross_paper_gaps": {
            "field_insight": "Field <b>insight</b>",
            "gaps": [
                {
                    "gap": "Cross <gap>",
                    "novelty_score": 7.5,
                    "paper_1": "P1",
                    "paper_2": "P2",
                    "supporting_evidence": "Ev",
                    "suggested_experiment": "Exp",
                }
            ],
        },
        "comparison": {
            "positioning": "Strong <pos>",
            "evolution_trends": "Steady <trend>",
            "comparison_table": {
                "headers": ["Model", "F1", "Notes"],
                "rows": [["BERT", "0.88"], ["RoBERTa", "0.91", "best", "extra"]],
            },
            "ranking": ["BERT", " ", "RoBERTa"],
        },
        "literature_review": {
            "overall_quality": 8.2,
            "themes": ["Efficiency", {"gap": "Grounding"}],
            "review_text": "Synthetic literature review body.",
            "research_gaps_summary": "Key <gaps>",
            "future_directions": "Next <steps>",
            "bibliography": [
                {"formatted": "Smith (2024). Attention."},
                {"title": "Jones (2023). Grounding."},
            ],
        },
        "evolution": {
            "curve": [
                {
                    "order": 1,
                    "paper_id": "p1",
                    "year": 2024,
                    "nodes": 5,
                    "edges": 4,
                    "gaps": 2,
                    "node_delta": 5,
                    "edge_delta": 4,
                    "gaps_closed": 0,
                    "gaps_opened": 2,
                    "closure_rate": 0.0,
                    "velocity": 0.0,
                }
            ]
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# 1. frontend/state.py
# ══════════════════════════════════════════════════════════════════════════════


def test_state_accessors_init_and_clear_auth(fake_st: FakeStreamlit) -> None:
    fake_st.session_state["keep_me"] = "yes"
    state.init_state()
    assert state.get_llm_id() == settings.OLLAMA_MODEL
    assert state.get_token() is None
    assert state.get_refresh_token() is None
    assert state.get_user_scope() == "anon"
    assert state.is_session_expired() is False
    assert state.get_chats() == {}
    assert state.get_chats_loaded() is False
    assert state.get_current_chat_id() is None
    assert state.get_poll_ingest_chat_id() is None
    assert state.get_poll_analysis_chat_id() is None
    assert state.get_last_analysis_error() == ""

    # Calling init_state again does not clobber existing state
    state.set_auth("tok1", "ref1", user="alice", user_id="42")
    state.init_state("other-model")
    assert state.get_llm_id() == settings.OLLAMA_MODEL
    assert state.get_token() == "tok1"
    assert state.get_refresh_token() == "ref1"
    assert state.get_user() == "alice"
    assert state.get_user_scope() == "42"

    # set_auth with optional user/user_id omitted preserves previous values
    state.set_auth("tok2", None)
    assert state.get_token() == "tok2"
    assert state.get_refresh_token() is None
    assert state.get_user() == "alice"
    assert state.get_user_scope() == "42"

    state.set_current_chat_id("c1")
    state.set_chats_loaded(True)
    state.set_llm_id("custom:llm")
    state.set_poll_ingest_chat_id("c1")
    state.set_poll_analysis_chat_id("c1")
    state.set_last_analysis_error("boom")
    state.get_analysis_cache()["c1"] = {"papers": []}
    fake_st.session_state[state.SessionKeys.EXPORT_CACHE] = {"c1:zip": (b"zip", "a.zip")}

    assert state.get_current_chat_id() == "c1"
    assert state.get_chats_loaded() is True
    assert state.get_llm_id() == "custom:llm"
    assert state.get_poll_ingest_chat_id() == "c1"
    assert state.get_poll_analysis_chat_id() == "c1"
    assert state.get_last_analysis_error() == "boom"

    state.invalidate_chat_analysis("c1")
    assert "c1" not in state.get_analysis_cache()
    assert fake_st.session_state[state.SessionKeys.EXPORT_CACHE] == {}

    # Dynamic per-chat keys must be wiped on clear_auth
    for k in ("_show_page_s1", "_kg_limit_c1", "bib_seeded_c1"):
        fake_st.session_state[k] = "secret"
    fake_st.session_state["unrelated_key"] = "stay"

    state.clear_auth(expired=True)
    assert state.get_token() is None
    assert state.is_session_expired() is True
    assert state.get_user() == ""
    assert state.get_user_scope() == "anon"
    assert state.get_chats() == {}
    assert state.get_chats_loaded() is False
    assert state.get_current_chat_id() is None
    assert state.get_poll_ingest_chat_id() is None
    assert state.get_poll_analysis_chat_id() is None
    assert state.get_last_analysis_error() == ""
    for k in ("_show_page_s1", "_kg_limit_c1", "bib_seeded_c1"):
        assert k not in fake_st.session_state
    assert fake_st.session_state["unrelated_key"] == "stay"

    # filter_chat_messages
    msgs = [
        {"role": "user", "content": "Hello BERT"},
        {"role": "assistant", "content": None},
        {"role": "assistant", "content": "SciFact result"},
    ]
    assert len(state.filter_chat_messages(msgs, "  ")) == 3
    assert len(state.filter_chat_messages(msgs, "bert")) == 1
    assert state.filter_chat_messages(msgs, "missing") == []


# ══════════════════════════════════════════════════════════════════════════════
# 2. frontend/api_client.py
# ══════════════════════════════════════════════════════════════════════════════


def test_api_client_session_headers_and_notify_error(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sess = api_client.get_http_session.__wrapped__()
    assert isinstance(sess, httpx.Client)
    sess.close()

    assert api_client.auth_headers() == {}
    state.set_auth("abc", "ref")
    assert api_client.auth_headers() == {"Authorization": "Bearer abc"}

    # toast happy path
    api_client._notify_error("Toast error")
    assert fake_st.toast_calls == [("Toast error", "⚠️")]

    # toast raises -> falls back to st.error
    def _broken_toast(_msg: str, icon: str | None = None) -> None:
        _ = icon
        raise RuntimeError("no toast")

    monkeypatch.setattr(fake_st, "toast", _broken_toast)
    api_client._notify_error("Fallback error")
    assert fake_st.error_calls == ["Fallback error"]


def test_api_client_retries_refresh_and_error_handling(fake_st: FakeStreamlit) -> None:
    state.set_auth("old-tok", "old-ref", user="u1", user_id="id1")

    # GET retries on 502/503 then succeeds, preserving caller-supplied headers across attempts
    get_responses = [_FakeResponse(502), _FakeResponse(503), _FakeResponse(200, {"ok": True})]
    get_calls = 0
    seen_retry_headers: list[dict[str, str]] = []

    def _request_get(
        _method: str, *_args: Any, headers: dict[str, str], **_kw: Any
    ) -> _FakeResponse:
        nonlocal get_calls
        seen_retry_headers.append(dict(headers))
        resp = get_responses[get_calls]
        get_calls += 1
        return resp

    sess = SimpleNamespace(request=_request_get)
    r = api_client.api_request(
        "http://api",
        "get",
        "/ping",
        headers={"X-Custom": "keep-me"},
        session=sess,
    )
    assert r is not None and r.status_code == 200 and get_calls == 3
    assert all(h.get("X-Custom") == "keep-me" for h in seen_retry_headers)

    # GET retries on ConnectError and eventually returns None + sanitized toast
    def _fail_get(_method: str, *_args: Any, **_kw: Any) -> _FakeResponse:
        raise httpx.ConnectError("secret-internal-host:5432 down")

    r_none = api_client.api_request(
        "http://api", "get", "/ping", session=SimpleNamespace(request=_fail_get)
    )
    assert r_none is None
    assert (
        fake_st.toast_calls[-1][0] == "Connection error. Check that the backend server is running."
    )
    assert all("secret-internal-host" not in msg for msg, _ in fake_st.toast_calls)

    # POST does not retry on 503 and extracts JSON detail on >=500
    post_calls = 0

    def _post_503(_method: str, *_args: Any, **_kw: Any) -> _FakeResponse:
        nonlocal post_calls
        post_calls += 1
        return _FakeResponse(503, {"detail": "backend overloaded"})

    fake_st.toast_calls.clear()
    r_post = api_client.api_request(
        "http://api", "post", "/do", session=SimpleNamespace(request=_post_503)
    )
    assert r_post is not None and r_post.status_code == 503 and post_calls == 1
    assert fake_st.toast_calls[-1][0] == "backend overloaded"

    # Non-JSON >=500 uses default status message
    fake_st.toast_calls.clear()
    api_client.api_request(
        "http://api",
        "post",
        "/boom",
        session=SimpleNamespace(request=lambda *_a, **_k: _FakeResponse(500, json_error=True)),
    )
    assert "Server error (500) on /boom" in fake_st.toast_calls[-1][0]

    # 401 -> refresh succeeds -> retries request with new token & preserved caller headers
    seen_auth: list[str] = []
    seen_custom: list[str] = []

    def _req_401_then_200(
        _method: str, _url: str, headers: dict[str, str], **_kw: Any
    ) -> _FakeResponse:
        seen_auth.append(headers.get("Authorization", ""))
        seen_custom.append(headers.get("X-Trace", ""))
        if len(seen_auth) == 1:
            return _FakeResponse(401)
        return _FakeResponse(200, {"ok": True})

    def _post_refresh(_url: str, json: dict[str, Any], **_kw: Any) -> _FakeResponse:
        assert json == {"refresh_token": "old-ref"}
        return _FakeResponse(
            200,
            {
                "access_token": "new-tok",
                "refresh_token": "new-ref",
                "user": {"username": "alice", "id": "u-99"},
            },
        )

    r_ref = api_client.api_request(
        "http://api",
        "get",
        "/secret",
        headers={"X-Trace": "t-42"},
        session=SimpleNamespace(request=_req_401_then_200, post=_post_refresh),
    )
    assert r_ref is not None and r_ref.status_code == 200
    assert seen_auth == ["Bearer old-tok", "Bearer new-tok"]
    assert seen_custom == ["t-42", "t-42"]
    assert state.get_token() == "new-tok"
    assert state.get_refresh_token() == "new-ref"
    assert state.get_user_scope() == "u-99"

    # include_auth=False skips header and refresh on 401
    auth_seen: list[dict[str, str]] = []
    r_noauth = api_client.api_request(
        "http://api",
        "post",
        "/auth/login",
        include_auth=False,
        session=SimpleNamespace(
            request=lambda _m, _u, headers, **_k: (
                auth_seen.append(headers),
                _FakeResponse(401),
            )[1]
        ),
    )
    assert r_noauth is not None and r_noauth.status_code == 401
    assert auth_seen == [{}]

    # 401 -> refresh fails -> clear_auth(expired=True) and toast
    fake_st.toast_calls.clear()
    r_exp = api_client.api_request(
        "http://api",
        "get",
        "/secret",
        session=SimpleNamespace(
            request=lambda *_a, **_k: _FakeResponse(401),
            post=lambda *_a, **_k: _FakeResponse(401),
        ),
    )
    assert r_exp is not None and r_exp.status_code == 401
    assert state.get_token() is None
    assert state.is_session_expired() is True
    assert "Session expired" in fake_st.toast_calls[-1][0]

    # refresh_access_token exception clears auth
    state.set_auth("t", "r")
    ok = api_client.refresh_access_token(
        "http://api",
        session=SimpleNamespace(post=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom"))),
    )
    assert ok is False and state.is_session_expired() is True


def test_api_client_cached_fetchers_and_invalidate(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = fake_st
    responses: dict[str, Any] = {
        "chats": _FakeResponse(200, [{"id": "c1"}]),
        "analysis": _FakeResponse(200, {"papers": []}),
        "models": _FakeResponse(200, {"allowed_models": ["m1", "m2"], "default_model": "m2"}),
    }

    def _request(_method: str, url: str, **_kw: Any) -> _FakeResponse:
        if url.endswith("/models"):
            return responses["models"]
        return responses["chats"] if url.endswith("/chats") else responses["analysis"]

    monkeypatch.setattr(api_client, "get_http_session", lambda: SimpleNamespace(request=_request))
    assert api_client.fetch_chats_cached("http://api", "u1", "tok1") == [{"id": "c1"}]
    assert api_client.fetch_analysis_cached("http://api", "u1", "tok1", "c1") == {"papers": []}
    assert api_client.fetch_models_cached("http://api") == {
        "allowed_models": ["m1", "m2"],
        "default_model": "m2",
    }

    api_client.fetch_chats_cached.clear()
    api_client.fetch_analysis_cached.clear()
    api_client.fetch_models_cached.clear()
    responses["chats"] = _FakeResponse(500)
    responses["analysis"] = _FakeResponse(404)
    responses["models"] = _FakeResponse(404)
    assert api_client.fetch_chats_cached("http://api", "u1", "tok1") is None
    assert api_client.fetch_analysis_cached("http://api", "u1", "tok1", "c1") is None
    assert api_client.fetch_models_cached("http://api") is None
    # None must NOT be cached: next valid response returns immediately without .clear()
    responses["models"] = _FakeResponse(200, {"allowed_models": ["m3"], "default_model": "m3"})
    assert api_client.fetch_models_cached("http://api") == {
        "allowed_models": ["m3"],
        "default_model": "m3",
    }

    api_client.fetch_models_cached.clear()
    responses["models"] = _FakeResponse(200, json_error=True)
    assert api_client.fetch_models_cached("http://api") is None
    api_client.fetch_models_cached.clear()
    responses["models"] = _FakeResponse(200, ["not-a-dict"])
    assert api_client.fetch_models_cached("http://api") is None

    api_client.fetch_chats_cached.clear()
    api_client.fetch_analysis_cached.clear()
    api_client.fetch_models_cached.clear()
    monkeypatch.setattr(
        api_client,
        "get_http_session",
        lambda: SimpleNamespace(
            request=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("offline"))
        ),
    )
    assert api_client.fetch_chats_cached("http://api", "u1", "tok1") is None
    assert api_client.fetch_analysis_cached("http://api", "u1", "tok1", "c1") is None
    assert api_client.fetch_models_cached("http://api") is None

    cleared: list[str] = []
    for mod, names in (
        (api_client, ("fetch_chats_cached", "fetch_analysis_cached", "fetch_models_cached")),
        (graph_ui, ("fetch_graph", "fetch_evolution", "fetch_persistent_gaps")),
        (page_viewer, ("fetch_page_png", "fetch_figure_png")),
    ):
        for name in names:
            orig = getattr(mod, name)
            monkeypatch.setattr(
                orig,
                "clear",
                lambda n=name: cleared.append(n),
            )

    api_client.invalidate_data_caches()
    assert set(cleared) == {
        "fetch_chats_cached",
        "fetch_analysis_cached",
        "fetch_models_cached",
        "fetch_graph",
        "fetch_evolution",
        "fetch_persistent_gaps",
        "fetch_page_png",
        "fetch_figure_png",
    }

    # Failures clearing graph/page viewer caches are logged and swallowed
    def _boom() -> None:
        raise RuntimeError("cache clear failed")

    monkeypatch.setattr(graph_ui.fetch_graph, "clear", _boom)
    monkeypatch.setattr(page_viewer.fetch_page_png, "clear", _boom)
    api_client.invalidate_data_caches()


# ══════════════════════════════════════════════════════════════════════════════
# 3. frontend/auth_ui.py
# ══════════════════════════════════════════════════════════════════════════════


def test_auth_ui_login_and_register_flows(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Login success
    fake_st.inputs = {"login_email": " alice@example.com ", "login_pass": "secretpass123"}
    fake_st.buttons = {"btn_login": True}
    monkeypatch.setattr(
        auth_ui,
        "api_request",
        lambda *_a, **_k: _FakeResponse(
            200,
            {
                "access_token": "tok-login",
                "refresh_token": "ref-login",
                "user": {"username": "alice", "id": "uid-1"},
            },
        ),
    )
    with pytest.raises(_RerunSignal):
        auth_ui.render_login_page("http://api")
    assert state.get_token() == "tok-login"
    assert state.get_refresh_token() == "ref-login"
    assert state.get_user() == "alice"
    assert state.get_user_scope() == "uid-1"

    # Login JSON error
    fake_st.error_calls.clear()
    monkeypatch.setattr(
        auth_ui,
        "api_request",
        lambda *_a, **_k: _FakeResponse(401, {"detail": "Bad password"}),
    )
    auth_ui.render_login_page("http://api")
    assert fake_st.error_calls == ["Bad password"]

    # Login non-JSON error fallback
    fake_st.error_calls.clear()
    monkeypatch.setattr(
        auth_ui,
        "api_request",
        lambda *_a, **_k: _FakeResponse(401, json_error=True),
    )
    auth_ui.render_login_page("http://api")
    assert "Invalid credentials" in fake_st.error_calls[0]

    # Login None response (connection failed)
    fake_st.error_calls.clear()
    monkeypatch.setattr(auth_ui, "api_request", lambda *_a, **_k: None)
    auth_ui.render_login_page("http://api")
    assert fake_st.error_calls == []

    # Register success
    fake_st.buttons = {"btn_reg": True}
    fake_st.inputs = {
        "reg_email": " bob@example.com ",
        "reg_user": " bob ",
        "reg_pass": "longpassword!",
    }
    monkeypatch.setattr(auth_ui, "api_request", lambda *_a, **_k: _FakeResponse(201, {}))
    auth_ui.render_login_page("http://api")
    assert any("Account created" in msg for msg in fake_st.success_calls)

    # Register JSON & non-JSON error
    fake_st.error_calls.clear()
    monkeypatch.setattr(
        auth_ui,
        "api_request",
        lambda *_a, **_k: _FakeResponse(400, {"detail": "Email already registered"}),
    )
    auth_ui.render_login_page("http://api")
    assert fake_st.error_calls == ["Email already registered"]

    fake_st.error_calls.clear()
    monkeypatch.setattr(
        auth_ui,
        "api_request",
        lambda *_a, **_k: _FakeResponse(400, json_error=True),
    )
    auth_ui.render_login_page("http://api")
    assert fake_st.error_calls == ["Registration failed."]


# ══════════════════════════════════════════════════════════════════════════════
# 4. frontend/sidebar_ui.py
# ══════════════════════════════════════════════════════════════════════════════


def test_sidebar_ui_actions_escape_filter_and_logout(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state.set_auth("tok", "ref", user="<script>evil()</script>", user_id="u1")
    state.set_llm_id("custom-ollama")
    state.get_chats().update(
        {
            "c1": {"title": None, "analyzed": False, "ready": False, "llm_id": "custom-ollama"},
            "c2": {
                "title": "A very long research chat title that exceeds thirty characters",
                "analyzed": True,
                "ready": True,
            },
            "c3": {"title": "Ready paper", "analyzed": False, "ready": True},
        }
    )
    state.set_current_chat_id("c1")

    settings_changes: list[tuple[str, str]] = []
    fake_st.on_change_trigger.add(state.SessionKeys.LLM_ID)
    api_calls: list[tuple[str, str]] = []

    res = sidebar_ui.render_sidebar(
        list(LLM_OPTIONS),
        lambda m, p, **_k: api_calls.append((m, p)),
        on_settings_change=lambda cid, llm: settings_changes.append((cid, llm)),
    )
    assert res is None
    assert settings_changes == [("c1", "custom-ollama")]
    rendered = "\n".join(txt for txt, _ in fake_st.markdown_calls)
    assert "&lt;script&gt;evil()&lt;/script&gt;" in rendered
    assert "<script>evil()</script>" not in rendered
    assert any("Untitled Chat" in lbl for lbl, _ in fake_st.button_calls)
    assert any("…" in lbl for lbl, _ in fake_st.button_calls)

    # Search filter keeps only matching chat
    fake_st.button_calls.clear()
    fake_st.inputs["sidebar_chat_filter"] = "ready"
    sidebar_ui.render_sidebar(list(LLM_OPTIONS), lambda *_a, **_k: None)
    chat_btns = [k for _, k in fake_st.button_calls if k and k.startswith("sel_")]
    assert chat_btns == ["sel_c3"]

    # New chat, select chat, delete chat
    fake_st.inputs.clear()
    fake_st.buttons = {"＋ New Chat": True}
    assert sidebar_ui.render_sidebar(list(LLM_OPTIONS), lambda *_a, **_k: None) == "__new__"

    fake_st.buttons = {"sel_c2": True}
    assert sidebar_ui.render_sidebar(list(LLM_OPTIONS), lambda *_a, **_k: None) == "__select__c2"

    fake_st.buttons = {"del_c3": True}
    assert sidebar_ui.render_sidebar(list(LLM_OPTIONS), lambda *_a, **_k: None) == "__delete__c3"

    # Logout calls api_fn, invalidates caches, clears auth, reruns
    invalidated = False
    monkeypatch.setattr(
        sidebar_ui,
        "invalidate_data_caches",
        lambda: nonlocal_mark(),
    )

    def nonlocal_mark() -> None:
        nonlocal invalidated
        invalidated = True

    fake_st.buttons = {"Sign Out": True}
    with pytest.raises(_RerunSignal):
        sidebar_ui.render_sidebar(
            list(LLM_OPTIONS),
            lambda m, p, **_k: api_calls.append((m, p)),
        )
    assert ("post", "/auth/logout") in api_calls
    assert invalidated is True
    assert state.get_token() is None


# ══════════════════════════════════════════════════════════════════════════════
# 5. frontend/analysis_ui.py
# ══════════════════════════════════════════════════════════════════════════════


def test_analysis_ui_helpers_and_fallback_graph(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert analysis_ui._normalize_ranking(["A", "", "B"]) == "1. A, 2. B"
    assert analysis_ui._normalize_ranking("  top  ") == "top"
    assert analysis_ui._normalize_ranking(123) == ""

    df = analysis_ui._safe_dataframe(["C1", "C2"], [["a"], ["x", "y", "z"], "not-a-row"])
    assert df.values.tolist() == [["a", ""], ["x", "y"]]

    # Empty papers exits silently
    analysis_ui.render_analysis({"papers": []})
    assert fake_st.markdown_calls == []

    # No edges -> info message
    analysis_ui._render_knowledge_graph([{"triples": []}])
    assert any("No knowledge graph" in m for m in fake_st.info_calls)

    # >60 edges caps at 60 and renders HTML
    many_triples = [{"subject": f"S{i}", "relation": "USES", "object": f"O{i}"} for i in range(70)]
    captured_edges: list[int] = []
    monkeypatch.setattr(
        analysis_ui,
        "build_interactive_graph_html",
        lambda _n, edges, _h, height="480px": (captured_edges.append(len(edges)), "<html/>")[1],
    )
    analysis_ui._render_knowledge_graph([{"triples": many_triples}])
    assert captured_edges == [60]
    assert len(fake_st.components.v1.html_calls) == 1

    # ImportError and generic Exception handling
    def _raise_import(*_a: Any, **_k: Any) -> str:
        raise ImportError("no pyvis")

    def _raise_runtime(*_a: Any, **_k: Any) -> str:
        raise RuntimeError("graph boom")

    monkeypatch.setattr(analysis_ui, "build_interactive_graph_html", _raise_import)
    analysis_ui._render_knowledge_graph([{"triples": many_triples[:1]}])
    assert any("pyvis" in w for w in fake_st.warning_calls)

    monkeypatch.setattr(analysis_ui, "build_interactive_graph_html", _raise_runtime)
    analysis_ui._render_knowledge_graph([{"triples": many_triples[:1]}])
    assert any("Unable to render knowledge graph." in e for e in fake_st.error_calls)
    assert all("graph boom" not in e for e in fake_st.error_calls)

    # Faithfulness formatter returns "N/A" for missing/bool/non-numeric/non-finite values
    assert analysis_ui._format_faithfulness(None) == "N/A"
    assert analysis_ui._format_faithfulness(True) == "N/A"
    assert analysis_ui._format_faithfulness("0.9") == "N/A"
    assert analysis_ui._format_faithfulness(float("nan")) == "N/A"
    assert analysis_ui._format_faithfulness(0.0) == "0%"
    assert analysis_ui._format_faithfulness(0.875) == "88%"


def test_analysis_ui_full_render_and_xss_escaping(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analysis = _sample_analysis()
    removed: list[tuple[str, str]] = []
    kg_calls: list[str] = []
    evo_calls: list[str] = []
    export_calls: int = 0
    page_btn_calls: list[int] = []

    monkeypatch.setattr(
        analysis_ui,
        "render_knowledge_graph_tab",
        lambda _u, _h, cid, _p: kg_calls.append(cid),
    )
    monkeypatch.setattr(
        analysis_ui,
        "render_gap_evolution_tab",
        lambda _u, _h, cid: evo_calls.append(cid),
    )
    monkeypatch.setattr(
        analysis_ui,
        "render_export_button",
        lambda _a, **_kw: nonlocal_inc(),
    )

    def nonlocal_inc() -> None:
        nonlocal export_calls
        export_calls += 1

    monkeypatch.setattr(
        analysis_ui,
        "fetch_figure_png",
        lambda *_a, **_k: b"\x89PNGfig",
    )
    monkeypatch.setattr(
        analysis_ui,
        "render_view_page_button",
        lambda _u, _h, _cid, _pid, pg, **_k: page_btn_calls.append(pg),
    )
    fake_st.buttons["rm_paper_c1_p1"] = True

    analysis_ui.render_analysis(
        analysis,
        backend_url="http://api",
        headers={"Authorization": "Bearer t"},
        chat_id="c1",
        on_remove_paper=lambda cid, pid: removed.append((cid, pid)),
    )

    assert kg_calls == ["c1"]
    assert evo_calls == ["c1"]
    assert removed == [("c1", "p1")]
    assert export_calls == 1
    assert page_btn_calls == [2]
    assert fake_st.image_calls == [(b"\x89PNGfig", "Page 3")]
    assert len(fake_st.dataframe_calls) == 1
    assert fake_st.dataframe_calls[0].values.tolist() == [
        ["BERT", "0.88", ""],
        ["RoBERTa", "0.91", "best"],
    ]

    html_dump = "\n".join(txt for txt, unsafe in fake_st.markdown_calls if unsafe)
    assert "<script>alert(1)</script>" not in html_dump
    assert "<script>XSS</script>" not in html_dump
    assert "<img src=x onerror=alert(1)>" not in html_dump
    assert "&lt;script&gt;XSS&lt;/script&gt;" in html_dump
    assert "⚠ Unsupported" in html_dump
    assert "⚠ numeric_&lt;script&gt;" in html_dump
    assert "In this chat" in html_dump
    assert "DOI: 10.1000/ref1" in html_dump
    assert "arXiv:2301.00001" in html_dump

    # Without backend_url uses fallback graph + evolution info + refined_summary + empty gaps
    fake_st.info_calls.clear()
    fake_st.metric_calls.clear()
    monkeypatch.setattr(analysis_ui, "_render_knowledge_graph", lambda papers: None)
    analysis_ui.render_analysis(
        {
            "papers": [
                {
                    "paper_id": "p2",
                    "filename": "plain.pdf",
                    "faithfulness_score": None,
                    "refined_summary": "Fallback text only.",
                    "research_gaps": [],
                    "entities": {},
                }
            ]
        }
    )
    assert any("Connect to the backend API" in m for m in fake_st.info_calls)
    assert any("No research gaps detected." in m for m in fake_st.info_calls)
    assert any("Fallback text only." in txt for txt, _ in fake_st.markdown_calls)
    assert ("Faithfulness", "N/A", None, "normal") in fake_st.metric_calls
    assert any("Faithfulness N/A" in txt for txt, unsafe in fake_st.markdown_calls if unsafe)
    assert all("Faithfulness 100%" not in txt for txt, unsafe in fake_st.markdown_calls if unsafe)


# ══════════════════════════════════════════════════════════════════════════════
# 6. frontend/graph_ui.py
# ══════════════════════════════════════════════════════════════════════════════


def test_graph_ui_fetchers_filters_and_pyvis_xss(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = fake_st
    assert graph_ui._extract_error(_FakeResponse(500, {"detail": "neo4j down"})) == "neo4j down"
    assert graph_ui._extract_error(_FakeResponse(502, json_error=True)) == "HTTP 502"

    nodes = [
        {"id": "1", "name": "BERT", "type": "Model", "paper_id": "p1"},
        {"id": "2", "name": "SciFact", "type": "Dataset", "paper_id": "p1"},
        {"id": "3", "name": "Other", "type": "Task", "paper_id": "p2"},
    ]
    edges = [
        {"source": "1", "target": "2", "relation": "EVALUATED_ON", "confidence": 0.9},
        {"source": "1", "target": "2", "relation": "USES", "confidence": None},
        {"source": "1", "target": "3", "relation": "APPLIED_TO", "confidence": 0.3},
    ]
    kn, ke = graph_ui.filter_graph_elements(
        nodes,
        edges,
        node_types={"Model", "Dataset"},
        relations={"EVALUATED_ON"},
        paper_id="p1",
        min_confidence=0.5,
    )
    assert [n["id"] for n in kn] == ["1", "2"]
    assert len(ke) == 1
    assert graph_ui.compute_highlight_set(nodes, edges, "") == set()
    assert graph_ui.compute_highlight_set(nodes, edges, "nope") == set()
    assert graph_ui.compute_highlight_set(nodes, edges, "scifact") == {"1", "2"}

    # Fetchers happy + HTTP error + exception
    seen_params: list[dict[str, Any]] = []

    def _get_ok(_url: str, params: dict[str, Any] | None = None, **_kw: Any) -> _FakeResponse:
        seen_params.append(params or {})
        return _FakeResponse(200, {"nodes": nodes, "edges": edges})

    monkeypatch.setattr(graph_ui, "get_http_session", lambda: SimpleNamespace(get=_get_ok))
    g, err = graph_ui.fetch_graph(
        "http://api",
        "u1",
        {"Authorization": "Bearer t"},
        "c1",
        paper_id="p1",
        min_confidence=0.4,
        limit=100,
        include_citations=False,
    )
    assert err is None and g is not None
    assert seen_params[0]["paper_id"] == "p1"
    assert seen_params[0]["min_confidence"] == 0.4
    assert seen_params[0]["include_citations"] == "false"

    evo, err = graph_ui.fetch_evolution("http://api", "u1", {}, "c1")
    assert err is None and evo is not None
    pg, err = graph_ui.fetch_persistent_gaps("http://api", "u1", {}, "c1", min_appearances=3)
    assert err is None and pg is not None

    _clear_all_frontend_caches()
    monkeypatch.setattr(
        graph_ui,
        "get_http_session",
        lambda: SimpleNamespace(get=lambda *_a, **_k: _FakeResponse(503, {"detail": "down"})),
    )
    assert graph_ui.fetch_graph("http://api", "u1", {}, "c1") == (None, "down")
    assert graph_ui.fetch_evolution("http://api", "u1", {}, "c1") == (None, "down")
    assert graph_ui.fetch_persistent_gaps("http://api", "u1", {}, "c1") == (None, "down")

    _clear_all_frontend_caches()
    monkeypatch.setattr(
        graph_ui,
        "get_http_session",
        lambda: SimpleNamespace(
            get=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("timeout"))
        ),
    )
    assert graph_ui.fetch_graph("http://api", "u1", {}, "c1") == (None, "timeout")
    assert graph_ui.fetch_evolution("http://api", "u1", {}, "c1") == (None, "timeout")
    assert graph_ui.fetch_persistent_gaps("http://api", "u1", {}, "c1") == (None, "timeout")

    # Real PyVis |tojson escaping + no double-escaping + popup.innerHTML neutralized
    html_out = graph_ui.build_interactive_graph_html(
        (
            ("p1", "Paper <script>alert(1)</script>", "Paper", "file<x>.pdf"),
            ("m1", "A & Bob's", "Model", "", "bert, <script>alert(2)</script>"),
            ("m2", "href <img src=x onerror=alert(1)>", "Entity", ""),
        ),
        (
            ("p1", "m1", "CONTAINS_MODEL", 0.9, 0.85),
            ("m1", "m2", "RELATED_TO", 0.5, None),
        ),
        ("p1", "m1"),
    )
    assert "<script>alert(1)</script>" not in html_out
    assert "<script>alert(2)</script>" not in html_out
    assert "<img src=x onerror=alert(1)>" not in html_out
    assert r"\u003cscript\u003ealert(1)\u003c/script\u003e" in html_out
    assert r"A \u0026 Bob\u0027s" in html_out
    data_lines = [
        line
        for line in html_out.splitlines()
        if line.lstrip().startswith(("nodes = new vis.DataSet", "edges = new vis.DataSet"))
    ]
    assert len(data_lines) == 2
    assert all("&amp;" not in line and "&#x27;" not in line for line in data_lines)
    assert "popup.innerHTML" not in html_out
    assert "popup.textContent = nodeData[0].title;" in html_out
    assert "Aliases: bert, " in html_out
    assert "faith 0.85" in html_out


def test_graph_ui_render_tabs_and_plotly_charts(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    papers = [{"paper_id": "p1", "filename": "alpha.pdf"}]
    sample_graph = {
        "nodes": [
            {"id": "1", "name": "BERT", "type": "Model", "paper_id": "p1", "filename": "alpha.pdf"},
            {"id": "2", "name": "SciFact", "type": "Dataset", "paper_id": "p1"},
        ],
        "edges": [
            {
                "source": "1",
                "target": "2",
                "relation": "EVALUATED_ON",
                "confidence": 0.9,
                "faithfulness_score": 0.8,
            }
        ],
        "total_nodes": 500,
        "total_edges": 600,
        "truncated": True,
    }

    # Graph tab error
    monkeypatch.setattr(graph_ui, "fetch_graph", lambda *_a, **_k: (None, "neo4j offline"))
    graph_ui.render_knowledge_graph_tab("http://api", {}, "c1", papers)
    assert any("neo4j offline" in w for w in fake_st.warning_calls)

    # Graph tab empty nodes
    monkeypatch.setattr(
        graph_ui, "fetch_graph", lambda *_a, **_k: ({"nodes": [], "edges": []}, None)
    )
    graph_ui.render_knowledge_graph_tab("http://api", {}, "c1", papers)
    assert any("No knowledge graph nodes" in i for i in fake_st.info_calls)

    # Graph tab full render + unmatched search + Show more rerun
    monkeypatch.setattr(graph_ui, "fetch_graph", lambda *_a, **_k: (sample_graph, None))
    fake_st.inputs["kg_search_c1"] = "zzz_missing"
    fake_st.buttons["kg_more_c1"] = True
    with pytest.raises(_RerunSignal):
        graph_ui.render_knowledge_graph_tab("http://api", {}, "c1", papers)
    assert fake_st.session_state["_kg_limit_c1"] == 600
    assert any("No nodes matched" in c for c in fake_st.caption_calls)
    assert len(fake_st.components.v1.html_calls) == 1

    # Filter removes all nodes
    fake_st.inputs["kg_types_c1"] = ["Nonexistent"]
    fake_st.buttons.clear()
    fake_st.info_calls.clear()
    graph_ui.render_knowledge_graph_tab("http://api", {}, "c1", papers)
    assert any("No nodes match the current filters" in i for i in fake_st.info_calls)

    # PyVis ImportError in graph tab
    fake_st.inputs.clear()
    fake_st.warning_calls.clear()
    monkeypatch.setattr(
        graph_ui,
        "build_interactive_graph_html",
        lambda *_a, **_k: (_ for _ in ()).throw(ImportError("no pyvis")),
    )
    graph_ui.render_knowledge_graph_tab("http://api", {}, "c1", papers)
    assert any("pyvis" in w for w in fake_st.warning_calls)

    # Evolution charts & tab
    curve = [
        {
            "order": 1,
            "paper_label": "Alpha",
            "nodes": 5,
            "edges": 4,
            "gaps_opened": 2,
            "gaps_closed": 0,
            "velocity": 0.0,
        },
        {"order": 2, "nodes": 9, "edges": 8, "gaps_opened": 1, "gaps_closed": 1, "velocity": 0.5},
    ]
    assert isinstance(graph_ui.build_growth_figure(curve), go.Figure)
    assert isinstance(graph_ui.build_gaps_delta_figure(curve), go.Figure)
    assert isinstance(graph_ui.build_velocity_figure(curve), go.Figure)

    monkeypatch.setattr(graph_ui, "fetch_evolution", lambda *_a, **_k: (None, "evo error"))
    graph_ui.render_gap_evolution_tab("http://api", {}, "c1")
    assert any("evo error" in w for w in fake_st.warning_calls)

    monkeypatch.setattr(graph_ui, "fetch_evolution", lambda *_a, **_k: ({"curve": []}, None))
    graph_ui.render_gap_evolution_tab("http://api", {}, "c1")
    assert any("No graph evolution snapshots" in i for i in fake_st.info_calls)

    monkeypatch.setattr(
        graph_ui,
        "fetch_evolution",
        lambda *_a, **_k: (
            {
                "curve": curve,
                "velocity_stats": {
                    "avg_velocity": 0.25,
                    "peak_velocity": 0.5,
                    "trend": "improving",
                    "net_gap_change": -2,
                },
            },
            None,
        ),
    )
    monkeypatch.setattr(
        graph_ui,
        "fetch_persistent_gaps",
        lambda *_a, **_k: (
            {
                "gaps": [
                    {
                        "gap": "No benchmark",
                        "persistence": "2/2",
                        "evidence_score": 0.8123,
                        "novelty_score": 7.8,
                        "supporting_papers": ["Alpha", "Beta"],
                    },
                    {"gap": "No scores", "appearances": 2},
                ]
            },
            None,
        ),
    )
    graph_ui.render_gap_evolution_tab("http://api", {}, "c1")
    assert len(fake_st.plotly_calls) == 3
    assert len(fake_st.metric_calls) == 4
    assert len(fake_st.dataframe_calls) == 1
    assert fake_st.dataframe_calls[0].iloc[1]["Evidence Score"] == "—"

    monkeypatch.setattr(graph_ui, "fetch_persistent_gaps", lambda *_a, **_k: (None, "pg fail"))
    graph_ui.render_gap_evolution_tab("http://api", {}, "c1")
    assert any("pg fail" in w for w in fake_st.warning_calls)

    monkeypatch.setattr(graph_ui, "fetch_persistent_gaps", lambda *_a, **_k: ({"gaps": []}, None))
    graph_ui.render_gap_evolution_tab("http://api", {}, "c1")
    assert any("No gaps persisted" in i for i in fake_st.info_calls)


# ══════════════════════════════════════════════════════════════════════════════
# 7. frontend/export_ui.py
# ══════════════════════════════════════════════════════════════════════════════


def test_export_ui_server_backed_buttons_and_bib_import(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    analysis = _sample_analysis()
    fake_st.session_state["current_chat_id"] = "c1"

    # Without backend_url, prompts to connect instead of building ZIPs locally
    export_ui.render_export_button(analysis)
    assert any("PaperLoom API" in c for c in fake_st.caption_calls)

    # With backend_url, button click fetches server export lazily and caches bytes
    calls: list[tuple[str, str]] = []

    def _fake_api(backend_url: str, method: str, path: str, **_kw: Any) -> _FakeResponse:
        _ = backend_url
        calls.append((method, path))
        if path.endswith("/bibliography/import"):
            return _FakeResponse(200, {"count": 1, "items": [{"title": "External Paper"}]})
        fmt = path.rsplit("/", 1)[-1]
        return SimpleNamespace(
            status_code=200,
            content=f"bytes-{fmt}".encode(),
            headers={"content-disposition": f'attachment; filename="out_{fmt}.bin"'},
        )

    monkeypatch.setattr(export_ui, "api_request", _fake_api)
    fake_st.buttons["prep_exp_c1_zip"] = True
    fake_st.inputs["bib_up_c1"] = _FakeUploadFile(
        "refs.bib", b"@article{smith2021, title={External Paper}}"
    )
    fake_st.buttons["parse_bib_c1"] = True

    export_ui.render_export_button(analysis, backend_url="http://api", chat_id="c1")
    assert ("GET", "/chats/c1/export/zip") in calls
    assert ("POST", "/chats/c1/bibliography/import") in calls
    assert len(fake_st.download_calls) == 1
    assert fake_st.session_state["bib_seeded_c1"] == [{"title": "External Paper"}]
    assert any("Imported 1 reference(s) from refs.bib" in s for s in fake_st.success_calls)


# ══════════════════════════════════════════════════════════════════════════════
# 8. frontend/page_viewer.py
# ══════════════════════════════════════════════════════════════════════════════


def test_page_viewer_fetchers_and_button_toggle(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert page_viewer.fetch_page_png("http://api", "u1", {}, "", "p1", 1) is None
    assert page_viewer.fetch_page_png("http://api", "u1", {}, "c1", "p1", 0) is None
    assert page_viewer.fetch_figure_png("http://api", "u1", {}, "c1", "", "f1") is None

    seen_params: list[dict[str, Any]] = []

    def _get(url: str, params: dict[str, Any] | None = None, **_kw: Any) -> _FakeResponse:
        seen_params.append(params or {})
        if url.endswith(".png"):
            return _FakeResponse(200, content=b"\x89PNGDATA")
        return _FakeResponse(404)

    monkeypatch.setattr(page_viewer, "get_http_session", lambda: SimpleNamespace(get=_get))
    long_hl = "x" * 500
    assert (
        page_viewer.fetch_page_png("http://api", "u1", {}, "c1", "p1", 2, long_hl) == b"\x89PNGDATA"
    )
    assert len(seen_params[0]["highlight"]) == 300
    assert (
        page_viewer.fetch_figure_png("http://api", "u1", {}, "c1", "p1", "fig1") == b"\x89PNGDATA"
    )

    _clear_all_frontend_caches()
    monkeypatch.setattr(
        page_viewer,
        "get_http_session",
        lambda: SimpleNamespace(get=lambda *_a, **_k: _FakeResponse(404, content=b"")),
    )
    assert page_viewer.fetch_page_png("http://api", "u1", {}, "c1", "p1", 2) is None
    assert page_viewer.fetch_figure_png("http://api", "u1", {}, "c1", "p1", "fig1") is None

    _clear_all_frontend_caches()
    monkeypatch.setattr(
        page_viewer,
        "get_http_session",
        lambda: SimpleNamespace(
            get=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("net down"))
        ),
    )
    assert page_viewer.fetch_page_png("http://api", "u1", {}, "c1", "p1", 2) is None
    assert page_viewer.fetch_figure_png("http://api", "u1", {}, "c1", "p1", "fig1") is None

    # No-op when required identifiers missing
    page_viewer.render_view_page_button("http://api", {}, "", "p1", 1, key="k0")
    assert fake_st.button_calls == []

    # Toggle on -> image shown
    fake_st.buttons["btn_k1"] = True
    monkeypatch.setattr(page_viewer, "fetch_page_png", lambda *_a, **_k: b"\x89PNG")
    page_viewer.render_view_page_button("http://api", {}, "c1", "p1", 3, key="k1")
    assert fake_st.session_state["_show_page_k1"] is True
    assert fake_st.image_calls == [(b"\x89PNG", "Page 3")]

    # Toggle already on with unavailable PNG -> caption shown
    fake_st.buttons["btn_k1"] = False
    monkeypatch.setattr(page_viewer, "fetch_page_png", lambda *_a, **_k: None)
    page_viewer.render_view_page_button("http://api", {}, "c1", "p1", 3, key="k1")
    assert any("Page preview unavailable" in c for c in fake_st.caption_calls)


# ══════════════════════════════════════════════════════════════════════════════
# 9. frontend/app.py
# ══════════════════════════════════════════════════════════════════════════════


def test_app_sse_parser_and_stream_consumer(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_lines: list[str | bytes] = [
        b": keep-alive comment\r\n",
        b"\r\n",
        b"event: note\r\n",
        b"data: line 1\r\n",
        b"data: line 2\r\n",
        b"\r\n",
        b"data: \xffbadutf8\r\n",
        b"\r\n",
        "data: trailing-no-blank-line",
    ]
    events = list(fe_app.parse_sse_lines(raw_lines))
    assert events == [
        ("note", "line 1\nline 2"),
        ("message", "\ufffdbadutf8"),
        ("message", "trailing-no-blank-line"),
    ]

    # _read_sse_stream with deltas, unknown events ignored, malformed sources, valid sources, [DONE]
    ph = fake_st.empty()
    resp_ok = _FakeResponse(
        200,
        lines=[
            "event: debug",
            'data: {"delta": "IGNORED"}',
            "",
            'data: {"delta": "Hi "}',
            "",
            "data: plain",
            "",
            "event: sources",
            "data: {not-json",
            "",
            "event: sources",
            'data: {"sources": [{"index": 1, "paper_id": "p1", "page": 2}], "answer": "Final", "query_type": "comparative"}',
            "",
            "data: [DONE]",
            "",
        ],
    )
    ans, srcs, qtype, is_err = fe_app._read_sse_stream(resp_ok, ph)
    assert ans == "Final"
    assert srcs == [{"index": 1, "paper_id": "p1", "page": 2}]
    assert qtype == "comparative"
    assert is_err is False
    assert "_last_qtype" not in fake_st.session_state
    assert all("IGNORED" not in txt for txt, _ in ph.markdown_calls)
    assert all(unsafe is False for _, unsafe in ph.markdown_calls)

    # _read_sse_stream error events (JSON dict, null detail, non-dict JSON, raw text)
    for err_data, expected in (
        ('{"detail": "LLM failed"}', "LLM failed"),
        ('{"detail": null}', "Stream error."),
        ('{"detail": ""}', "Stream error."),
        ("null", "Stream error."),
        ("[1, 2]", "Stream error."),
        ('"plain string"', "Stream error."),
        ("raw boom", "Stream error."),
    ):
        err_msg, err_srcs, err_qt, err_flag = fe_app._read_sse_stream(
            _FakeResponse(200, lines=["event: error", f"data: {err_data}", ""]),
            ph,
        )
        assert (err_msg, err_srcs, err_qt, err_flag) == (expected, [], "", True)

    # _resolve_llm_options dynamic model list + fallback
    monkeypatch.setattr(fe_app, "fetch_models_cached", lambda _b: None)
    assert fe_app._resolve_llm_options() == list(fe_app.DEFAULT_LLM_OPTIONS)
    monkeypatch.setattr(
        fe_app,
        "fetch_models_cached",
        lambda _b: {"allowed_models": ["m1", "m2", "m1"], "default_model": "m2"},
    )
    assert fe_app._resolve_llm_options() == ["m2", "m1"]
    monkeypatch.setattr(
        fe_app,
        "fetch_models_cached",
        lambda _b: {"allowed_models": [], "default_model": ""},
    )
    assert fe_app._resolve_llm_options() == list(fe_app.DEFAULT_LLM_OPTIONS)

    # api_client.open_authed_stream + _stream_answer: 401 -> refresh -> retry succeeds
    state.set_auth("t1", "r1")
    stream_calls = 0

    def _stream_ctx(*_a: Any, **_k: Any):
        nonlocal stream_calls
        stream_calls += 1
        resp = (
            _FakeResponse(401)
            if stream_calls == 1
            else _FakeResponse(200, lines=['data: {"delta": "OK"}', "", "data: [DONE]", ""])
        )

        class _Ctx:
            def __enter__(self) -> _FakeResponse:
                return resp

            def __exit__(self, *_args: Any) -> bool:
                return False

        return _Ctx()

    monkeypatch.setattr(api_client, "get_http_session", lambda: SimpleNamespace(stream=_stream_ctx))
    monkeypatch.setattr(api_client, "refresh_access_token", lambda _b, session=None: True)
    ans, srcs, qtype, is_err = fe_app._stream_answer("c1", "hi", "qwen3.5:4b")
    assert (ans, srcs, qtype, is_err) == ("OK", [], "", False) and stream_calls == 2

    # _stream_answer: 200 direct stream
    def _direct_stream(*_a: Any, **_k: Any):
        resp = _FakeResponse(200, lines=['data: {"delta": "Direct"}', "", "data: [DONE]", ""])

        class _Ctx:
            def __enter__(self) -> _FakeResponse:
                return resp

            def __exit__(self, *_args: Any) -> bool:
                return False

        return _Ctx()

    monkeypatch.setattr(
        api_client,
        "get_http_session",
        lambda: SimpleNamespace(stream=_direct_stream),
    )
    ans_d, _srcs_d, _qt_d, err_d = fe_app._stream_answer("c1", "hi", "qwen3.5:4b")
    assert ans_d == "Direct" and err_d is False

    # _stream_answer: SSE event: error shows st.error and returns is_error=True (no fallback)
    def _err_event_stream(*_a: Any, **_k: Any):
        resp = _FakeResponse(200, lines=["event: error", 'data: {"detail": "Model OOM"}', ""])

        class _Ctx:
            def __enter__(self) -> _FakeResponse:
                return resp

            def __exit__(self, *_args: Any) -> bool:
                return False

        return _Ctx()

    fake_st.error_calls.clear()
    monkeypatch.setattr(
        api_client, "get_http_session", lambda: SimpleNamespace(stream=_err_event_stream)
    )
    ans_se, srcs_se, qt_se, is_err_se = fe_app._stream_answer("c1", "hi", "qwen3.5:4b")
    assert (ans_se, srcs_se, qt_se, is_err_se) == ("Model OOM", [], "", True)
    assert fake_st.error_calls[-1] == "Model OOM"
    assert fake_st.placeholders[-1].cleared is True

    # _stream_answer: HTTP 401 (refresh failed) and 429 do NOT fall back to /message
    monkeypatch.setattr(
        fe_app,
        "_api",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not fall back")),
    )
    monkeypatch.setattr(api_client, "refresh_access_token", lambda _b, session=None: False)
    for status_code, body, expected_msg in (
        (401, {"detail": "Token invalid"}, "Token invalid"),
        (429, {"detail": "Too many requests"}, "Too many requests"),
    ):

        def _status_stream(*_a: Any, sc: int = status_code, bd: dict[str, Any] = body, **_k: Any):
            class _Ctx:
                def __enter__(self) -> _FakeResponse:
                    return _FakeResponse(sc, bd)

                def __exit__(self, *_args: Any) -> bool:
                    return False

            return _Ctx()

        monkeypatch.setattr(
            api_client, "get_http_session", lambda fn=_status_stream: SimpleNamespace(stream=fn)
        )
        msg_s, srcs_s, qt_s, is_err_s = fe_app._stream_answer("c1", "hi", "qwen3.5:4b")
        assert (msg_s, srcs_s, qt_s, is_err_s) == (expected_msg, [], "", True)

    # _stream_answer: non-200 (500) falls back to /message (200)
    def _stream_500(*_a: Any, **_k: Any):
        class _Ctx:
            def __enter__(self) -> _FakeResponse:
                return _FakeResponse(500)

            def __exit__(self, *_args: Any) -> bool:
                return False

        return _Ctx()

    monkeypatch.setattr(
        api_client,
        "get_http_session",
        lambda: SimpleNamespace(stream=_stream_500),
    )
    monkeypatch.setattr(
        fe_app,
        "_api",
        lambda *_a, **_k: _FakeResponse(
            200,
            {"answer": "Fallback answer", "sources": [{"index": 1}], "query_type": "factual"},
        ),
    )
    ans_fb, srcs_fb, qt_fb, err_fb = fe_app._stream_answer("c1", "hi", "qwen3.5:4b")
    assert (ans_fb, srcs_fb, qt_fb, err_fb) == ("Fallback answer", [{"index": 1}], "factual", False)

    # _stream_answer: fallback also fails -> is_error=True + st.error
    fake_st.error_calls.clear()
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: None)
    ans_fail, srcs_fail, qt_fail, err_fail = fe_app._stream_answer("c1", "hi", "qwen3.5:4b")
    assert (ans_fail, srcs_fail, qt_fail, err_fail) == (
        "Failed to get a response from the server.",
        [],
        "",
        True,
    )
    assert fake_st.error_calls[-1] == "Failed to get a response from the server."


def test_app_chat_helpers_and_status_fragments(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # _api wrapper delegates to api_request
    api_req_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        fe_app,
        "api_request",
        lambda _b, m, p, show_error=True, **_k: (
            api_req_calls.append((m, p)),
            _FakeResponse(200, {}),
        )[1],
    )
    fe_app._api("get", "/health")
    assert api_req_calls == [("get", "/health")]

    # _fetch_analysis (tested cleanly before any local monkeypatch of _fetch_analysis)
    state.clear_auth()
    assert fe_app._fetch_analysis("c1") is None
    state.set_auth("tok", "ref", user="u1")
    cleared_flag = False

    def _set_cleared() -> None:
        nonlocal cleared_flag
        cleared_flag = True

    def _fake_cached(*_a: Any) -> dict[str, bool]:
        return {"ok": True}

    _fake_cached.clear = _set_cleared  # type: ignore[attr-defined]
    monkeypatch.setattr(fe_app, "fetch_analysis_cached", _fake_cached)
    assert fe_app._fetch_analysis("c1", force_refresh=True) == {"ok": True}
    assert cleared_flag is True
    state.clear_auth()

    assert fe_app._stage_badge("succeeded") == "✅"
    assert fe_app._stage_badge("skipped") == "⏭️"
    assert fe_app._stage_badge("running") == "⏳"
    assert fe_app._stage_badge("failed") == "❌"
    assert fe_app._stage_badge("cancelled") == "🛑"
    assert fe_app._stage_badge("weird") == "○"

    # _apply_inline_statuses
    chat_obj: dict[str, Any] = {}
    fe_app._apply_inline_statuses(
        "c1", chat_obj, {"ingest_status": "succeeded", "analysis_status": "succeeded"}
    )
    assert chat_obj == {"ready": True, "analyzed": True}
    fe_app._apply_inline_statuses(
        "c2", {}, {"ingest_status": "queued", "analysis_status": "running"}
    )
    assert state.get_poll_ingest_chat_id() == "c2"
    assert state.get_poll_analysis_chat_id() == "c2"
    c3: dict[str, Any] = {}
    fe_app._apply_inline_statuses("c3", c3, {"analysis_status": "cancelled"})
    assert c3["ready"] is True

    # _sync_chat_status branches
    already = {"ready": True, "analyzed": True}
    monkeypatch.setattr(
        fe_app, "_api", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should skip"))
    )
    fe_app._sync_chat_status("c1", already)

    c_comp = {"ready": False, "analyzed": False}
    monkeypatch.setattr(
        fe_app, "_api", lambda *_a, **_k: _FakeResponse(200, {"status": "complete"})
    )
    fe_app._sync_chat_status("c1", c_comp)
    assert c_comp["ready"] is True and c_comp["analyzed"] is True

    c_run = {"ready": False, "analyzed": False}
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: _FakeResponse(200, {"status": "running"}))
    fe_app._sync_chat_status("c1", c_run)
    assert c_run["ready"] is True and state.get_poll_analysis_chat_id() == "c1"

    c_fail = {"ready": False, "analyzed": False}
    monkeypatch.setattr(
        fe_app,
        "_api",
        lambda *_a, **_k: _FakeResponse(200, {"status": "failed", "error": "OOM"}),
    )
    fe_app._sync_chat_status("c1", c_fail)
    assert c_fail["ready"] is True and c_fail["analysis_error"] == "OOM"

    c_ing = {"ready": False, "analyzed": False}
    monkeypatch.setattr(
        fe_app,
        "_api",
        lambda _m, path, **_k: (
            _FakeResponse(200, {"status": "not_started"})
            if path.endswith("analysis-status")
            else _FakeResponse(200, {"status": "ready"})
        ),
    )
    fe_app._sync_chat_status("c1", c_ing)
    assert c_ing["ready"] is True

    c_proc = {"ready": False, "analyzed": False}
    monkeypatch.setattr(
        fe_app,
        "_api",
        lambda _m, path, **_k: (
            _FakeResponse(200, {"status": "not_started"})
            if path.endswith("analysis-status")
            else _FakeResponse(200, {"status": "processing"})
        ),
    )
    fe_app._sync_chat_status("c_p", c_proc)
    assert state.get_poll_ingest_chat_id() == "c_p"

    # _load_chats
    fe_app._load_chats()  # no token -> no-op
    state.set_auth("tok", "ref", user="u1")
    monkeypatch.setattr(fe_app, "fetch_chats_cached", lambda *_a: None)
    fe_app._load_chats()
    assert state.get_chats_loaded() is False

    state.get_chats()["c1"] = {"title": "Old", "messages": [], "ready": False, "analyzed": False}
    monkeypatch.setattr(
        fe_app,
        "fetch_chats_cached",
        lambda *_a: [
            {"id": "c1", "title": "Updated", "llm_id": "m2", "ingest_status": "succeeded"},
            {"id": "c2", "title": None, "llm_id": "m1"},
        ],
    )
    fe_app._load_chats()
    assert state.get_chats_loaded() is True
    assert state.get_chats()["c1"]["title"] == "Updated"
    assert state.get_chats()["c2"]["title"] == "New Chat"

    # _new_chat, _delete_chat, _switch_chat, _update_chat_settings, _remove_paper
    monkeypatch.setattr(
        fe_app,
        "_api",
        lambda *_a, **_k: _FakeResponse(201, {"id": "c_new", "title": "New Chat", "llm_id": "m1"}),
    )
    with pytest.raises(_RerunSignal):
        fe_app._new_chat()
    assert state.get_current_chat_id() == "c_new"

    monkeypatch.setattr(
        fe_app, "_api", lambda *_a, **_k: _FakeResponse(200, [{"role": "user", "content": "hi"}])
    )
    monkeypatch.setattr(fe_app, "_sync_chat_status", lambda *_a: None)
    with pytest.raises(_RerunSignal):
        fe_app._switch_chat("c_new")
    assert state.get_chats()["c_new"]["messages"] == [{"role": "user", "content": "hi"}]

    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: _FakeResponse(200, {"llm_id": "m3"}))
    fe_app._update_chat_settings("c_new", "m3")
    assert state.get_chats()["c_new"]["llm_id"] == "m3"

    state.get_analysis_cache()["c_new"] = {"papers": [{"paper_id": "p1"}]}
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: _FakeResponse(200, {}))
    monkeypatch.setattr(
        fe_app, "_fetch_analysis", lambda *_a, **_k: {"papers": [{"paper_id": "p2"}]}
    )
    with pytest.raises(_RerunSignal):
        fe_app._remove_paper("c_new", "p1")
    assert state.get_analysis_cache()["c_new"]["papers"][0]["paper_id"] == "p2"

    state.get_chats()["c_new"]["analyzed"] = True
    monkeypatch.setattr(fe_app, "_fetch_analysis", lambda *_a, **_k: {"papers": []})
    with pytest.raises(_RerunSignal):
        fe_app._remove_paper("c_new", "p2")
    assert state.get_chats()["c_new"]["analyzed"] is False

    state.set_poll_analysis_chat_id("c_new")
    state.set_poll_ingest_chat_id("c_new")
    with pytest.raises(_RerunSignal):
        fe_app._delete_chat("c_new")
    assert state.get_current_chat_id() is None
    assert state.get_poll_analysis_chat_id() is None
    assert state.get_poll_ingest_chat_id() is None

    # _upload outcomes
    f_obj = _FakeUploadFile("paper.pdf", b"%PDF-1.4")
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: None)
    assert fe_app._upload("c1", f_obj) == ("error", "Connection failed.")
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: _FakeResponse(202, {}))
    assert fe_app._upload("c1", f_obj) == ("ok", "")
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: _FakeResponse(409, {"detail": "dup"}))
    assert fe_app._upload("c1", f_obj) == ("duplicate", "dup")
    monkeypatch.setattr(
        fe_app, "_api", lambda *_a, **_k: _FakeResponse(400, json_error=True, text="bad")
    )
    assert fe_app._upload("c1", f_obj) == ("error", "bad")

    # _start_analysis & _cancel_analysis
    state.get_chats()["c1"]["analysis_error"] = "old"
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: _FakeResponse(200, {}))
    assert fe_app._start_analysis("c1") is True
    assert state.get_poll_analysis_chat_id() == "c1"
    assert "analysis_error" not in state.get_chats()["c1"]

    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: _FakeResponse(400, {"detail": "busy"}))
    assert fe_app._start_analysis("c1") is False
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: _FakeResponse(500, json_error=True))
    assert fe_app._start_analysis("c1") is False

    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: _FakeResponse(200, {}))
    fe_app._cancel_analysis("c1")
    assert any("Cancellation requested" in m for m in fake_st.info_calls)


def test_app_ingest_and_analysis_status_fragments(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state.set_auth("tok", "ref")
    state.get_chats()["c1"] = {"title": "Chat", "ready": False, "analyzed": False, "messages": []}

    # _ingest_status_fragment
    ing_fn = fe_app._ingest_status_fragment.__wrapped__
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: None)
    ing_fn("c1")
    assert any("Checking PDF processing" in c for c in fake_st.caption_calls)

    monkeypatch.setattr(
        fe_app, "_api", lambda *_a, **_k: _FakeResponse(200, {"status": "processing"})
    )
    ing_fn("c1")
    assert any("Indexing PDF in background" in m for m in fake_st.info_calls)

    state.set_poll_ingest_chat_id("c1")
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: _FakeResponse(200, {"status": "ready"}))
    with pytest.raises(_RerunSignal):
        ing_fn("c1")
    assert state.get_chats()["c1"]["ready"] is True
    assert state.get_poll_ingest_chat_id() is None

    state.set_poll_ingest_chat_id("c1")
    monkeypatch.setattr(
        fe_app,
        "_api",
        lambda *_a, **_k: _FakeResponse(200, {"status": "failed", "error": "corrupt pdf"}),
    )
    with pytest.raises(_RerunSignal):
        ing_fn("c1")
    assert state.get_poll_ingest_chat_id() is None
    assert any("corrupt pdf" in e for e in fake_st.error_calls)

    # _analysis_status_fragment
    ana_fn = fe_app._analysis_status_fragment.__wrapped__
    monkeypatch.setattr(fe_app, "_api", lambda *_a, **_k: None)
    ana_fn("c1")
    assert any("Checking analysis progress" in c for c in fake_st.caption_calls)

    cancelled: list[str] = []
    monkeypatch.setattr(fe_app, "_cancel_analysis", lambda cid: cancelled.append(cid))
    fake_st.buttons["cancel_btn_c1"] = True
    monkeypatch.setattr(
        fe_app,
        "_api",
        lambda *_a, **_k: _FakeResponse(
            200,
            {"status": "running", "job_status": "queued", "stages": []},
        ),
    )
    ana_fn("c1")
    assert fake_st.progress_calls[-1] == (0, "🤖 Analysis queued — waiting to start …")
    assert cancelled == ["c1"]

    cancelled.clear()
    monkeypatch.setattr(
        fe_app,
        "_api",
        lambda *_a, **_k: _FakeResponse(
            200,
            {
                "status": "running",
                "stages": [
                    {"stage": "parse", "status": "succeeded", "duration_ms": 1200},
                    {"stage": "embed", "status": "running"},
                ],
            },
        ),
    )
    ana_fn("c1")
    assert fake_st.progress_calls[-1][0] == 50
    assert cancelled == ["c1"]

    state.set_poll_analysis_chat_id("c1")
    monkeypatch.setattr(
        fe_app, "_fetch_analysis", lambda *_a, **_k: {"papers": [{"paper_id": "p1"}]}
    )
    monkeypatch.setattr(
        fe_app, "_api", lambda *_a, **_k: _FakeResponse(200, {"status": "complete"})
    )
    with pytest.raises(_RerunSignal):
        ana_fn("c1")
    assert state.get_chats()["c1"]["analyzed"] is True
    assert state.get_poll_analysis_chat_id() is None
    assert "c1" in state.get_analysis_cache()

    # Stops polling on "cancelled", "pending", "failed", "not_started"
    for stop_status, job_status in (
        ("cancelled", "cancelled"),
        ("pending", "pending"),
        ("failed", "failed"),
        ("not_started", "not_started"),
    ):
        state.set_poll_analysis_chat_id("c1")
        state.set_last_analysis_error("")
        monkeypatch.setattr(
            fe_app,
            "_api",
            lambda *_a, s=stop_status, j=job_status, **_k: _FakeResponse(
                200, {"status": s, "job_status": j}
            ),
        )
        with pytest.raises(_RerunSignal):
            ana_fn("c1")
        assert state.get_poll_analysis_chat_id() is None
        if stop_status in ("cancelled", "failed"):
            assert state.get_last_analysis_error() != ""


def test_app_render_page_and_sources_expander(
    fake_st: FakeStreamlit,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # _render_sources_expander empty & populated
    fe_app._render_sources_expander("c1", [], 0)
    assert fake_st.markdown_calls == []

    viewed_keys: list[str] = []
    viewed_pages: list[int] = []
    monkeypatch.setattr(
        fe_app,
        "render_view_page_button",
        lambda _u, _h, _cid, _pid, pg, key="", **_k: (
            viewed_pages.append(pg),
            viewed_keys.append(key),
        ),
    )
    fe_app._render_sources_expander(
        "c1",
        [
            {
                "index": 1,
                "filename": "a.pdf",
                "page": 4,
                "snippet": "quote",
                "score": 0.91,
                "paper_id": "p1",
            }
        ],
        "msg-a",
    )
    assert viewed_pages == [4]
    assert viewed_keys == ["chat_c1_msg-a_1_1"]
    assert any("quote" in c for c in fake_st.caption_calls)

    # 1. Unauthenticated + expired session
    state.clear_auth(expired=True)
    login_called = 0
    monkeypatch.setattr(fe_app, "render_login_page", lambda _b: _inc_login())
    monkeypatch.setattr(fe_app, "fetch_models_cached", lambda _b: None)

    def _inc_login() -> None:
        nonlocal login_called
        login_called += 1

    with pytest.raises(_StopSignal):
        fe_app._render_page()
    assert login_called == 1
    assert any("session expired" in w.lower() for w in fake_st.warning_calls)

    # 2. Authenticated with no active chat -> loads chats + welcome screen + stop
    state.set_auth("tok", "ref", user="alice")
    monkeypatch.setattr(fe_app, "_load_chats", lambda: state.set_chats_loaded(True))
    monkeypatch.setattr(fe_app, "render_sidebar", lambda *_a, **_k: None)
    with pytest.raises(_StopSignal):
        fe_app._render_page()
    assert any("PaperLoom" in txt for txt, _ in fake_st.markdown_calls)

    # Sidebar action dispatch
    dispatched: list[str] = []
    monkeypatch.setattr(fe_app, "_new_chat", lambda: dispatched.append("new"))
    monkeypatch.setattr(fe_app, "_switch_chat", lambda cid: dispatched.append(f"sel:{cid}"))
    monkeypatch.setattr(fe_app, "_delete_chat", lambda cid: dispatched.append(f"del:{cid}"))

    for action in ("__new__", "__select__c9", "__delete__c9"):
        monkeypatch.setattr(fe_app, "render_sidebar", lambda *_a, act=action, **_k: act)
        with pytest.raises(_StopSignal):
            fe_app._render_page()
    assert dispatched == ["new", "sel:c9", "del:c9"]

    # 3. Authenticated chat not ready -> upload flow (dup, error, ok -> sets poll & reruns)
    monkeypatch.setattr(fe_app, "render_sidebar", lambda *_a, **_k: None)
    state.get_chats()["c1"] = {
        "title": "Unready <x>",
        "ready": False,
        "analyzed": False,
        "messages": [],
    }
    state.set_current_chat_id("c1")
    fake_st.inputs["up_c1"] = [
        _FakeUploadFile("dup.pdf", b"%PDF"),
        _FakeUploadFile("bad.pdf", b"%PDF"),
        _FakeUploadFile("good.pdf", b"%PDF"),
    ]
    fake_st.buttons["Upload & Process"] = True
    outcomes = {
        "dup.pdf": ("duplicate", "exists"),
        "bad.pdf": ("error", "too big"),
        "good.pdf": ("ok", ""),
    }
    monkeypatch.setattr(fe_app, "_upload", lambda _cid, f: outcomes[f.name])
    with pytest.raises(_RerunSignal):
        fe_app._render_page()
    # Duplicate upload in batch marks chat ready
    assert state.get_chats()["c1"]["ready"] is True
    assert state.get_poll_ingest_chat_id() == "c1"
    assert any("Duplicate skipped" in w for w in fake_st.warning_calls)
    assert any("too big" in e for e in fake_st.error_calls)

    # Not ready with polling calls ingest fragment then stops
    state.get_chats()["c1"]["ready"] = False
    fake_st.inputs.clear()
    fake_st.buttons.clear()
    ing_called: list[str] = []
    monkeypatch.setattr(fe_app, "_ingest_status_fragment", lambda cid: ing_called.append(cid))
    with pytest.raises(_StopSignal):
        fe_app._render_page()
    assert ing_called == ["c1"]

    # 4. Ready & not analyzed -> previous error shows Resume & Rerun; active poll calls fragment
    state.set_poll_ingest_chat_id(None)
    state.get_chats()["c1"]["ready"] = True
    state.get_chats()["c1"]["analysis_error"] = "prev fail"
    monkeypatch.setattr(fe_app, "_start_analysis", lambda *_a, **_k: True)
    fake_st.buttons["↻ Resume Failed Analysis"] = True
    with pytest.raises(_RerunSignal):
        fe_app._render_page()

    fake_st.buttons = {"⬡ Rerun From Scratch": True}
    with pytest.raises(_RerunSignal):
        fe_app._render_page()

    state.get_chats()["c1"].pop("analysis_error", None)
    state.set_last_analysis_error("")
    fake_st.buttons = {"⬡ Run Analysis": True}
    with pytest.raises(_RerunSignal):
        fe_app._render_page()

    fake_st.buttons.clear()
    state.set_poll_analysis_chat_id("c1")
    ana_called: list[str] = []
    monkeypatch.setattr(fe_app, "_analysis_status_fragment", lambda cid: ana_called.append(cid))
    fe_app._render_page()
    assert ana_called == ["c1"]

    # 5. Analyzed chat with history search, no-match caption, assistant sources, and chat_input
    state.set_poll_analysis_chat_id(None)
    state.get_chats()["c1"]["analyzed"] = True
    state.get_chats()["c1"]["messages"] = [
        {"id": "u0", "role": "user", "content": "What is BERT?"},
        {
            "role": "assistant",
            "content": "MATCH_ONE BERT is a transformer.",
            "source": "stream",
            "confidence": 0.9,
            "sources": [{"index": 1, "filename": "a.pdf", "page": 1, "paper_id": "p1"}],
        },
        {
            "id": "a2",
            "role": "assistant",
            "content": "MATCH_ONE SciFact summary.",
            "source": "stream",
            "confidence": 0.8,
            "sources": [{"index": 1, "filename": "b.pdf", "page": 2, "paper_id": "p2"}],
        },
    ]
    rendered_analyses: list[dict[str, Any]] = []
    monkeypatch.setattr(fe_app, "_fetch_analysis", lambda _cid: {"papers": [{"paper_id": "p1"}]})
    monkeypatch.setattr(fe_app, "render_analysis", lambda a, **_k: rendered_analyses.append(a))
    monkeypatch.setattr(
        fe_app,
        "_stream_answer",
        lambda _cid, _q, _llm: ("New answer", [{"index": 1}], "factual", False),
    )
    fake_st.inputs[f"{state.SessionKeys.CHAT_SEARCH}_c1"] = "no-such-term"
    fake_st.inputs["Ask anything about your research paper …"] = "Explain SciFact"
    with pytest.raises(_RerunSignal):
        fe_app._render_page()
    assert len(rendered_analyses) == 1
    assert any("No messages matching" in c for c in fake_st.caption_calls)
    assert state.get_chats()["c1"]["messages"][-2].get("id")
    assert state.get_chats()["c1"]["messages"][-1]["id"]
    assert state.get_chats()["c1"]["messages"][-1]["content"] == "New answer"
    assert state.get_chats()["c1"]["messages"][-1]["query_type"] == "factual"

    # Error stream result is NOT persisted in chat["messages"] and does NOT rerun
    msg_count_before = len(state.get_chats()["c1"]["messages"])
    monkeypatch.setattr(
        fe_app,
        "_stream_answer",
        lambda _cid, _q, _llm: ("Stream error.", [], "", True),
    )
    fe_app._render_page()
    assert len(state.get_chats()["c1"]["messages"]) == msg_count_before + 1
    assert state.get_chats()["c1"]["messages"][-1]["role"] == "user"

    # Stable widget keys under chat-history search filtering
    viewed_keys.clear()
    fake_st.inputs.clear()
    fake_st.inputs[f"{state.SessionKeys.CHAT_SEARCH}_c1"] = "MATCH_ONE"
    fe_app._render_page()
    assert viewed_keys == ["chat_c1_1_1_1", "chat_c1_a2_1_1"]
    assert any("confidence 0.9" in c for c in fake_st.caption_calls)
