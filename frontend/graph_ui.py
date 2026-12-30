"""Interactive Knowledge Graph (PyVis) and Gap Evolution (Plotly) Streamlit views."""

from __future__ import annotations

import html
import logging
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from frontend import state
from frontend.api_client import get_http_session
from src.research_intelligence_system.utils.text_utils import clean_paper_title

logger = logging.getLogger(__name__)

NODE_TYPE_COLORS: dict[str, str] = {
    "Paper": "#f43f5e",
    "ExternalPaper": "#94a3b8",
    "Model": "#6366f1",
    "Dataset": "#10b981",
    "Task": "#06b6d4",
    "Metric": "#f59e0b",
    "Method": "#8b5cf6",
    "Entity": "#64748b",
}

RELATION_COLORS: dict[str, str] = {
    "TRAINED_ON": "#6366f1",
    "EVALUATED_ON": "#10b981",
    "ACHIEVES": "#f59e0b",
    "USES": "#8b5cf6",
    "IMPROVES_OVER": "#ef4444",
    "OUTPERFORMS": "#ec4899",
    "PROPOSED_BY": "#f97316",
    "APPLIED_TO": "#06b6d4",
    "COMPARED_WITH": "#ec4899",
    "BASED_ON": "#84cc16",
    "REPLACES": "#f43f5e",
    "CONTAINS_MODEL": "#94a3b8",
    "USES_DATASET": "#6ee7b7",
    "CITES": "#38bdf8",
}

DEFAULT_NODE_LIMIT = 300
MAX_NODE_LIMIT = 1000


def _extract_error(resp: Any) -> str:
    try:
        return str(resp.json().get("detail") or f"HTTP {resp.status_code}")
    except ValueError:
        return f"HTTP {resp.status_code}"


def filter_graph_elements(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    node_types: set[str] | None = None,
    relations: set[str] | None = None,
    paper_id: str | None = None,
    min_confidence: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    def _node_matches_paper(n: dict[str, Any]) -> bool:
        if not paper_id:
            return True
        pid = str(paper_id)
        pids = n.get("paper_ids")
        if isinstance(pids, (list, tuple, set)) and pids:
            return pid in {str(x) for x in pids}
        npid = str(n.get("paper_id") or "")
        if npid:
            return npid == pid
        # Keep shared entities that omit paper provenance unless it's a :Paper node
        return n.get("type") != "Paper"

    kept_nodes = [
        n
        for n in nodes
        if (node_types is None or n.get("type", "Entity") in node_types) and _node_matches_paper(n)
    ]
    kept_ids = {str(n["id"]) for n in kept_nodes}
    kept_edges = [
        e
        for e in edges
        if str(e.get("source")) in kept_ids
        and str(e.get("target")) in kept_ids
        and (relations is None or e.get("relation") in relations)
        and float(e.get("confidence") if e.get("confidence") is not None else 1.0)
        >= float(min_confidence)
        and (not paper_id or not e.get("paper_id") or str(e.get("paper_id")) == str(paper_id))
    ]
    return kept_nodes, kept_edges


def compute_highlight_set(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    query: str,
) -> set[str]:
    q = (query or "").strip().lower()
    if not q:
        return set()
    matched = {str(n["id"]) for n in nodes if q in str(n.get("name") or "").lower()}
    if not matched:
        return set()
    highlighted = set(matched)
    for e in edges:
        src, dst = str(e.get("source")), str(e.get("target"))
        if src in matched or dst in matched:
            highlighted.add(src)
            highlighted.add(dst)
    return highlighted


@st.cache_data(ttl=120, max_entries=32, show_spinner=False)
def fetch_graph(
    backend_url: str,
    user_scope: str,
    _headers: dict[str, str],
    chat_id: str,
    paper_id: str = "",
    min_confidence: float = 0.0,
    limit: int = DEFAULT_NODE_LIMIT,
    include_citations: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    _ = user_scope
    params: dict[str, Any] = {
        "limit": int(limit),
        "include_citations": str(bool(include_citations)).lower(),
    }
    if paper_id:
        params["paper_id"] = paper_id
    if min_confidence > 0.0:
        params["min_confidence"] = float(min_confidence)
    try:
        r = get_http_session().get(
            f"{backend_url}/chats/{chat_id}/graph",
            headers=_headers,
            params=params,
            timeout=20,
        )
        if r.status_code == 200:
            return r.json(), None
        return None, _extract_error(r)
    except Exception as exc:  # noqa: BLE001
        logger.warning("fetch_graph error: %s", exc)
        return None, str(exc)


@st.cache_data(ttl=120, max_entries=32, show_spinner=False)
def fetch_evolution(
    backend_url: str,
    user_scope: str,
    _headers: dict[str, str],
    chat_id: str,
) -> tuple[dict[str, Any] | None, str | None]:
    _ = user_scope
    try:
        r = get_http_session().get(
            f"{backend_url}/chats/{chat_id}/graph/evolution",
            headers=_headers,
            timeout=20,
        )
        if r.status_code == 200:
            return r.json(), None
        return None, _extract_error(r)
    except Exception as exc:  # noqa: BLE001
        logger.warning("fetch_evolution error: %s", exc)
        return None, str(exc)


@st.cache_data(ttl=120, max_entries=32, show_spinner=False)
def fetch_persistent_gaps(
    backend_url: str,
    user_scope: str,
    _headers: dict[str, str],
    chat_id: str,
    min_appearances: int = 2,
) -> tuple[dict[str, Any] | None, str | None]:
    _ = user_scope
    try:
        r = get_http_session().get(
            f"{backend_url}/chats/{chat_id}/graph/persistent-gaps",
            headers=_headers,
            params={"min_appearances": int(min_appearances)},
            timeout=20,
        )
        if r.status_code == 200:
            return r.json(), None
        return None, _extract_error(r)
    except Exception as exc:  # noqa: BLE001
        logger.warning("fetch_persistent_gaps error: %s", exc)
        return None, str(exc)


@st.cache_data(max_entries=32, show_spinner=False)
def build_interactive_graph_html(
    nodes_tuple: tuple[tuple[str, str, str, str] | tuple[str, str, str, str, str], ...],
    edges_tuple: tuple[tuple[str, str, str, float, float | None], ...],
    highlight_tuple: tuple[str, ...],
    height: str = "540px",
) -> str:
    """Shared XSS-safe PyVis graph builder reused by fallback view (fixes L-07, H-20)."""
    from pyvis.network import Network

    net = Network(
        height=height,
        width="100%",
        bgcolor="#0a0a0f",
        font_color="#f0f0f8",
        directed=True,
        cdn_resources="in_line",
    )
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=135)
    highlight_set = set(highlight_tuple)
    dim_mode = bool(highlight_set)

    for node_row in nodes_tuple:
        nid, name, ntype, fname = node_row[0], node_row[1], node_row[2], node_row[3]
        aliases_csv = node_row[4] if len(node_row) > 4 else ""
        base_color = NODE_TYPE_COLORS.get(ntype, "#64748b")
        is_active = not dim_mode or nid in highlight_set
        color = base_color if is_active else "#252535"
        font_color = "#f0f0f8" if is_active else "#555568"
        safe_name = html.escape(name)
        safe_type = html.escape(ntype)
        safe_file = html.escape(fname) if fname else ""
        safe_aliases = html.escape(aliases_csv) if aliases_csv else ""
        title = (
            f"{safe_type}: {safe_name}"
            + (f"\nFile: {safe_file}" if safe_file else "")
            + (f"\nAliases: {safe_aliases}" if safe_aliases else "")
        )
        size = 24 if ntype == "Paper" else (22 if (dim_mode and nid in highlight_set) else 17)
        net.add_node(
            nid,
            label=html.escape(name[:40]),
            color=color,
            size=size,
            title=title,
            font={"color": font_color},
        )

    for src, dst, rel, conf, faith in edges_tuple:
        is_active = not dim_mode or (src in highlight_set and dst in highlight_set)
        color = RELATION_COLORS.get(rel, "#64748b") if is_active else "#1e1e2c"
        safe_rel = html.escape(rel)
        faith_txt = f" · faith {faith:.2f}" if faith is not None else ""
        net.add_edge(
            src,
            dst,
            label=safe_rel if is_active else "",
            color=color,
            title=f"{safe_rel} (conf {conf:.2f}{faith_txt})",
            arrows="to",
        )

    return net.generate_html()


def render_knowledge_graph_tab(
    backend_url: str,
    headers: dict[str, str],
    chat_id: str,
    papers: list[dict[str, Any]],
) -> None:
    limit_key = f"_kg_limit_{chat_id}"
    node_limit = int(st.session_state.get(limit_key, DEFAULT_NODE_LIMIT))

    paper_options: dict[str, str] = {"All papers": ""}
    for p in papers:
        pid = str(p.get("paper_id") or "")
        if pid:
            label = clean_paper_title(str(p.get("filename") or pid), default=pid[:8])
            paper_options[label] = pid

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        selected_paper_label = st.selectbox(
            "Filter by paper",
            options=list(paper_options.keys()),
            key=f"kg_paper_{chat_id}",
        )
        selected_paper_id = paper_options[selected_paper_label]
    with c2:
        search_query = st.text_input(
            "Search & highlight node",
            placeholder="e.g. BERT, SciFact, BLEU …",
            key=f"kg_search_{chat_id}",
        )
    with c3:
        min_conf = st.slider(
            "Min confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key=f"kg_conf_{chat_id}",
        )

    include_citations = st.toggle(
        "Show citation edges (CITES)",
        value=True,
        key=f"kg_cites_{chat_id}",
    )

    graph_data, err = fetch_graph(
        backend_url,
        state.get_user_scope(),
        headers,
        chat_id,
        paper_id=selected_paper_id,
        min_confidence=min_conf,
        limit=node_limit,
        include_citations=include_citations,
    )
    if err:
        st.warning(f"Could not load knowledge graph from Neo4j: {err}")
        return
    if not graph_data or not graph_data.get("nodes"):
        st.info("No knowledge graph nodes found yet for this chat.")
        return

    raw_nodes = graph_data["nodes"]
    raw_edges = graph_data["edges"]

    available_types = sorted({n.get("type", "Entity") for n in raw_nodes})
    available_rels = sorted({e.get("relation", "RELATED_TO") for e in raw_edges})

    f1, f2 = st.columns(2)
    with f1:
        selected_types = st.multiselect(
            "Node types",
            options=available_types,
            default=available_types,
            key=f"kg_types_{chat_id}",
        )
    with f2:
        selected_rels = st.multiselect(
            "Relations",
            options=available_rels,
            default=available_rels,
            key=f"kg_rels_{chat_id}",
        )

    nodes, edges = filter_graph_elements(
        raw_nodes,
        raw_edges,
        node_types=set(selected_types),
        relations=set(selected_rels),
        paper_id=selected_paper_id or None,
        min_confidence=min_conf,
    )

    if not nodes:
        st.info("No nodes match the current filters.")
        return

    highlighted = compute_highlight_set(nodes, edges, search_query)
    if search_query.strip() and not highlighted:
        st.caption(f"No nodes matched `{search_query.strip()}`.")

    legend_html = " ".join(
        f"<span style='display:inline-flex;align-items:center;gap:4px;margin-right:10px;"
        f"font-size:0.76rem;color:#c8c8dc'>"
        f"<span style='width:9px;height:9px;border-radius:50%;background:{color};"
        f"display:inline-block'></span>{html.escape(ntype)}</span>"
        for ntype, color in NODE_TYPE_COLORS.items()
        if ntype in available_types
    )
    st.markdown(legend_html, unsafe_allow_html=True)

    nodes_tuple = tuple(
        (
            str(n["id"]),
            str(n.get("name") or "Unknown"),
            str(n.get("type") or "Entity"),
            clean_paper_title(str(n.get("filename") or ""), default="")
            if n.get("filename")
            else "",
            ", ".join(str(a).strip() for a in (n.get("aliases") or []) if str(a).strip()),
        )
        for n in nodes
    )
    edges_tuple = tuple(
        (
            str(e["source"]),
            str(e["target"]),
            str(e.get("relation") or "RELATED_TO"),
            float(e.get("confidence") if e.get("confidence") is not None else 1.0),
            float(e["faithfulness_score"]) if e.get("faithfulness_score") is not None else None,
        )
        for e in edges
    )

    try:
        graph_html = build_interactive_graph_html(
            nodes_tuple, edges_tuple, tuple(sorted(highlighted))
        )
        components.html(graph_html, height=560, scrolling=False)
    except ImportError:
        st.warning("Install `pyvis` to enable interactive graph rendering.")
        return

    total_nodes = int(graph_data.get("total_nodes", len(raw_nodes)))
    total_edges = int(graph_data.get("total_edges", len(raw_edges)))
    st.caption(
        f"⬡ Showing {len(nodes)} / {total_nodes} nodes · {len(edges)} / {total_edges} edges"
        + (f" · highlighting {len(highlighted)} node(s)" if highlighted else "")
    )

    if graph_data.get("truncated") and node_limit < MAX_NODE_LIMIT:
        next_limit = min(node_limit + 300, MAX_NODE_LIMIT)
        if st.button(f"Show more nodes (up to {next_limit})", key=f"kg_more_{chat_id}"):
            st.session_state[limit_key] = next_limit
            st.rerun()


def build_growth_figure(curve: list[dict[str, Any]]):
    import plotly.graph_objects as go

    labels = [pt.get("paper_label") or f"Paper {pt['order']}" for pt in curve]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=[pt["nodes"] for pt in curve],
            mode="lines+markers",
            name="Entity Nodes",
            line={"color": "#6366f1", "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=[pt["edges"] for pt in curve],
            mode="lines+markers",
            name="Relationship Edges",
            line={"color": "#10b981", "width": 2.5},
        )
    )
    fig.update_layout(
        title="Knowledge Graph Growth per Paper",
        xaxis_title="Paper",
        yaxis_title="Count",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin={"l": 40, "r": 20, "t": 45, "b": 40},
    )
    return fig


def build_gaps_delta_figure(curve: list[dict[str, Any]]):
    import plotly.graph_objects as go

    labels = [pt.get("paper_label") or f"Paper {pt['order']}" for pt in curve]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[pt["gaps_opened"] for pt in curve],
            name="Gaps Opened",
            marker_color="#f59e0b",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[pt["gaps_closed"] for pt in curve],
            name="Gaps Closed",
            marker_color="#10b981",
        )
    )
    fig.update_layout(
        title="Gaps Opened vs. Closed per Paper",
        xaxis_title="Paper",
        yaxis_title="Gaps",
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin={"l": 40, "r": 20, "t": 45, "b": 40},
    )
    return fig


def build_velocity_figure(curve: list[dict[str, Any]]):
    import plotly.graph_objects as go

    labels = [pt.get("paper_label") or f"Paper {pt['order']}" for pt in curve]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=[pt["velocity"] for pt in curve],
            mode="lines+markers",
            name="Velocity (Closure Rate)",
            line={"color": "#06b6d4", "width": 2.5},
        )
    )
    fig.update_layout(
        title="Research Velocity (Gap Closure Rate)",
        xaxis_title="Paper",
        yaxis_title="Closure Rate",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin={"l": 40, "r": 20, "t": 45, "b": 40},
    )
    return fig


def render_gap_evolution_tab(
    backend_url: str,
    headers: dict[str, str],
    chat_id: str,
) -> None:
    evo_data, evo_err = fetch_evolution(backend_url, state.get_user_scope(), headers, chat_id)
    if evo_err:
        st.warning(f"Could not load graph evolution data: {evo_err}")
        return

    curve = (evo_data or {}).get("curve", [])
    stats = (evo_data or {}).get("velocity_stats", {})

    if not curve:
        st.info(
            "No graph evolution snapshots recorded yet. Analyze one or more papers to populate the evolution curve."
        )
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Avg Closure Rate", f"{stats.get('avg_velocity', 0.0):.2f}")
    k2.metric("Peak Closure Rate", f"{stats.get('peak_velocity', 0.0):.2f}")
    k3.metric("Trend", str(stats.get("trend", "insufficient_data")).replace("_", " ").title())
    k4.metric("Net Gap Change", f"{stats.get('net_gap_change', 0):+d}")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_growth_figure(curve), use_container_width=True)
    with c2:
        st.plotly_chart(build_gaps_delta_figure(curve), use_container_width=True)

    st.plotly_chart(build_velocity_figure(curve), use_container_width=True)

    st.markdown("#### Persistent Gaps")
    min_app = st.number_input(
        "Minimum snapshot appearances",
        min_value=1,
        max_value=max(2, len(curve)),
        value=min(2, max(1, len(curve))),
        step=1,
        key=f"pg_min_{chat_id}",
    )
    pg_data, pg_err = fetch_persistent_gaps(
        backend_url, state.get_user_scope(), headers, chat_id, int(min_app)
    )
    if pg_err:
        st.warning(f"Could not load persistent gaps: {pg_err}")
        return

    gaps = (pg_data or {}).get("gaps", [])
    if not gaps:
        st.info("No gaps persisted across the selected number of snapshots.")
        return

    rows = [
        {
            "Gap": g.get("gap", ""),
            "Appearances": g.get("persistence", f"{g.get('appearances', 0)}"),
            "Evidence Score": (
                round(float(g["evidence_score"]), 3) if g.get("evidence_score") is not None else "—"
            ),
            "Plausibility": (
                round(float(g["plausibility_score"]), 3)
                if g.get("plausibility_score") is not None
                else "—"
            ),
            "Novelty": (
                round(float(g["novelty_score"]), 1) if g.get("novelty_score") is not None else "—"
            ),
            "Supporting Papers": ", ".join(g.get("supporting_papers") or []) or "—",
        }
        for g in gaps
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
