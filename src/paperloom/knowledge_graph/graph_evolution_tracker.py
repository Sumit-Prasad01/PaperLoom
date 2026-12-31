"""Cumulative knowledge graph evolution tracker (F-01 fixed).

- Counts cumulative paper-prefix subgraphs (monotonic growth instead of flat final counts).
- Canonicalizes structured gap keys `(source, relation, target)` for closure/velocity metrics,
  tracking `author_stated` prose gaps separately so wording variance never inflates closure_rate.
- Preserves deterministic `snapshot_order` across re-runs (never moves Paper 1 to the end).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.infra.executors import run_in_executor
from src.paperloom.knowledge_graph.store import Neo4jService
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)


def _count_graph_sync(chat_id: str, prefix_paper_ids: list[str] | None = None) -> tuple[int, int]:
    return Neo4jService().count_entity_graph(chat_id, prefix_paper_ids=prefix_paper_ids)


def _gap_key(gap: Any) -> str:
    """Canonical structured key for missing_edge/cross_paper gaps; separate key for prose gaps."""
    if isinstance(gap, dict):
        src = str(gap.get("source") or "").strip().lower()
        rel = str(gap.get("relation") or "").strip().upper()
        tgt = str(gap.get("target") or "").strip().lower()
        if src and rel and tgt:
            return f"edge:{src}|{rel}|{tgt}"
        text = str(gap.get("gap") or gap.get("description") or "").strip().lower()[:200]
        return f"prose:{text}" if text else ""
    text = str(gap or "").strip().lower()[:200]
    return f"prose:{text}" if text else ""


def _is_trackable_closure_gap(gap: Any) -> bool:
    """Only structured missing_edge / cross_paper gaps count toward closure velocity."""
    if not isinstance(gap, dict):
        return False
    if str(gap.get("gap_source") or "").strip().lower() == "author_stated":
        return False
    return bool(gap.get("source") and gap.get("relation") and gap.get("target"))


def _build_snapshot_metrics(
    *,
    paper_id: str,
    paper_year: int | None,
    paper_label: str,
    snapshot_order: int,
    node_count: int,
    edge_count: int,
    gaps: list[Any],
    prev_node_count: int | None,
    prev_edge_count: int | None,
    prev_closure_keys: set[str],
) -> dict[str, Any]:
    all_keys: list[str] = []
    seen_detail: set[str] = set()
    closure_keys: set[str] = set()
    gaps_detail: list[dict[str, Any]] = []

    for g in gaps:
        k = _gap_key(g)
        if not k or k in seen_detail:
            continue
        seen_detail.add(k)
        all_keys.append(k)
        if _is_trackable_closure_gap(g):
            closure_keys.add(k)
        gaps_detail.append(
            {
                "key": k,
                "text": g.get("gap", str(g)) if isinstance(g, dict) else str(g),
                "gap_source": g.get("gap_source", "missing_edge")
                if isinstance(g, dict)
                else "missing_edge",
                "source": g.get("source", "") if isinstance(g, dict) else "",
                "relation": g.get("relation", "") if isinstance(g, dict) else "",
                "target": g.get("target", "") if isinstance(g, dict) else "",
                "novelty": g.get("novelty_score", 0.0) if isinstance(g, dict) else 0.0,
                "evidence_score": g.get("evidence_score") if isinstance(g, dict) else None,
                "plausibility_score": g.get("plausibility_score") if isinstance(g, dict) else None,
                "workspace_novelty_score": g.get("workspace_novelty_score")
                if isinstance(g, dict)
                else None,
                "paper_id": str(paper_id),
            }
        )

    gap_count = len(closure_keys) if closure_keys else len(seen_detail)
    if prev_node_count is not None and prev_edge_count is not None:
        node_delta = node_count - prev_node_count
        edge_delta = edge_count - prev_edge_count
        prev_gap_count = len(prev_closure_keys)
        gap_delta = len(closure_keys) - prev_gap_count
        gaps_closed = len(prev_closure_keys - closure_keys)
        gaps_opened = len(closure_keys - prev_closure_keys)
        closure_rate = (gaps_closed / prev_gap_count) if prev_gap_count > 0 else 0.0
        velocity = closure_rate
    else:
        node_delta = node_count
        edge_delta = edge_count
        gap_delta = gap_count
        gaps_closed = 0
        gaps_opened = len(closure_keys) if closure_keys else len(seen_detail)
        closure_rate = 0.0
        velocity = 0.0

    return {
        "paper_id": str(paper_id),
        "paper_year": int(paper_year) if paper_year else None,
        "paper_label": paper_label or f"Paper {snapshot_order}",
        "snapshot_order": snapshot_order,
        "node_count": node_count,
        "edge_count": edge_count,
        "gap_count": gap_count,
        "node_delta": node_delta,
        "edge_delta": edge_delta,
        "gap_delta": gap_delta,
        "gaps_closed": gaps_closed,
        "gaps_opened": gaps_opened,
        "closure_rate": round(closure_rate, 4),
        "velocity": round(velocity, 4),
        "gap_keys": sorted(closure_keys) if closure_keys else sorted(all_keys),
        "gaps_detail": gaps_detail,
    }


class GraphEvolutionTracker:
    """Records cumulative evolution snapshots with canonical gap closure metrics."""

    async def record_snapshot(
        self,
        db: AsyncSession,
        chat_id: str,
        paper_id: str,
        paper_year: int | None = None,
        research_gaps: list[Any] | None = None,
        paper_label: str = "",
        prefix_paper_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        from src.paperloom.database.repos.snapshots import get_chat_snapshots, save_snapshot

        pid = str(paper_id)
        gaps = list(research_gaps or [])
        existing_snaps = sorted(
            await get_chat_snapshots(db, chat_id), key=lambda s: int(s.snapshot_order)
        )
        existing_idx = next(
            (i for i, s in enumerate(existing_snaps) if str(s.paper_id) == pid), None
        )
        if existing_idx is not None:
            snapshot_order = int(existing_snaps[existing_idx].snapshot_order)
            prior_snaps = existing_snaps[:existing_idx]
        else:
            snapshot_order = max((int(s.snapshot_order) for s in existing_snaps), default=0) + 1
            prior_snaps = existing_snaps

        active_prefix = (
            [str(p) for p in prefix_paper_ids]
            if prefix_paper_ids is not None
            else [str(s.paper_id) for s in prior_snaps] + [pid]
        )
        node_count, edge_count = await run_in_executor(_count_graph_sync, chat_id, active_prefix)

        if prior_snaps:
            prev = prior_snaps[-1]
            prev_nodes: int | None = int(prev.node_count or 0)
            prev_edges: int | None = int(prev.edge_count or 0)
            prev_keys = {str(k) for k in (prev.gap_keys or []) if str(k).startswith("edge:")}
        else:
            prev_nodes = None
            prev_edges = None
            prev_keys = set()

        row = _build_snapshot_metrics(
            paper_id=pid,
            paper_year=paper_year,
            paper_label=paper_label,
            snapshot_order=snapshot_order,
            node_count=node_count,
            edge_count=edge_count,
            gaps=gaps,
            prev_node_count=prev_nodes,
            prev_edge_count=prev_edges,
            prev_closure_keys=prev_keys,
        )
        await save_snapshot(db=db, chat_id=chat_id, **row)
        logger.info(
            f"[EVOLUTION] snapshot #{snapshot_order} chat_id={chat_id} "
            f"nodes={node_count}(+{row['node_delta']}) edges={edge_count}(+{row['edge_delta']}) "
            f"gaps={row['gap_count']} closed={row['gaps_closed']} velocity={row['velocity']:.3f}"
        )
        return {
            "snapshot_order": row["snapshot_order"],
            "node_count": row["node_count"],
            "edge_count": row["edge_count"],
            "gap_count": row["gap_count"],
            "gaps_closed": row["gaps_closed"],
            "gaps_opened": row["gaps_opened"],
            "closure_rate": row["closure_rate"],
            "velocity": row["velocity"],
            "node_delta": row["node_delta"],
            "edge_delta": row["edge_delta"],
        }

    async def rebuild_chat_snapshots(
        self,
        db: AsyncSession,
        chat_id: str,
        ordered_papers: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Atomically rebuild all cumulative snapshots for a sorted chat sequence (F-01)."""
        from src.paperloom.database.repos.snapshots import replace_chat_snapshots

        rows: list[dict[str, Any]] = []
        prefix: list[str] = []
        prev_nodes: int | None = None
        prev_edges: int | None = None
        prev_keys: set[str] = set()

        for order, item in enumerate(ordered_papers, start=1):
            pid = str(item["paper_id"])
            prefix.append(pid)
            node_count, edge_count = await run_in_executor(_count_graph_sync, chat_id, list(prefix))
            row = _build_snapshot_metrics(
                paper_id=pid,
                paper_year=item.get("paper_year"),
                paper_label=str(item.get("paper_label") or f"Paper {order}"),
                snapshot_order=order,
                node_count=node_count,
                edge_count=edge_count,
                gaps=list(item.get("research_gaps") or []),
                prev_node_count=prev_nodes,
                prev_edge_count=prev_edges,
                prev_closure_keys=prev_keys,
            )
            rows.append(row)
            prev_nodes, prev_edges = node_count, edge_count
            prev_keys = {k for k in row["gap_keys"] if k.startswith("edge:")}

        await replace_chat_snapshots(db, chat_id, rows)
        return rows

    @staticmethod
    def get_evolution_curve(
        snapshots: list[Any],
        paper_names: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        names = paper_names or {}
        curve: list[dict[str, Any]] = []
        for s in snapshots:
            pid = str(s.paper_id) if getattr(s, "paper_id", None) else None
            stored_label = str(getattr(s, "paper_label", None) or "")
            label = (
                (names.get(pid, "") if pid else "") or stored_label or f"Paper {s.snapshot_order}"
            )
            curve.append(
                {
                    "order": s.snapshot_order,
                    "year": s.paper_year or 0,
                    "paper_id": pid,
                    "paper_label": label,
                    "nodes": s.node_count,
                    "edges": s.edge_count,
                    "gaps": s.gap_count,
                    "node_delta": s.node_delta,
                    "edge_delta": s.edge_delta,
                    "gaps_closed": s.gaps_closed,
                    "gaps_opened": s.gaps_opened,
                    "closure_rate": s.closure_rate,
                    "velocity": s.velocity,
                }
            )
        return curve

    @staticmethod
    def get_persistent_gaps(
        snapshots: list[Any],
        min_appearances: int = 2,
        paper_names: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        names = paper_names or {}
        gap_appearance_count: dict[str, int] = {}
        gap_text_map: dict[str, str] = {}
        gap_evidence_scores: dict[str, list[float]] = {}
        gap_novelty_scores: dict[str, list[float]] = {}
        gap_plausibility_scores: dict[str, list[float]] = {}
        gap_workspace_novelty_scores: dict[str, list[float]] = {}
        gap_papers: dict[str, list[str]] = {}

        for snap in snapshots:
            snap_pid = str(snap.paper_id) if getattr(snap, "paper_id", None) else ""
            seen_in_snap: set[str] = set()
            for gd in getattr(snap, "gaps_detail", None) or []:
                key = str(gd.get("key") or "")
                text = str(gd.get("text") or key)
                if not key or key in seen_in_snap:
                    continue
                seen_in_snap.add(key)
                gap_appearance_count[key] = gap_appearance_count.get(key, 0) + 1
                gap_text_map[key] = text

                ev = gd.get("evidence_score")
                if isinstance(ev, (int, float)):
                    gap_evidence_scores.setdefault(key, []).append(float(ev))
                nov = gd.get("novelty")
                if isinstance(nov, (int, float)):
                    gap_novelty_scores.setdefault(key, []).append(float(nov))
                plaus = gd.get("plausibility_score")
                if isinstance(plaus, (int, float)):
                    gap_plausibility_scores.setdefault(key, []).append(float(plaus))
                ws_nov = gd.get("workspace_novelty_score")
                if isinstance(ws_nov, (int, float)):
                    gap_workspace_novelty_scores.setdefault(key, []).append(float(ws_nov))

                raw_pid = str(gd.get("paper_id") or snap_pid)
                if raw_pid:
                    paper_label = names.get(raw_pid, raw_pid)
                    plist = gap_papers.setdefault(key, [])
                    if paper_label not in plist:
                        plist.append(paper_label)

        persistent: list[dict[str, Any]] = []
        for key, count in gap_appearance_count.items():
            if count < min_appearances:
                continue
            ev_list = gap_evidence_scores.get(key, [])
            nov_list = gap_novelty_scores.get(key, [])
            plaus_list = gap_plausibility_scores.get(key, [])
            ws_nov_list = gap_workspace_novelty_scores.get(key, [])
            persistent.append(
                {
                    "gap": gap_text_map.get(key, key),
                    "appearances": count,
                    "persistence": f"Seen in {count}/{len(snapshots)} papers",
                    "evidence_score": round(sum(ev_list) / len(ev_list), 4) if ev_list else None,
                    "plausibility_score": round(sum(plaus_list) / len(plaus_list), 4)
                    if plaus_list
                    else None,
                    "workspace_novelty_score": round(sum(ws_nov_list) / len(ws_nov_list), 2)
                    if ws_nov_list
                    else None,
                    "novelty_score": round(sum(nov_list) / len(nov_list), 2) if nov_list else None,
                    "supporting_papers": gap_papers.get(key, []),
                }
            )
        return sorted(persistent, key=lambda x: x["appearances"], reverse=True)

    @staticmethod
    def get_velocity_stats(snapshots: list[Any]) -> dict[str, Any]:
        if not snapshots:
            return {
                "avg_velocity": 0.0,
                "peak_velocity": 0.0,
                "peak_at_order": 0,
                "trend": "insufficient_data",
                "total_closed": 0,
                "total_opened": 0,
                "net_gap_change": 0,
            }
        velocities = [float(s.closure_rate or 0.0) for s in snapshots]
        avg_velocity = sum(velocities) / len(velocities)
        peak_velocity = max(velocities)
        peak_at_order = next(
            (s.snapshot_order for s in snapshots if float(s.closure_rate or 0.0) == peak_velocity),
            0,
        )
        total_closed = sum(int(s.gaps_closed or 0) for s in snapshots)
        total_opened = sum(int(s.gaps_opened or 0) for s in snapshots)

        if len(snapshots) >= 4:
            mid = len(snapshots) // 2
            first = sum(velocities[:mid]) / mid
            second = sum(velocities[mid:]) / (len(velocities) - mid)
            if second > first * 1.1:
                trend = "increasing"
            elif second < first * 0.9:
                trend = "decreasing"
            else:
                trend = "stable"
        else:
            trend = "insufficient_data"

        return {
            "avg_velocity": round(avg_velocity, 4),
            "peak_velocity": round(peak_velocity, 4),
            "peak_at_order": peak_at_order,
            "trend": trend,
            "total_closed": total_closed,
            "total_opened": total_opened,
            "net_gap_change": total_opened - total_closed,
        }
