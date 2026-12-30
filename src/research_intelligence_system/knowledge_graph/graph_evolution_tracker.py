"""Knowledge graph evolution tracker across chronologically ordered papers.

Fixes:
- Excludes both `:Paper` and `:ExternalPaper` nodes from entity counts.
- Raises on Neo4j failure instead of recording bogus `(0, 0)` snapshots.
- Uses `max(snapshot_order) + 1` to stay monotonic after paper deletions.
- Stores full `gaps_detail` matching `gap_keys` (removes `[:20]` truncation mismatch).
- Aligns `velocity` with Definition 5 (`|closed_gaps(t)| / |open_gaps(t-1)|`).
- Matches `record_snapshot(...)` signature used by `pipeline/analysis_runner.py`.
- Provides `close_evolution_pool()` for graceful shutdown.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evolution_tracker")


def close_evolution_pool() -> None:
    _POOL.shutdown(wait=False)


def _count_graph_sync(chat_id: str) -> tuple[int, int]:
    """Count entity nodes and entity-entity edges, excluding `:Paper` and `:ExternalPaper`."""
    neo4j = Neo4jService()
    node_result = neo4j._run(
        """
        MATCH (n {chat_id: $chat_id})
        WHERE NOT n:Paper AND NOT n:ExternalPaper
        RETURN count(n) AS node_count
        """,
        chat_id=str(chat_id),
    )
    node_count = int(node_result[0]["node_count"]) if node_result else 0

    edge_result = neo4j._run(
        """
        MATCH (s {chat_id: $chat_id})-[r]->(o {chat_id: $chat_id})
        WHERE NOT s:Paper AND NOT o:Paper
          AND NOT s:ExternalPaper AND NOT o:ExternalPaper
        RETURN count(r) AS edge_count
        """,
        chat_id=str(chat_id),
    )
    edge_count = int(edge_result[0]["edge_count"]) if edge_result else 0
    return node_count, edge_count


def _gap_key(gap: Any) -> str:
    if isinstance(gap, dict):
        text = gap.get("gap") or gap.get("description") or str(gap)
    else:
        text = str(gap)
    return str(text).lower().strip()[:200]


def _gap_keys(gaps: list[Any]) -> set[str]:
    return {_gap_key(g) for g in gaps if g}


class GraphEvolutionTracker:
    """Records knowledge graph evolution snapshots and computes persistence/velocity metrics."""

    async def record_snapshot(
        self,
        db: AsyncSession,
        chat_id: str,
        paper_id: str,
        paper_year: int | None = None,
        research_gaps: list[Any] | None = None,
        paper_label: str = "",
    ) -> dict[str, Any]:
        """Record a snapshot after a paper has been built into Neo4j."""
        from src.research_intelligence_system.database.paper_repository import (
            get_chat_snapshots,
            save_snapshot,
        )

        gaps = list(research_gaps or [])
        loop = asyncio.get_running_loop()
        node_count, edge_count = await loop.run_in_executor(_POOL, _count_graph_sync, chat_id)

        prev_snapshots = await get_chat_snapshots(db, chat_id)
        snapshot_order = max((int(s.snapshot_order) for s in prev_snapshots), default=0) + 1

        if prev_snapshots:
            prev = prev_snapshots[-1]
            node_delta = node_count - int(prev.node_count or 0)
            edge_delta = edge_count - int(prev.edge_count or 0)
            prev_gap_count = int(prev.gap_count or 0)
            prev_gap_keys = set(prev.gap_keys or [])
        else:
            node_delta = node_count
            edge_delta = edge_count
            prev_gap_count = 0
            prev_gap_keys = set()

        current_gap_keys = _gap_keys(gaps)
        gap_count = len(current_gap_keys)
        gap_delta = gap_count - prev_gap_count

        if prev_snapshots:
            gaps_closed = len(prev_gap_keys - current_gap_keys)
            gaps_opened = len(current_gap_keys - prev_gap_keys)
            closure_rate = (gaps_closed / prev_gap_count) if prev_gap_count > 0 else 0.0
            velocity = closure_rate
        else:
            gaps_closed = 0
            gaps_opened = gap_count
            closure_rate = 0.0
            velocity = 0.0

        seen_detail: set[str] = set()
        gaps_detail: list[dict[str, Any]] = []
        for g in gaps:
            k = _gap_key(g)
            if not k or k in seen_detail:
                continue
            seen_detail.add(k)
            gaps_detail.append(
                {
                    "key": k,
                    "text": g.get("gap", str(g)) if isinstance(g, dict) else str(g),
                    "gap_source": g.get("gap_source", "missing_edge")
                    if isinstance(g, dict)
                    else "missing_edge",
                    "novelty": g.get("novelty_score", 0.0) if isinstance(g, dict) else 0.0,
                    "evidence_score": g.get("evidence_score") if isinstance(g, dict) else None,
                    "plausibility_score": g.get("plausibility_score")
                    if isinstance(g, dict)
                    else None,
                    "workspace_novelty_score": g.get("workspace_novelty_score")
                    if isinstance(g, dict)
                    else None,
                    "paper_id": str(paper_id),
                }
            )

        year_val = int(paper_year) if paper_year else None
        await save_snapshot(
            db=db,
            chat_id=chat_id,
            paper_id=paper_id,
            paper_year=year_val,
            paper_label=paper_label or f"Paper {snapshot_order}",
            snapshot_order=snapshot_order,
            node_count=node_count,
            edge_count=edge_count,
            gap_count=gap_count,
            node_delta=node_delta,
            edge_delta=edge_delta,
            gap_delta=gap_delta,
            gaps_closed=gaps_closed,
            gaps_opened=gaps_opened,
            closure_rate=round(closure_rate, 4),
            velocity=round(velocity, 4),
            gap_keys=sorted(current_gap_keys),
            gaps_detail=gaps_detail,
        )

        logger.info(
            f"[EVOLUTION] snapshot #{snapshot_order} chat_id={chat_id} "
            f"nodes={node_count}(+{node_delta}) edges={edge_count}(+{edge_delta}) "
            f"gaps={gap_count} closed={gaps_closed} velocity={velocity:.3f}"
        )
        return {
            "snapshot_order": snapshot_order,
            "node_count": node_count,
            "edge_count": edge_count,
            "gap_count": gap_count,
            "gaps_closed": gaps_closed,
            "gaps_opened": gaps_opened,
            "closure_rate": round(closure_rate, 4),
            "velocity": round(velocity, 4),
            "node_delta": node_delta,
            "edge_delta": edge_delta,
        }

    async def snapshot(
        self,
        db: AsyncSession,
        chat_id: str,
        paper_id: str,
        paper_year: int,
        gaps: list[Any],
    ) -> dict[str, Any]:
        return await self.record_snapshot(
            db=db,
            chat_id=chat_id,
            paper_id=paper_id,
            paper_year=paper_year,
            research_gaps=gaps,
        )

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
