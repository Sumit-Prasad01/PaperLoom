"""Batched, parameterized Neo4j graph write operations (nodes, links, triples, citations)."""

from __future__ import annotations

from typing import Any

from src.paperloom.knowledge_graph.store import (
    ALLOWED_NODE_LABELS,
    sanitize_cypher_relation,
    validate_node_label,
)
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

_ENTITY_TYPE_MAP: dict[str, str] = {
    "models": "Model",
    "datasets": "Dataset",
    "tasks": "Task",
    "metrics": "Metric",
    "methods": "Method",
}


def _paper_ids_expr(alias: str) -> str:
    return (
        f"CASE\n"
        f"    WHEN {alias}.paper_ids IS NULL THEN [$paper_id]\n"
        f"    WHEN $paper_id IN {alias}.paper_ids THEN {alias}.paper_ids\n"
        f"    ELSE {alias}.paper_ids + $paper_id\n"
        f"END"
    )


def _node_set_clause(alias: str, aliases_expr: str) -> str:
    return (
        f"{alias}.paper_ids = {_paper_ids_expr(alias)},\n"
        f"    {alias}.aliases = CASE\n"
        f"    WHEN size({aliases_expr}) = 0 THEN coalesce({alias}.aliases, [])\n"
        f"    ELSE reduce(acc = coalesce({alias}.aliases, []), a IN {aliases_expr} |\n"
        f"        CASE WHEN a IN acc THEN acc ELSE acc + a END)\n"
        f"END"
    )


def create_entity_nodes(
    store: Any,
    chat_id: str,
    paper_id: str,
    entities: dict[str, Any],
    alias_lookup: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Upsert entity nodes per label in one transaction using UNWIND batching."""
    pid, cid = str(paper_id), str(chat_id)
    lmap = alias_lookup or {}
    with store.driver.session() as session, session.begin_transaction() as tx:
        for entity_type, raw_label in _ENTITY_TYPE_MAP.items():
            label = validate_node_label(raw_label)
            rows = [
                {
                    "name": str(name).strip(),
                    "aliases": list(
                        (lmap.get(str(name).strip().lower()) or {}).get("aliases") or []
                    ),
                }
                for name in entities.get(entity_type, [])[:25]
                if len(str(name or "").strip()) >= 2
            ]
            if not rows:
                continue
            tx.run(
                f"""
                UNWIND $rows AS row
                MERGE (n:{label} {{name: row.name, chat_id: $chat_id}})
                SET n.paper_id = $paper_id,
                    {_node_set_clause("n", "row.aliases")}
                """,
                rows=rows,
                chat_id=cid,
                paper_id=pid,
            )
        tx.commit()


def link_paper_entities(
    store: Any,
    chat_id: str,
    paper_id: str,
    entities: dict[str, Any],
) -> None:
    """Create CONTAINS_MODEL and USES_DATASET edges from Paper to its entities."""
    pid, cid = str(paper_id), str(chat_id)
    with store.driver.session() as session, session.begin_transaction() as tx:
        models = [str(m).strip() for m in entities.get("models", [])[:25] if str(m or "").strip()]
        if models:
            tx.run(
                """
                UNWIND $names AS name
                MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id})
                MATCH (m:Model {name: name, chat_id: $chat_id})
                MERGE (p)-[r:CONTAINS_MODEL]->(m)
                SET r.paper_id = $paper_id
                """,
                names=models,
                paper_id=pid,
                chat_id=cid,
            )
        datasets = [
            str(d).strip() for d in entities.get("datasets", [])[:25] if str(d or "").strip()
        ]
        if datasets:
            tx.run(
                """
                UNWIND $names AS name
                MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id})
                MATCH (d:Dataset {name: name, chat_id: $chat_id})
                MERGE (p)-[r:USES_DATASET]->(d)
                SET r.paper_id = $paper_id
                """,
                names=datasets,
                paper_id=pid,
                chat_id=cid,
            )
        tx.commit()


def write_single_triple(
    tx: Any,
    cid: str,
    pid: str,
    s_lbl: str,
    o_lbl: str,
    relation: str,
    row: dict[str, Any],
) -> None:
    """Write one triple (and optional keyed EVALUATED_ON metric edge) inside `tx`."""
    tx.run(
        f"""
        MERGE (s:{s_lbl} {{name: $subject, chat_id: $chat_id}})
        SET {_node_set_clause("s", "$s_aliases")}
        MERGE (o:{o_lbl} {{name: $obj, chat_id: $chat_id}})
        SET {_node_set_clause("o", "$o_aliases")}
        MERGE (s)-[r:{relation} {{paper_id: $paper_id}}]->(o)
        SET r.confidence = $confidence,
            r.faithfulness_score = $faithfulness_score
        """,
        subject=row["subject"],
        obj=row["obj"],
        chat_id=cid,
        paper_id=pid,
        confidence=row["confidence"],
        faithfulness_score=row["faithfulness_score"],
        s_aliases=row["s_aliases"],
        o_aliases=row["o_aliases"],
    )
    ach = row.get("achieves")
    if ach is not None:
        tx.run(
            f"""
            MERGE (s:{s_lbl} {{name: $subject, chat_id: $chat_id}})
            MERGE (d:Dataset {{name: $dataset, chat_id: $chat_id}})
            SET d.paper_ids = {_paper_ids_expr("d")}
            MERGE (s)-[ev:EVALUATED_ON {{paper_id: $paper_id, metric: $metric}}]->(d)
            SET ev.score = $score,
                ev.confidence = $confidence,
                ev.faithfulness_score = $faithfulness_score
            """,
            subject=row["subject"],
            dataset=ach["dataset"],
            metric=ach["metric"],
            score=ach["score"],
            chat_id=cid,
            paper_id=pid,
            confidence=row["confidence"],
            faithfulness_score=row["faithfulness_score"],
        )


def create_triples_batch(
    store: Any,
    chat_id: str,
    paper_id: str,
    triples: list[dict[str, Any]],
    alias_lookup: dict[str, dict[str, Any]] | None = None,
) -> None:
    """UNWIND batching grouped by schema tuple; isolated per-triple retry on failure (F-08)."""
    from src.paperloom.knowledge_graph.canonicalize import parse_achieves_object

    pid, cid = str(paper_id), str(chat_id)
    lmap = alias_lookup or {}

    def _label_name(name: str) -> str:
        info = lmap.get(name.lower())
        if info and info.get("entity_type") in ALLOWED_NODE_LABELS:
            return validate_node_label(str(info["entity_type"]))
        return "Entity"

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for t in triples:
        subject = str(t.get("subject") or "").strip()
        relation = sanitize_cypher_relation(str(t.get("relation") or "RELATED_TO"))
        obj = str(t.get("object") or "").strip()
        if not subject or not obj:
            continue
        raw_faith = t.get("faithfulness_score")
        parsed_ach = parse_achieves_object(obj) if relation == "ACHIEVES" else None
        row = {
            "subject": subject,
            "obj": obj,
            "confidence": float(t.get("confidence", 1.0)),
            "faithfulness_score": float(raw_faith) if raw_faith is not None else None,
            "s_aliases": list((lmap.get(subject.lower()) or {}).get("aliases") or []),
            "o_aliases": list((lmap.get(obj.lower()) or {}).get("aliases") or []),
            "achieves": (
                {
                    "dataset": str(parsed_ach["dataset"]),
                    "metric": str(parsed_ach["metric"]),
                    "score": float(parsed_ach["score"]),
                }
                if parsed_ach is not None
                else None
            ),
        }
        grouped.setdefault((_label_name(subject), _label_name(obj), relation), []).append(row)

    for (s_lbl, o_lbl, relation), rows in grouped.items():
        try:
            with store.driver.session() as session, session.begin_transaction() as tx:
                tx.run(
                    f"""
                    UNWIND $rows AS row
                    MERGE (s:{s_lbl} {{name: row.subject, chat_id: $chat_id}})
                    SET {_node_set_clause("s", "row.s_aliases")}
                    MERGE (o:{o_lbl} {{name: row.obj, chat_id: $chat_id}})
                    SET {_node_set_clause("o", "row.o_aliases")}
                    MERGE (s)-[r:{relation} {{paper_id: $paper_id}}]->(o)
                    SET r.confidence = row.confidence,
                        r.faithfulness_score = row.faithfulness_score
                    """,
                    rows=rows,
                    chat_id=cid,
                    paper_id=pid,
                )
                ach_rows = [r for r in rows if r["achieves"] is not None]
                if ach_rows:
                    tx.run(
                        f"""
                        UNWIND $rows AS row
                        MERGE (s:{s_lbl} {{name: row.subject, chat_id: $chat_id}})
                        MERGE (d:Dataset {{name: row.achieves.dataset, chat_id: $chat_id}})
                        SET d.paper_ids = {_paper_ids_expr("d")}
                        MERGE (s)-[ev:EVALUATED_ON {{paper_id: $paper_id, metric: row.achieves.metric}}]->(d)
                        SET ev.score = row.achieves.score,
                            ev.confidence = row.confidence,
                            ev.faithfulness_score = row.faithfulness_score
                        """,
                        rows=ach_rows,
                        chat_id=cid,
                        paper_id=pid,
                    )
                tx.commit()
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[NEO4J] UNWIND batch failed ({relation}); retrying per triple: {exc}")
            for row in rows:
                try:
                    with store.driver.session() as session, session.begin_transaction() as tx:
                        write_single_triple(tx, cid, pid, s_lbl, o_lbl, relation, row)
                        tx.commit()
                except Exception as inner_exc:  # noqa: BLE001
                    logger.warning(f"[NEO4J] isolated triple failed ({relation}): {inner_exc}")


def create_citation_edges(
    store: Any,
    chat_id: str,
    paper_id: str,
    references: list[dict[str, Any]],
) -> int:
    """Replace outgoing CITES edges for a paper with resolved Paper or ExternalPaper links."""
    if not references:
        return 0
    pid, cid = str(paper_id), str(chat_id)
    created = 0
    with store.driver.session() as session, session.begin_transaction() as tx:
        tx.run(
            "MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id})-[r:CITES]->() DELETE r",
            paper_id=pid,
            chat_id=cid,
        )
        for ref in references:
            linked_pid = str(ref.get("linked_paper_id") or "").strip()
            doi = str(ref.get("doi") or "").strip()
            arxiv_id = str(ref.get("arxiv_id") or "").strip()
            title = str(ref.get("title") or "").strip()[:300]
            if not linked_pid and not title and not doi and not arxiv_id:
                continue
            resolved = bool(ref.get("resolved", False))
            if linked_pid and linked_pid != pid:
                res = tx.run(
                    """
                    MATCH (src:Paper {paper_id: $paper_id, chat_id: $chat_id})
                    MATCH (dst:Paper {paper_id: $linked_pid, chat_id: $chat_id})
                    MERGE (src)-[r:CITES]->(dst)
                    SET r.paper_id = $paper_id, r.confidence = 1.0,
                        r.doi = $doi, r.arxiv_id = $arxiv_id, r.resolved = $resolved
                    RETURN count(r) AS cnt
                    """,
                    paper_id=pid,
                    linked_pid=linked_pid,
                    chat_id=cid,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    resolved=resolved,
                )
                rec = res.single()
                if rec and int(rec["cnt"] or 0) > 0:
                    created += 1
            else:
                ext_id = (
                    str(ref.get("external_id") or "").strip()
                    or doi
                    or arxiv_id
                    or title.lower()[:80]
                )
                year_val = ref.get("year")
                try:
                    year_int = int(year_val) if year_val not in (None, "") else None
                except (TypeError, ValueError):
                    year_int = None
                tx.run(
                    f"""
                    MATCH (src:Paper {{paper_id: $paper_id, chat_id: $chat_id}})
                    MERGE (ext:ExternalPaper {{external_id: $ext_id, chat_id: $chat_id}})
                    SET ext.name = $title, ext.title = $title, ext.year = $year,
                        ext.doi = $doi, ext.arxiv_id = $arxiv_id,
                        ext.url = $url, ext.resolved = $resolved,
                        ext.resolved_source = $resolved_source,
                        ext.paper_id = $paper_id,
                        ext.paper_ids = {_paper_ids_expr("ext")}
                    MERGE (src)-[r:CITES]->(ext)
                    SET r.paper_id = $paper_id,
                        r.confidence = $confidence, r.resolved = $resolved
                    """,
                    paper_id=pid,
                    chat_id=cid,
                    ext_id=ext_id,
                    title=title or ext_id,
                    year=year_int,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    url=str(ref.get("url") or "")[:500],
                    resolved=resolved,
                    resolved_source=str(ref.get("resolved_source") or ""),
                    confidence=1.0 if resolved else 0.6,
                )
                created += 1
        tx.commit()
    return created
