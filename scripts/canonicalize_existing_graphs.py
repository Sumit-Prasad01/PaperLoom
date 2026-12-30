"""Idempotent backfill script canonicalizing existing entities, triples, and Neo4j graphs (Phase 18)."""

from __future__ import annotations

import argparse
import asyncio

from sqlalchemy import select

from src.research_intelligence_system.database.database import AsyncSessionLocal, dispose_engine
from src.research_intelligence_system.database.models import Chat
from src.research_intelligence_system.database.paper_repository import (
    get_chat_analyses,
    get_paper_triples,
    save_entity_aliases,
    save_triples,
    update_paper_analysis,
)
from src.research_intelligence_system.knowledge_graph.canonicalize import (
    canonicalize_entities,
    canonicalize_triples,
)
from src.research_intelligence_system.knowledge_graph.graph_builder import GraphBuilder
from src.research_intelligence_system.knowledge_graph.neo4j_service import (
    Neo4jService,
    close_neo4j_driver,
)
from src.research_intelligence_system.utils.text_utils import clean_paper_title


async def backfill_canonicalization(dry_run: bool = False) -> dict[str, int]:
    stats = {"chats": 0, "papers": 0, "aliases": 0, "triples": 0}
    neo = Neo4jService()
    builder = GraphBuilder(neo4j=neo)
    try:
        async with AsyncSessionLocal() as db:
            chats = (
                (await db.execute(select(Chat).where(Chat.is_deleted.is_(False)))).scalars().all()
            )
            for chat in chats:
                cid = str(chat.id)
                analyses = await get_chat_analyses(db, cid)
                if not analyses:
                    continue
                stats["chats"] += 1
                if not dry_run:
                    await asyncio.to_thread(neo.delete_chat_graph, cid)
                for paper in analyses:
                    pid = str(paper.id)
                    canon_ents, alias_rows, lookup = canonicalize_entities(paper.entities or {})
                    raw_triples = await get_paper_triples(
                        db, pid, chat_id=cid, supported_only=False
                    )
                    triple_dicts = [
                        {
                            "subject": t.subject,
                            "relation": t.relation,
                            "object": t.object,
                            "confidence": t.confidence,
                            "faithfulness_score": t.faithfulness_score,
                            "is_supported": t.is_supported,
                            "rejected_reason": t.rejected_reason,
                        }
                        for t in raw_triples
                    ]
                    canon_triples = canonicalize_triples(triple_dicts, lookup)
                    supported = [t for t in canon_triples if t.get("is_supported") is True]
                    stats["papers"] += 1
                    stats["aliases"] += len(alias_rows)
                    stats["triples"] += len(canon_triples)
                    if not dry_run:
                        await update_paper_analysis(db, pid, chat_id=cid, entities=canon_ents)
                        if alias_rows:
                            await save_entity_aliases(db, cid, alias_rows)
                        if canon_triples:
                            await save_triples(db, pid, cid, canon_triples)
                        await asyncio.to_thread(
                            builder.build_sync,
                            cid,
                            pid,
                            clean_paper_title(str(paper.filename)),
                            canon_ents,
                            supported,
                            lookup,
                        )
    finally:
        close_neo4j_driver()
        await dispose_engine()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonicalize existing AMARIS chats and graphs.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Report counts without modifying data."
    )
    args = parser.parse_args()
    result = asyncio.run(backfill_canonicalization(dry_run=args.dry_run))
    print(f"[CANONICALIZE] dry_run={args.dry_run} stats={result}")


if __name__ == "__main__":
    main()
