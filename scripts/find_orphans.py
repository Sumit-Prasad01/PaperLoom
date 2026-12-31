"""List (and optionally delete) Neo4j chat namespaces whose PostgreSQL chat is missing."""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any

from sqlalchemy import select

from src.research_intelligence_system.database.database import AsyncSessionLocal, dispose_engine
from src.research_intelligence_system.database.models import Chat
from src.research_intelligence_system.knowledge_graph.neo4j_service import (
    Neo4jService,
    close_neo4j_driver,
)


async def find_orphan_chats(delete_orphans: bool = False) -> list[str]:
    try:
        neo4j = Neo4jService()
        graph_chats = set(neo4j.list_chat_ids())
        if not graph_chats:
            print("No chat namespaces found in Neo4j.")
            return []

        async with AsyncSessionLocal() as db:
            result: Any = await db.execute(select(Chat.id).where(Chat.is_deleted.is_(False)))
            active_chats = {str(row[0]) for row in result.all()}

        orphans = sorted(graph_chats - active_chats)
        if not orphans:
            print("No orphaned Neo4j chat namespaces found.")
            return []

        failed = 0
        print(f"Found {len(orphans)} orphaned Neo4j chat namespace(s):")
        for cid in orphans:
            print(f"  - {cid}")
            if delete_orphans:
                if neo4j.delete_chat_graph(cid):
                    print(f"    deleted {cid}")
                else:
                    print(f"    FAILED to delete {cid}", file=sys.stderr)
                    failed += 1
        if failed:
            sys.exit(1)
        return orphans
    finally:
        await dispose_engine()
        close_neo4j_driver()


def main() -> None:
    parser = argparse.ArgumentParser(description="Find orphaned Neo4j chat graphs")
    parser.add_argument("--delete", action="store_true")
    args = parser.parse_args()
    asyncio.run(find_orphan_chats(delete_orphans=args.delete))


if __name__ == "__main__":
    main()
