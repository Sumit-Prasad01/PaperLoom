"""Backfill metadata.paper_id on legacy Qdrant points safely (ingest-then-delete, H-25)."""

from __future__ import annotations

import argparse
import asyncio
import os
from collections import defaultdict

from qdrant_client.models import PointIdsList

from src.research_intelligence_system.constants import BASE_DIR
from src.research_intelligence_system.database.database import AsyncSessionLocal, dispose_engine
from src.research_intelligence_system.database.paper_repository import get_chat_analyses
from src.research_intelligence_system.pipeline.ingest import ingest_pdf
from src.research_intelligence_system.rag.vector_store import _store, active_collection_name
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.text_utils import clean_paper_title

logger = get_logger(__name__)


def _scan_legacy_points() -> dict[str, list[str]]:
    col = active_collection_name()
    by_chat: dict[str, list[str]] = defaultdict(list)
    offset = None
    while True:
        points, offset = _store.client.scroll(
            collection_name=col,
            limit=500,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break
        for pt in points:
            meta = (pt.payload or {}).get("metadata") or {}
            if not meta.get("paper_id"):
                cid = str(meta.get("chat_id") or "")
                by_chat[cid].append(str(pt.id))
        if offset is None:
            break
    return dict(by_chat)


async def backfill(dry_run: bool = False) -> None:
    col = active_collection_name()
    try:
        legacy = _scan_legacy_points()
        if not legacy:
            print(f"No legacy Qdrant points missing metadata.paper_id in '{col}'.")
            return

        print(
            f"Found {sum(len(v) for v in legacy.values())} legacy points across {len(legacy)} chat(s)."
        )
        for chat_id, point_ids in legacy.items():
            if not chat_id:
                logger.warning(f"[BACKFILL] skipping {len(point_ids)} points without chat_id")
                continue
            async with AsyncSessionLocal() as db:
                analyses = await get_chat_analyses(db, chat_id)

            chat_dir = os.path.join(BASE_DIR, chat_id)

            def _find_resolvable(_analyses: list = analyses, _chat_dir: str = chat_dir) -> list:
                return [
                    a for a in _analyses if os.path.isfile(os.path.join(_chat_dir, str(a.filename)))
                ]

            resolvable = await asyncio.to_thread(_find_resolvable)
            if not resolvable:
                msg = f"Legacy chat {chat_id} ({len(point_ids)} points): PDFs missing on disk; re-upload recommended."
                logger.warning(f"[BACKFILL] {msg}")
                print(f"[SKIP] {msg}")
                continue
            if dry_run:
                print(
                    f"[DRY-RUN] Would re-ingest {len(resolvable)} PDF(s) for chat {chat_id} "
                    f"then delete {len(point_ids)} legacy points."
                )
                continue

            # Ingest BEFORE deleting legacy points so a failure never loses indexed data (H-25)
            for paper in resolvable:
                pdf_path = os.path.join(chat_dir, str(paper.filename))
                await ingest_pdf(
                    chat_id=chat_id,
                    pdf_path=pdf_path,
                    db=None,
                    paper_id=str(paper.id),
                    source_filename=clean_paper_title(str(paper.filename)),
                )
            _store.client.delete(
                collection_name=col,
                points_selector=PointIdsList(points=list(point_ids)),
            )
            print(
                f"[BACKFILLED] chat={chat_id} papers={len(resolvable)} removed_legacy={len(point_ids)}"
            )
    finally:
        await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill metadata.paper_id in Qdrant")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    asyncio.run(backfill(dry_run=args.dry_run))


if __name__ == "__main__":
    main()
