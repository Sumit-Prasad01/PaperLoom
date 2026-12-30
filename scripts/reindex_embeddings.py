"""Re-index Qdrant chunks into the active or target model-scoped collection (C-07 fix)."""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    from src.research_intelligence_system.config.settings import settings
    from src.research_intelligence_system.rag.chunking import prepend_contextual_header
    from src.research_intelligence_system.rag.vector_store import (
        OllamaEmbeddings,
        active_collection_name,
        active_embedding_dim,
        active_embedding_model,
        collection_name_for_model,
    )

    parser = argparse.ArgumentParser(description="Re-index Qdrant chunks with Ollama embeddings.")
    parser.add_argument("--source-collection", default=active_collection_name())
    parser.add_argument("--target-collection", default="")
    parser.add_argument("--model", default=active_embedding_model())
    parser.add_argument("--dim", type=int, default=active_embedding_dim())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams

    settings.OLLAMA_EMBEDDING_MODEL = args.model
    settings.EMBEDDING_MODEL_NAME = args.model
    settings.EMBEDDING_DIM = args.dim

    target_name = args.target_collection or collection_name_for_model(
        args.source_collection.split("__")[0], args.model
    )

    client = QdrantClient(url=settings.QDRANT_URL, timeout=30)
    try:
        points = []
        offset = None
        while True:
            batch, offset = client.scroll(
                collection_name=args.source_collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None:
                break

        print(
            f"Loaded {len(points)} point(s) from '{args.source_collection}' "
            f"-> target '{target_name}' (model={args.model}, dim={args.dim})"
        )
        if args.dry_run or not points:
            print("Dry-run complete (no vectors written).")
            return

        existing = {c.name for c in client.get_collections().collections}
        if target_name in existing and args.recreate:
            client.delete_collection(target_name)
            existing.remove(target_name)
        if target_name not in existing:
            client.create_collection(
                collection_name=target_name,
                vectors_config=VectorParams(size=args.dim, distance=Distance.COSINE),
            )
            for field in ("metadata.chat_id", "metadata.paper_id"):
                client.create_payload_index(
                    collection_name=target_name,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )

        t0 = time.monotonic()
        embedder = OllamaEmbeddings(model_name=args.model, batch_size=args.batch_size)
        for start in range(0, len(points), args.batch_size):
            chunk = points[start : start + args.batch_size]
            texts = [
                prepend_contextual_header(
                    str((p.payload or {}).get("page_content") or ""),
                    (p.payload or {}).get("metadata") or {},
                )
                if settings.CONTEXTUAL_CHUNK_HEADERS
                else str((p.payload or {}).get("page_content") or "")
                for p in chunk
            ]
            vecs = embedder.embed_documents(texts)
            upserts = []
            for p, v in zip(chunk, vecs, strict=True):
                payload = dict(p.payload or {})
                meta = dict(payload.get("metadata") or {})
                meta["embedding_model"] = embedder.model_name
                payload["metadata"] = meta
                upserts.append(PointStruct(id=str(p.id or uuid.uuid4()), vector=v, payload=payload))
            client.upsert(collection_name=target_name, points=upserts)

        print(
            f"Re-indexed {len(points)} point(s) into '{target_name}' in {time.monotonic() - t0:.1f}s"
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
