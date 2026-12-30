"""Durable Redis + PostgreSQL async background worker.

Fixes:
- Removes `init_db()` (Alembic owns schema).
- Drains & reconciles `amaris:jobs:processing` on startup (H-04).
- Re-enqueues stuck `queued` DB jobs missing from Redis on startup (H-03).
- Short-lived `AsyncSessionLocal()` per operation (M-07).
- Releases reranker VRAM cleanly with logging (no bare `except: pass`).
- Uses `pipeline.ingest.ingest_pdf` and `pipeline.analysis_runner.run_full_analysis`.
- Closes Ollama, Redis, DB, Qdrant, Neo4j, and evolution pool cleanly on shutdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import socket
import time
from typing import Any

from sqlalchemy import select

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import (
    JOB_HEARTBEAT_SEC,
    JOB_STALE_SECONDS,
    WORKER_CONCURRENCY,
)
from src.research_intelligence_system.database.database import AsyncSessionLocal, dispose_engine
from src.research_intelligence_system.database.job_repository import (
    finish_job,
    get_job,
    heartbeat_job,
    mark_job_running,
    recover_stale_jobs,
)
from src.research_intelligence_system.database.models import Job
from src.research_intelligence_system.infra.ollama_client import ollama_client
from src.research_intelligence_system.infra.resources import coordinator
from src.research_intelligence_system.knowledge_graph.graph_evolution_tracker import (
    close_evolution_pool,
)
from src.research_intelligence_system.knowledge_graph.neo4j_service import close_neo4j_driver
from src.research_intelligence_system.pipeline.analysis_runner import (
    JobCancelledError,
    run_full_analysis,
)
from src.research_intelligence_system.pipeline.ingest import ingest_pdf
from src.research_intelligence_system.rag.vector_store import close_qdrant_client
from src.research_intelligence_system.services import redis_service
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import chat_id_var, paper_id_var

logger = get_logger(__name__)

JOB_QUEUE_KEY = "amaris:jobs"
JOB_PROCESSING_KEY = "amaris:jobs:processing"


def _worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


def _release_stage_vram() -> None:
    try:
        coordinator.release("reranker")
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[WORKER] reranker release skipped: {exc}")
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[WORKER] CUDA cache clear skipped: {exc}")


async def enqueue_job(job_id: str, job_type: str) -> None:
    """Push a durable job message onto the Redis queue."""
    r = await redis_service.get_redis()
    msg = json.dumps({"job_id": str(job_id), "job_type": job_type})
    await r.rpush(JOB_QUEUE_KEY, msg)


async def signal_job_cancel(job_id: str) -> None:
    """Set fast Redis cancellation flag for cooperative cancellation."""
    r = await redis_service.get_redis()
    await r.setex(f"job:cancel:{job_id}", 3600, "1")


async def _heartbeat_loop(job_id: str) -> None:
    while True:
        await asyncio.sleep(JOB_HEARTBEAT_SEC)
        try:
            async with AsyncSessionLocal() as hb_db:
                await heartbeat_job(hb_db, job_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[WORKER] heartbeat update failed job_id={job_id}: {exc}")


async def ingest_paper(job_id: str, worker_id: str | None = None) -> dict[str, Any]:
    wid = worker_id or _worker_id()
    async with AsyncSessionLocal() as db:
        job = await mark_job_running(db, job_id, wid)
        if not job:
            existing = await get_job(db, job_id)
            return {"status": existing.status if existing else "missing", "job_id": job_id}
        payload = dict(job.payload or {})
        chat_id = str(job.chat_id)
        file_path = str(payload.get("file_path") or "")
        source_filename = payload.get("source_filename")
        reserved_paper_id = str(job.paper_id) if job.paper_id else payload.get("paper_id")
        file_hash = payload.get("file_hash")

    chat_tok = chat_id_var.set(chat_id)
    hb_task = asyncio.create_task(_heartbeat_loop(job_id))
    t0 = time.perf_counter()
    try:
        async with AsyncSessionLocal() as db:
            paper_id = await ingest_pdf(
                chat_id,
                file_path,
                db=db,
                paper_id=reserved_paper_id,
                source_filename=source_filename,
                file_hash=file_hash,
            )
        paper_id_var.set(paper_id)
        dur_ms = int((time.perf_counter() - t0) * 1000)
        async with AsyncSessionLocal() as db:
            await finish_job(
                db,
                job_id,
                "succeeded",
                result={"paper_id": paper_id},
                duration_ms=dur_ms,
            )
        logger.info(f"[WORKER] ingest succeeded job_id={job_id} paper_id={paper_id} ({dur_ms}ms)")
        return {"status": "succeeded", "job_id": job_id, "paper_id": paper_id}
    except Exception as exc:
        dur_ms = int((time.perf_counter() - t0) * 1000)
        logger.exception(f"[WORKER] ingest failed job_id={job_id}: {exc}")
        async with AsyncSessionLocal() as err_db:
            await finish_job(err_db, job_id, "failed", error=str(exc), duration_ms=dur_ms)
        return {"status": "failed", "job_id": job_id, "error": str(exc)}
    finally:
        hb_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await hb_task
        paper_id_var.set(None)
        chat_id_var.reset(chat_tok)


async def run_analysis(job_id: str, worker_id: str | None = None) -> dict[str, Any]:
    wid = worker_id or _worker_id()
    async with AsyncSessionLocal() as db:
        job = await mark_job_running(db, job_id, wid)
        if not job:
            existing = await get_job(db, job_id)
            return {"status": existing.status if existing else "missing", "job_id": job_id}
        payload = dict(job.payload or {})
        chat_id = str(job.chat_id)
        paper_ids = [str(p) for p in payload.get("paper_ids", [])]
        llm_id = str(payload.get("llm_id") or settings.OLLAMA_MODEL)
        resume = bool(payload.get("resume", True))
        force = bool(payload.get("force", False))

    chat_tok = chat_id_var.set(chat_id)
    hb_task = asyncio.create_task(_heartbeat_loop(job_id))
    t0 = time.perf_counter()
    try:
        res = await run_full_analysis(
            chat_id=chat_id,
            paper_ids=paper_ids,
            llm_id=llm_id,
            job_id=job_id,
            resume=resume,
            force=force,
        )
        dur_ms = int((time.perf_counter() - t0) * 1000)
        errors = res.get("errors") or {}
        err_text = (
            "; ".join(f"{k}: {v}" for k, v in errors.items())
            if isinstance(errors, dict)
            else str(errors)
        )
        final_status = "failed" if res.get("status") == "failed" else "succeeded"
        async with AsyncSessionLocal() as db:
            await finish_job(
                db,
                job_id,
                final_status,
                result={"succeeded": res.get("succeeded", []), "errors": errors},
                error=err_text or None,
                duration_ms=dur_ms,
            )
        logger.info(
            f"[WORKER] analysis finished job_id={job_id} status={final_status} ({dur_ms}ms)"
        )
        return {"status": final_status, "job_id": job_id}
    except JobCancelledError:
        dur_ms = int((time.perf_counter() - t0) * 1000)
        async with AsyncSessionLocal() as db:
            await finish_job(
                db, job_id, "cancelled", error="Cancelled by user.", duration_ms=dur_ms
            )
        return {"status": "cancelled", "job_id": job_id}
    except Exception as exc:
        dur_ms = int((time.perf_counter() - t0) * 1000)
        logger.exception(f"[WORKER] analysis failed job_id={job_id}: {exc}")
        async with AsyncSessionLocal() as err_db:
            await finish_job(err_db, job_id, "failed", error=str(exc), duration_ms=dur_ms)
        return {"status": "failed", "job_id": job_id, "error": str(exc)}
    finally:
        hb_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await hb_task
        _release_stage_vram()
        chat_id_var.reset(chat_tok)


async def dispatch_job_message(raw_msg: str, worker_id: str | None = None) -> dict[str, Any]:
    data = json.loads(raw_msg)
    job_id = str(data["job_id"])
    job_type = str(data["job_type"])
    if job_type == "ingest":
        return await ingest_paper(job_id, worker_id=worker_id)
    if job_type == "analyze":
        return await run_analysis(job_id, worker_id=worker_id)
    raise ValueError(f"Unknown job_type: {job_type}")


async def _reconcile_queues_on_startup() -> int:
    """Drain orphaned items from `amaris:jobs:processing` and re-queue stranded DB `queued` jobs."""
    r = await redis_service.get_redis()
    reconciled = 0

    # 1. Drain processing list left behind by crashed worker (H-04)
    in_flight: list[Any] = list(await r.lrange(JOB_PROCESSING_KEY, 0, -1))
    for raw in in_flight:
        try:
            data = json.loads(raw)
            jid = str(data.get("job_id") or "")
            if jid:
                async with AsyncSessionLocal() as db:
                    job = await get_job(db, jid)
                    if job and job.status in ("queued", "running"):
                        await finish_job(
                            db,
                            jid,
                            "failed",
                            error="Worker restarted while job was in flight.",
                        )
                        reconciled += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[WORKER] processing item reconcile error: {exc}")
        finally:
            await r.lrem(JOB_PROCESSING_KEY, 0, raw)

    # 2. Re-enqueue any DB `queued` jobs missing from Redis queue (H-03)
    queued_raw: list[Any] = list(await r.lrange(JOB_QUEUE_KEY, 0, -1))
    queued_ids: set[str] = set()
    for raw in queued_raw:
        try:
            queued_ids.add(str(json.loads(raw).get("job_id") or ""))
        except json.JSONDecodeError:
            continue

    async with AsyncSessionLocal() as db:
        rows = (await db.execute(select(Job).where(Job.status == "queued"))).scalars().all()
        for job in rows:
            jid = str(job.id)
            if jid not in queued_ids:
                if int(job.attempts or 0) >= int(job.max_attempts or 3):
                    await finish_job(
                        db, jid, "failed", error="Max queue recovery attempts reached."
                    )
                else:
                    await enqueue_job(jid, str(job.job_type))
                    reconciled += 1

    return reconciled


async def startup_worker() -> int:
    """Connect Redis and recover stale/orphaned jobs without recreating DB schema."""
    await redis_service.get_redis()
    wid = _worker_id()
    async with AsyncSessionLocal() as db:
        recovered = await recover_stale_jobs(db, stale_seconds=JOB_STALE_SECONDS, worker_id=wid)
    reconciled = await _reconcile_queues_on_startup()
    if recovered or reconciled:
        logger.warning(f"[WORKER] startup recovered={recovered} reconciled={reconciled}")
    return recovered + reconciled


async def shutdown_worker() -> None:
    await ollama_client.aclose()
    await redis_service.close_redis()
    await dispose_engine()
    close_qdrant_client()
    close_neo4j_driver()
    close_evolution_pool()


async def run_worker_forever(
    concurrency: int = WORKER_CONCURRENCY,
    poll_timeout: int = 2,
    stop_event: asyncio.Event | None = None,
) -> None:
    await startup_worker()
    r = await redis_service.get_redis()
    sem = asyncio.Semaphore(max(1, concurrency))
    wid = _worker_id()
    logger.info(f"[WORKER] started id={wid} concurrency={concurrency}")

    async def _run_and_ack(raw_item: str) -> None:
        try:
            await dispatch_job_message(raw_item, worker_id=wid)
        except Exception as exc:
            logger.exception(f"[WORKER] dispatch error: {exc}")
        finally:
            try:
                await r.lrem(JOB_PROCESSING_KEY, 1, raw_item)
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[WORKER] failed removing processing item: {exc}")
            sem.release()

    tasks: set[asyncio.Task[None]] = set()
    try:
        while stop_event is None or not stop_event.is_set():
            await sem.acquire()
            try:
                raw_item = await r.blmove(
                    JOB_QUEUE_KEY,
                    JOB_PROCESSING_KEY,
                    poll_timeout,
                    "LEFT",
                    "RIGHT",
                )
            except Exception as exc:  # noqa: BLE001
                sem.release()
                logger.warning(f"[WORKER] queue poll error: {exc}")
                await asyncio.sleep(1.0)
                continue

            if not raw_item:
                sem.release()
                continue

            raw_str = raw_item.decode("utf-8") if isinstance(raw_item, bytes) else str(raw_item)
            task = asyncio.create_task(_run_and_ack(raw_str))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        await shutdown_worker()


if __name__ == "__main__":
    asyncio.run(run_worker_forever())
