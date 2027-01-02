"""In-process PostgreSQL job runner (FOR UPDATE SKIP LOCKED + heartbeat recovery, F-04/F-07).

Runs inside the FastAPI lifespan by default so ResourceCoordinator truly serializes all GPU/Ollama
work in one process. Also runnable standalone via `python -m src.paperloom.pipeline.job_runner`.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import os
import socket
import time
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.constants import (
    BASE_DIR,
    JOB_HEARTBEAT_SEC,
    JOB_POLL_INTERVAL_SEC,
    JOB_STALE_SECONDS,
)
from src.paperloom.database.engine import AsyncSessionLocal, dispose_engine
from src.paperloom.database.repos.jobs import (
    claim_next_job,
    finish_job,
    get_job,
    heartbeat_job,
    mark_job_running,
    recover_stale_jobs,
)
from src.paperloom.infra.executors import shutdown_executors
from src.paperloom.infra.ollama_client import ollama_client
from src.paperloom.infra.resources import coordinator
from src.paperloom.knowledge_graph.store import close_neo4j_driver, ensure_neo4j_schema
from src.paperloom.pipeline.analysis_runner import JobCancelledError, run_full_analysis
from src.paperloom.pipeline.ingest import ingest_pdf
from src.paperloom.rag.vector_store import close_qdrant_client
from src.paperloom.services import redis_service
from src.paperloom.utils.logger import get_logger
from src.paperloom.utils.observability import chat_id_var, paper_id_var

logger = get_logger(__name__)


def worker_identity() -> str:
    """Hostname-only identifier (never embeds PID so restarts recover cleanly, F-07)."""
    return socket.gethostname()[:100] or "paperloom-node"


def _release_stage_vram() -> None:
    try:
        coordinator.release("reranker")
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[RUNNER] reranker release skipped: {exc}")
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[RUNNER] CUDA cache clear skipped: {exc}")


async def signal_job_cancel(job_id: str) -> None:
    """Best-effort Redis cancellation hint complementing Postgres jobs.cancel_requested."""
    try:
        r = await redis_service.get_redis()
        await r.setex(f"job:cancel:{job_id}", 3600, "1")
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[RUNNER] Redis cancel hint skipped for {job_id}: {exc}")


async def _heartbeat_loop(job_id: str) -> None:
    while True:
        await asyncio.sleep(JOB_HEARTBEAT_SEC)
        try:
            async with AsyncSessionLocal() as hb_db:
                await heartbeat_job(hb_db, job_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[RUNNER] heartbeat failed job_id={job_id}: {exc}")


def _public_job_error(error: Exception | str) -> str:
    return "Job failed. Check server logs for details." if settings.is_production else str(error)


def _resolve_ingest_path(chat_id: str, file_path: str) -> str:
    if not file_path or "\x00" in file_path or not chat_id or "\x00" in str(chat_id):
        raise ValueError("Invalid ingest file path.")
    base_real = os.path.realpath(BASE_DIR)
    chat_dir = os.path.realpath(os.path.join(base_real, str(chat_id)))
    resolved = os.path.realpath(file_path)
    try:
        in_base = os.path.commonpath([base_real, chat_dir]) == base_real
        in_chat = os.path.commonpath([chat_dir, resolved]) == chat_dir
    except ValueError as exc:
        raise ValueError("Ingest file path escapes chat directory.") from exc
    if not in_base or chat_dir == base_real:
        raise ValueError("Invalid chat directory for ingest.")
    if not in_chat or resolved == chat_dir:
        raise ValueError("Ingest file path escapes chat directory.")
    return resolved


async def ingest_paper(
    job_id: str, worker_id: str | None = None, *, claimed: bool = False
) -> dict[str, Any]:
    wid = worker_id or worker_identity()
    async with AsyncSessionLocal() as db:
        job = await get_job(db, job_id) if claimed else await mark_job_running(db, job_id, wid)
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
        safe_file_path = _resolve_ingest_path(chat_id, file_path)
        async with AsyncSessionLocal() as db:
            paper_id = await ingest_pdf(
                chat_id,
                safe_file_path,
                db=db,
                paper_id=reserved_paper_id,
                source_filename=source_filename,
                file_hash=file_hash,
                cleanup_on_failure=True,
            )
        paper_id_var.set(paper_id)
        dur_ms = int((time.perf_counter() - t0) * 1000)
        async with AsyncSessionLocal() as db:
            await finish_job(
                db, job_id, "succeeded", result={"paper_id": paper_id}, duration_ms=dur_ms
            )
        logger.info(f"[RUNNER] ingest succeeded job_id={job_id} paper_id={paper_id} ({dur_ms}ms)")
        return {"status": "succeeded", "job_id": job_id, "paper_id": paper_id}
    except Exception as exc:
        dur_ms = int((time.perf_counter() - t0) * 1000)
        logger.exception(f"[RUNNER] ingest failed job_id={job_id}: {exc}")
        public_err = _public_job_error(exc)
        async with AsyncSessionLocal() as err_db:
            await finish_job(err_db, job_id, "failed", error=public_err, duration_ms=dur_ms)
        return {"status": "failed", "job_id": job_id, "error": public_err}
    finally:
        hb_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await hb_task
        paper_id_var.set(None)
        chat_id_var.reset(chat_tok)


async def run_analysis(
    job_id: str, worker_id: str | None = None, *, claimed: bool = False
) -> dict[str, Any]:
    wid = worker_id or worker_identity()
    async with AsyncSessionLocal() as db:
        job = await get_job(db, job_id) if claimed else await mark_job_running(db, job_id, wid)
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
        raw_status = str(res.get("status") or "succeeded")
        final_status = (
            raw_status if raw_status in ("failed", "partial", "succeeded") else "succeeded"
        )
        if err_text and settings.is_production:
            logger.error(f"[RUNNER] analysis errors job_id={job_id}: {err_text}")
        public_err = _public_job_error(err_text) if err_text else None
        async with AsyncSessionLocal() as db:
            await finish_job(
                db,
                job_id,
                final_status,
                result={"succeeded": res.get("succeeded", []), "errors": errors},
                error=public_err,
                duration_ms=dur_ms,
            )
        logger.info(
            f"[RUNNER] analysis finished job_id={job_id} status={final_status} ({dur_ms}ms)"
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
        logger.exception(f"[RUNNER] analysis failed job_id={job_id}: {exc}")
        public_err = _public_job_error(exc)
        async with AsyncSessionLocal() as err_db:
            await finish_job(err_db, job_id, "failed", error=public_err, duration_ms=dur_ms)
        return {"status": "failed", "job_id": job_id, "error": public_err}
    finally:
        hb_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await hb_task
        _release_stage_vram()
        chat_id_var.reset(chat_tok)


async def dispatch_job(
    job_id: str, job_type: str, worker_id: str | None = None, *, claimed: bool = False
) -> dict[str, Any]:
    if job_type == "ingest":
        return await ingest_paper(job_id, worker_id=worker_id, claimed=claimed)
    if job_type == "analyze":
        return await run_analysis(job_id, worker_id=worker_id, claimed=claimed)
    raise ValueError(f"Unknown job_type: {job_type}")


async def recover_orphaned_jobs() -> int:
    async with AsyncSessionLocal() as db:
        recovered = await recover_stale_jobs(db, stale_seconds=JOB_STALE_SECONDS)
    if recovered:
        logger.warning(f"[RUNNER] recovered {recovered} stale job(s) on startup")
    return recovered


async def run_job_loop(
    stop_event: asyncio.Event,
    *,
    poll_interval: float = JOB_POLL_INTERVAL_SEC,
    worker_id: str | None = None,
) -> None:
    """Single-lane Postgres FOR UPDATE SKIP LOCKED loop running inside FastAPI lifespan."""
    wid = worker_id or worker_identity()
    logger.info(f"[RUNNER] started Postgres job loop id={wid}")
    await recover_orphaned_jobs()
    while not stop_event.is_set():
        try:
            async with AsyncSessionLocal() as db:
                job = await claim_next_job(db, wid)
            if job is None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=poll_interval)
                except TimeoutError:
                    continue
                break
            await dispatch_job(str(job.id), str(job.job_type), worker_id=wid, claimed=True)
        except asyncio.CancelledError:
            break
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[RUNNER] poll error: {exc}")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=1.0)
    logger.info("[RUNNER] stopped Postgres job loop.")


async def _run_standalone() -> None:
    stop_event = asyncio.Event()
    try:
        ensure_neo4j_schema()
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[RUNNER] Neo4j schema init skipped: {exc}")
    try:
        await run_job_loop(stop_event)
    finally:
        await ollama_client.aclose()
        await redis_service.close_redis()
        await dispose_engine()
        close_qdrant_client()
        close_neo4j_driver()
        shutdown_executors()


def main() -> None:
    parser = argparse.ArgumentParser(description="PaperLoom Postgres job runner")
    parser.add_argument("--worker-only", action="store_true", help="Run standalone job loop")
    _args = parser.parse_args()
    asyncio.run(_run_standalone())


if __name__ == "__main__":
    main()
