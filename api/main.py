"""PaperLoom FastAPI entrypoint: unified lifespan with Postgres SKIP LOCKED job runner."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from api.router import router
from src.paperloom.config.settings import settings, validate_startup_security
from src.paperloom.database.engine import dispose_engine
from src.paperloom.infra.executors import shutdown_executors
from src.paperloom.infra.ollama_client import ollama_client
from src.paperloom.knowledge_graph.store import close_neo4j_driver, ensure_neo4j_schema
from src.paperloom.pipeline.job_runner import run_job_loop
from src.paperloom.rag.vector_store import close_qdrant_client
from src.paperloom.services.redis_service import close_redis, get_redis
from src.paperloom.utils.logger import configure_logging, get_logger
from src.paperloom.utils.observability import (
    chat_id_var,
    paper_id_var,
    request_id_var,
    user_id_var,
)

logger = get_logger(__name__)
_LOOP = "uvloop" if sys.platform != "win32" else "asyncio"
_SESSION_PATH_RE = re.compile(r"(/auth/session/)[^/]+")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    validate_startup_security(settings)
    logger.info("Starting up PaperLoom API …")
    await get_redis()

    if os.getenv("PAPERLOOM_DISABLE_JOB_RUNNER") != "1":
        try:
            await asyncio.to_thread(ensure_neo4j_schema)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[STARTUP] Neo4j schema init skipped: {exc}")

    if (
        os.getenv("PAPERLOOM_API_PREWARM_OLLAMA") == "1"
        and os.getenv("PAPERLOOM_DISABLE_PREWARM") != "1"
    ):
        prewarm = asyncio.create_task(ollama_client.check_health(timeout_s=5.0))
        prewarm.add_done_callback(
            lambda t: logger.debug(f"[PREWARM] done err={t.exception()}") if t.exception() else None
        )

    stop_event = asyncio.Event()
    runner_task: asyncio.Task[None] | None = None
    if os.getenv("PAPERLOOM_DISABLE_JOB_RUNNER") != "1":
        runner_task = asyncio.create_task(run_job_loop(stop_event), name="paperloom-job-runner")

    logger.info("PaperLoom API ready.")
    try:
        yield
    finally:
        logger.info("Shutting down PaperLoom API …")
        stop_event.set()
        if runner_task is not None:
            with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                await asyncio.wait_for(runner_task, timeout=10.0)
            if not runner_task.done():
                runner_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await runner_task
        await ollama_client.aclose()
        await close_redis()
        await dispose_engine()
        close_qdrant_client()
        close_neo4j_driver()
        shutdown_executors()


def create_app() -> FastAPI:
    if settings.is_production:
        validate_startup_security(settings)

    app = FastAPI(
        title="PaperLoom API",
        version="4.1.0",
        lifespan=lifespan,
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None if settings.is_production else "/redoc",
        openapi_url=None if settings.is_production else "/openapi.json",
    )

    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.FRONTEND_ORIGIN_URL],
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def _timing(request: Request, call_next):
        raw_req_id = (request.headers.get("X-Request-ID") or "").strip()
        req_id = raw_req_id if _REQUEST_ID_RE.fullmatch(raw_req_id) else uuid.uuid4().hex
        t_req = request_id_var.set(req_id)
        t_usr = user_id_var.set(None)
        t_chat = chat_id_var.set(None)
        t_paper = paper_id_var.set(None)
        t0 = time.perf_counter()
        try:
            res = await call_next(request)
        finally:
            request_id_var.reset(t_req)
            user_id_var.reset(t_usr)
            chat_id_var.reset(t_chat)
            paper_id_var.reset(t_paper)
        ms = round((time.perf_counter() - t0) * 1000)
        res.headers["X-Request-ID"] = req_id
        res.headers["X-Response-Time-Ms"] = str(ms)
        res.headers.setdefault("X-Content-Type-Options", "nosniff")
        res.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        res.headers.setdefault("X-Frame-Options", "DENY")
        res.headers.setdefault(
            "Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'"
        )
        if settings.is_production:
            res.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        safe_path = _SESSION_PATH_RE.sub(r"\1[redacted]", request.url.path)
        t_log = request_id_var.set(req_id)
        try:
            logger.info(f"{request.method} {safe_path} -> {res.status_code} ({ms}ms)")
        finally:
            request_id_var.reset(t_log)
        return res

    @app.exception_handler(Exception)
    async def _err(request: Request, exc: Exception):
        safe_path = _SESSION_PATH_RE.sub(r"\1[redacted]", request.url.path)
        logger.exception(f"Unhandled: {safe_path}")
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    app.include_router(router)
    return app


app = create_app()

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        workers=1,
        loop=_LOOP,
        http="httptools",
    )
