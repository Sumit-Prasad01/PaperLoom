"""Shared stage-runner helpers: fingerprinting, chunk loading, checkpoints, and reloaders."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from src.paperloom.database.engine import AsyncSessionLocal
from src.paperloom.database.repos.jobs import (
    finish_job_stage,
    is_job_cancelled,
    start_job_stage,
)
from src.paperloom.database.repos.papers import get_paper_analysis
from src.paperloom.database.repos.triples import get_paper_triples
from src.paperloom.domain.prompts import PROMPT_VERSIONS
from src.paperloom.rag.vector_store import scroll_chunks
from src.paperloom.utils.logger import get_logger
from src.paperloom.utils.observability import begin_stage_usage, end_stage_usage

logger = get_logger(__name__)
T = TypeVar("T")


class JobCancelledError(RuntimeError):
    """Raised cooperatively when cancel is requested between stages."""


def compute_fingerprint(paper_ids: list[str], model: str, scope: str = "paper") -> str:
    payload = {
        "scope": scope,
        "paper_ids": sorted(str(p) for p in paper_ids),
        "model": model,
        "prompts": PROMPT_VERSIONS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def fetch_paper_chunks_sync(
    chat_id: str, paper_id: str
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Paginate and sort ALL Qdrant chunks for one paper via public `scroll_chunks` (F-18)."""
    docs = scroll_chunks(chat_id, paper_id=paper_id, exclude_community=False, max_docs=5000)
    rich_chunks: list[dict[str, Any]] = []
    for idx, doc in enumerate(docs):
        text = str(doc.page_content or "").strip()
        meta = dict(doc.metadata or {})
        if not text:
            continue
        rich_chunks.append(
            {
                "text": text,
                "section": str(meta.get("section") or "body").lower(),
                "page": meta.get("page_number") or (int(meta.get("page", 0)) + 1),
                "chunk_id": str(meta.get("chunk_id") or f"{paper_id}:idx:{idx}"),
                "start_char": int(meta.get("start_char") or 0),
                "type": str(meta.get("type") or "text"),
            }
        )
    rich_chunks.sort(key=lambda c: (int(c["page"] or 0), c["start_char"], c["chunk_id"]))
    sec_buckets: dict[str, list[str]] = {}
    for ch in rich_chunks:
        sec_buckets.setdefault(ch["section"], []).append(ch["text"])
    return {k: "\n".join(v) for k, v in sec_buckets.items()}, rich_chunks


async def check_cancelled(job_id: str | None) -> None:
    if not job_id:
        return
    try:
        async with AsyncSessionLocal() as db:
            if await is_job_cancelled(db, job_id):
                raise JobCancelledError("Analysis cancelled by user.")
    except JobCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[ANALYSIS] cancel check failed for job={job_id}: {exc}")


async def run_stage(
    *,
    job_id: str | None,
    chat_id: str,
    paper_id: str | None,
    stage_name: str,
    fingerprint: str,
    completed: set[tuple[str | None, str]],
    force: bool,
    fn: Callable[[], Coroutine[Any, Any, T]],
    on_skip: Callable[[], Coroutine[Any, Any, T]],
    non_fatal: bool = False,
    output_pointer: str | None = None,
    failed_stages: list[str] | None = None,
) -> T | None:
    await check_cancelled(job_id)
    if not force and (paper_id, stage_name) in completed:
        logger.info(f"[STAGE SKIP] {stage_name} paper_id={paper_id}")
        return await on_skip()

    stage_id: str | None = None
    if job_id:
        async with AsyncSessionLocal() as db:
            row = await start_job_stage(
                db, job_id, chat_id, stage_name, paper_id=paper_id, fingerprint=fingerprint
            )
            stage_id = str(row.id)

    tok = begin_stage_usage()
    t0 = time.perf_counter()
    try:
        result = await fn()
        dur_ms = int((time.perf_counter() - t0) * 1000)
        usage = end_stage_usage(tok)
        if stage_id:
            async with AsyncSessionLocal() as db:
                await finish_job_stage(
                    db,
                    stage_id,
                    "succeeded",
                    duration_ms=dur_ms,
                    output_pointer=output_pointer,
                    model_name=usage.get("model_name"),
                    input_tokens=usage.get("input_tokens"),
                    output_tokens=usage.get("output_tokens"),
                    total_tokens=usage.get("total_tokens"),
                )
        return result
    except JobCancelledError:
        end_stage_usage(tok)
        if stage_id:
            async with AsyncSessionLocal() as db:
                await finish_job_stage(db, stage_id, "cancelled")
        raise
    except Exception as exc:
        dur_ms = int((time.perf_counter() - t0) * 1000)
        usage = end_stage_usage(tok)
        logger.warning(f"[STAGE FAIL] {stage_name} paper_id={paper_id}: {exc}")
        if stage_id:
            async with AsyncSessionLocal() as db:
                await finish_job_stage(
                    db,
                    stage_id,
                    "failed",
                    duration_ms=dur_ms,
                    error=str(exc),
                    model_name=usage.get("model_name"),
                    input_tokens=usage.get("input_tokens"),
                    output_tokens=usage.get("output_tokens"),
                    total_tokens=usage.get("total_tokens"),
                )
        if non_fatal:
            if failed_stages is not None:
                failed_stages.append(stage_name)
            return None
        raise


async def reload_field(pid: str, field: str, default: Any) -> Any:
    async with AsyncSessionLocal() as db:
        row = await get_paper_analysis(db, pid)
        return getattr(row, field, default) if row else default


async def reload_critic(pid: str) -> dict[str, Any]:
    async with AsyncSessionLocal() as db:
        row = await get_paper_analysis(db, pid)
        if not row:
            return {}
        return {
            "refined_summary": row.refined_summary,
            "quality_score": row.quality_score,
            "critic_validated": row.critic_validated,
            "missing_entities": row.missing_entities or [],
            "faithfulness_score": row.faithfulness_score,
            "hallucination_score": row.hallucination_score,
            "hallucinated_sentences": row.hallucinated_sentences or [],
            "sentence_details": row.summary_sentence_support or [],
        }


async def reload_triples(pid: str, supported_only: bool) -> list[dict[str, Any]]:
    async with AsyncSessionLocal() as db:
        return await get_paper_triples(db, pid, supported_only=supported_only)


async def reload_gaps(pid: str) -> dict[str, Any]:
    async with AsyncSessionLocal() as db:
        row = await get_paper_analysis(db, pid)
        if not row:
            return {}
        return {
            "missing_edges": row.missing_edges or [],
            "research_gaps": row.research_gaps or [],
            "future_directions": row.future_directions or [],
            "novelty_score": row.novelty_score,
        }


async def noop_bool() -> bool:
    return True


async def noop_int() -> int:
    return 0


async def noop_dict() -> dict[str, Any]:
    return {}
