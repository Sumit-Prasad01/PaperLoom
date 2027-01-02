"""Durable Postgres job queue repository (FOR UPDATE SKIP LOCKED + heartbeat recovery)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import or_, select, update
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.database.models import Job, JobStage, PaperAnalysis


def _utcnow() -> datetime:
    return datetime.now(UTC)


async def create_job(
    db: AsyncSession,
    chat_id: str,
    job_type: str,
    *,
    paper_id: str | None = None,
    payload: dict[str, Any] | None = None,
    max_attempts: int = 3,
) -> Job:
    job = Job(
        chat_id=uuid.UUID(str(chat_id)),
        paper_id=uuid.UUID(str(paper_id)) if paper_id else None,
        job_type=job_type,
        status="queued",
        payload=dict(payload or {}),
        max_attempts=max_attempts,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)
    return job


async def get_job(db: AsyncSession, job_id: str) -> Job | None:
    return (
        await db.execute(select(Job).where(Job.id == uuid.UUID(str(job_id))))
    ).scalar_one_or_none()


async def get_latest_job(db: AsyncSession, chat_id: str, job_type: str) -> Job | None:
    stmt = (
        select(Job)
        .where(Job.chat_id == uuid.UUID(str(chat_id)), Job.job_type == job_type)
        .order_by(Job.created_at.desc())
        .limit(1)
    )
    return (await db.execute(stmt)).scalar_one_or_none()


async def get_latest_jobs_for_chats(
    db: AsyncSession, chat_ids: list[str], job_type: str
) -> dict[str, Job]:
    if not chat_ids:
        return {}
    uuids = [uuid.UUID(str(c)) for c in chat_ids]
    stmt = (
        select(Job)
        .ext(postgresql.distinct_on(Job.chat_id))
        .where(Job.chat_id.in_(uuids), Job.job_type == job_type)
        .order_by(Job.chat_id.asc(), Job.created_at.desc())
    )
    out: dict[str, Job] = {}
    for job in (await db.execute(stmt)).scalars().all():
        cid = str(job.chat_id)
        if cid not in out:
            out[cid] = job
    return out


async def get_active_job(db: AsyncSession, chat_id: str, job_type: str) -> Job | None:
    stmt = (
        select(Job)
        .where(
            Job.chat_id == uuid.UUID(str(chat_id)),
            Job.job_type == job_type,
            Job.status.in_(("queued", "running")),
        )
        .order_by(Job.created_at.desc())
        .limit(1)
    )
    return (await db.execute(stmt)).scalar_one_or_none()


async def list_chat_jobs(
    db: AsyncSession, chat_id: str, job_type: str | None = None, limit: int = 20
) -> list[Job]:
    conds: list[Any] = [Job.chat_id == uuid.UUID(str(chat_id))]
    if job_type:
        conds.append(Job.job_type == job_type)
    stmt = select(Job).where(*conds).order_by(Job.created_at.desc()).limit(limit)
    return list((await db.execute(stmt)).scalars().all())


async def claim_next_job(db: AsyncSession, worker_id: str) -> Job | None:
    """Atomically claim the oldest queued job using SELECT ... FOR UPDATE SKIP LOCKED."""
    now = _utcnow()
    stmt = (
        select(Job)
        .where(Job.status == "queued", Job.cancel_requested.is_(False))
        .order_by(Job.created_at.asc())
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    job = (await db.execute(stmt)).scalar_one_or_none()
    if job is None:
        return None
    job.status = "running"
    job.worker_id = worker_id[:100]
    job.attempts = int(job.attempts or 0) + 1
    job.started_at = job.started_at or now
    job.heartbeat_at = now
    job.error = None
    await db.commit()
    await db.refresh(job)
    return job


async def mark_job_running(db: AsyncSession, job_id: str, worker_id: str) -> Job | None:
    """Atomically transition a queued job to running (never double-claims)."""
    now = _utcnow()
    res = await db.execute(
        update(Job)
        .where(Job.id == uuid.UUID(str(job_id)), Job.status == "queued")
        .values(
            status="running",
            worker_id=worker_id[:100],
            attempts=Job.attempts + 1,
            started_at=now,
            heartbeat_at=now,
            error=None,
        )
        .returning(Job)
    )
    job = res.scalar_one_or_none()
    if job is None:
        await db.rollback()
        return None
    await db.commit()
    return job


async def heartbeat_job(db: AsyncSession, job_id: str) -> None:
    await db.execute(
        update(Job)
        .where(Job.id == uuid.UUID(str(job_id)), Job.status == "running")
        .values(heartbeat_at=_utcnow())
    )
    await db.commit()


async def finish_job(
    db: AsyncSession,
    job_id: str,
    status: str,
    *,
    result: dict[str, Any] | None = None,
    error: str | None = None,
    duration_ms: int | None = None,
) -> None:
    now = _utcnow()
    values: dict[str, Any] = {"status": status, "finished_at": now, "heartbeat_at": now}
    if result is not None:
        values["result"] = result
    if error is not None:
        values["error"] = error[:4000]
    if duration_ms is not None:
        values["duration_ms"] = int(duration_ms)
    await db.execute(update(Job).where(Job.id == uuid.UUID(str(job_id))).values(**values))
    await db.commit()


async def request_job_cancel(db: AsyncSession, job_id: str) -> bool:
    res = await db.execute(
        update(Job)
        .where(Job.id == uuid.UUID(str(job_id)), Job.status.in_(("queued", "running")))
        .values(cancel_requested=True)
    )
    await db.commit()
    return bool(getattr(res, "rowcount", 0))


async def is_job_cancelled(db: AsyncSession, job_id: str) -> bool:
    stmt = select(Job.cancel_requested).where(Job.id == uuid.UUID(str(job_id)))
    return bool((await db.execute(stmt)).scalar_one_or_none())


async def start_job_stage(
    db: AsyncSession,
    job_id: str,
    chat_id: str,
    stage_name: str,
    *,
    paper_id: str | None = None,
    fingerprint: str | None = None,
) -> JobStage:
    stage = JobStage(
        job_id=uuid.UUID(str(job_id)),
        chat_id=uuid.UUID(str(chat_id)),
        paper_id=uuid.UUID(str(paper_id)) if paper_id else None,
        stage_name=stage_name,
        fingerprint=fingerprint,
        status="running",
        started_at=_utcnow(),
    )
    db.add(stage)
    await db.commit()
    await db.refresh(stage)
    return stage


async def finish_job_stage(
    db: AsyncSession,
    stage_id: str,
    status: str,
    *,
    duration_ms: int | None = None,
    output_pointer: str | None = None,
    error: str | None = None,
    model_name: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
) -> None:
    values: dict[str, Any] = {"status": status, "finished_at": _utcnow()}
    if duration_ms is not None:
        values["duration_ms"] = int(duration_ms)
    if output_pointer is not None:
        values["output_pointer"] = output_pointer[:255]
    if error is not None:
        values["error"] = error[:4000]
    if model_name is not None:
        values["model_name"] = model_name[:100]
    if input_tokens is not None:
        values["input_tokens"] = int(input_tokens)
    if output_tokens is not None:
        values["output_tokens"] = int(output_tokens)
    if total_tokens is not None:
        values["total_tokens"] = int(total_tokens)
    await db.execute(
        update(JobStage).where(JobStage.id == uuid.UUID(str(stage_id))).values(**values)
    )
    await db.commit()


async def get_job_stages(db: AsyncSession, job_id: str) -> list[dict[str, Any]]:
    stmt = (
        select(JobStage)
        .where(JobStage.job_id == uuid.UUID(str(job_id)))
        .order_by(JobStage.started_at.asc())
    )
    rows = (await db.execute(stmt)).scalars().all()
    return [
        {
            "stage": r.stage_name,
            "paper_id": str(r.paper_id) if r.paper_id else None,
            "status": r.status,
            "duration_ms": r.duration_ms,
            "model_name": r.model_name,
            "input_tokens": r.input_tokens,
            "output_tokens": r.output_tokens,
            "total_tokens": r.total_tokens,
            "output_pointer": r.output_pointer,
            "error": r.error,
        }
        for r in rows
    ]


async def get_completed_stage_keys(
    db: AsyncSession, chat_id: str, fingerprint: str | None = None
) -> set[tuple[str | None, str]]:
    conds: list[Any] = [
        JobStage.chat_id == uuid.UUID(str(chat_id)),
        JobStage.status == "succeeded",
    ]
    if fingerprint:
        conds.append(JobStage.fingerprint == fingerprint)
    stmt = select(JobStage.paper_id, JobStage.stage_name).where(*conds)
    rows = (await db.execute(stmt)).all()
    return {(str(pid) if pid else None, str(stage)) for pid, stage in rows}


async def recover_stale_jobs(db: AsyncSession, stale_seconds: int = 180) -> int:
    """Recover orphaned running jobs purely by heartbeat_at cutoff (never PID-filtered, F-07)."""
    cutoff = _utcnow() - timedelta(seconds=stale_seconds)
    stale_stmt = select(Job.id, Job.chat_id, Job.job_type).where(
        Job.status == "running",
        or_(Job.heartbeat_at.is_(None), Job.heartbeat_at < cutoff),
    )
    stale_rows = (await db.execute(stale_stmt)).all()
    if not stale_rows:
        return 0

    job_ids = [r[0] for r in stale_rows]
    analyze_chat_ids = [r[1] for r in stale_rows if r[2] == "analyze"]

    await db.execute(
        update(Job)
        .where(Job.id.in_(job_ids))
        .values(
            status="failed",
            error="Server restarted while job was running (stale heartbeat).",
            finished_at=_utcnow(),
        )
    )
    if analyze_chat_ids:
        await db.execute(
            update(PaperAnalysis)
            .where(
                PaperAnalysis.chat_id.in_(analyze_chat_ids),
                PaperAnalysis.analysis_status == "running",
            )
            .values(
                analysis_status="failed",
                error_message="Server restarted during analysis.",
                updated_at=_utcnow(),
            )
        )
    await db.commit()
    return len(job_ids)
