"""Health & readiness check endpoints (includes live Ollama check, no Tavily)."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.database.database import check_db_health
from src.research_intelligence_system.infra.ollama_client import ollama_client
from src.research_intelligence_system.infra.resources import get_gpu_memory_info
from src.research_intelligence_system.knowledge_graph.neo4j_service import check_neo4j_health
from src.research_intelligence_system.rag.vector_store import check_qdrant_health
from src.research_intelligence_system.services.redis_service import check_redis_health

router = APIRouter(tags=["health"])


async def _readiness_payload() -> tuple[bool, dict[str, Any]]:
    db_ok, redis_ok, qdrant_ok, neo4j_ok, ollama_info, gpu_info = await asyncio.gather(
        check_db_health(),
        check_redis_health(),
        check_qdrant_health(),
        check_neo4j_health(),
        ollama_client.check_models(),
        asyncio.to_thread(get_gpu_memory_info),
    )
    reachable = bool(ollama_info.get("reachable"))
    missing = list(ollama_info.get("missing_models") or [])
    ollama_ok = reachable and not missing
    ollama_status = "unreachable" if not reachable else ("missing_models" if missing else "ok")
    all_ok = bool(db_ok and redis_ok and qdrant_ok and neo4j_ok and ollama_ok)
    ollama_payload: dict[str, Any] = {
        "status": ollama_status,
        "model": settings.OLLAMA_MODEL,
        "vlm_model": settings.OLLAMA_VLM_MODEL,
        "embedding_model": settings.OLLAMA_EMBEDDING_MODEL,
        "available_models": list(ollama_info.get("available_models") or []),
        "missing_models": missing,
    }
    if ollama_info.get("warning"):
        ollama_payload["warning"] = str(ollama_info["warning"])
    return all_ok, {
        "status": "ok" if all_ok else "degraded",
        "database": "ok" if db_ok else "unreachable",
        "postgresql": "ok" if db_ok else "unreachable",
        "redis": "ok" if redis_ok else "unreachable",
        "qdrant": "ok" if qdrant_ok else "unreachable",
        "neo4j": "ok" if neo4j_ok else "unreachable",
        "ollama": ollama_payload,
        "reranker": settings.RERANKER_MODEL_NAME,
        "gpu": gpu_info,
    }


@router.get("/health/live")
async def health_live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
async def health_ready() -> JSONResponse:
    all_ok, payload = await _readiness_payload()
    return JSONResponse(status_code=200 if all_ok else 503, content=payload)


@router.get("/health")
async def health() -> dict[str, Any]:
    _, payload = await _readiness_payload()
    return payload
