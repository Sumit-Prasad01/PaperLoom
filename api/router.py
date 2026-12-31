"""Main API router mounting all sub-routers under /api/v1."""

from __future__ import annotations

from fastapi import APIRouter

from api.auth_router import router as auth_router
from api.chat_router import router as chat_router
from api.export_router import router as export_router
from api.graph_router import router as graph_router
from api.health_router import router as health_router
from api.paper_router import router as paper_router

router = APIRouter(prefix="/api/v1")

router.include_router(auth_router)
router.include_router(chat_router)
router.include_router(graph_router)
router.include_router(paper_router)
router.include_router(export_router)
router.include_router(health_router)
