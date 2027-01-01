"""SQLAlchemy 2.0 Mapped[] schema re-export facade (single source of truth, Alembic-managed)."""

from __future__ import annotations

from src.paperloom.database.models_core import (
    Base as Base,
)
from src.paperloom.database.models_core import (
    Chat as Chat,
)
from src.paperloom.database.models_core import (
    Message as Message,
)
from src.paperloom.database.models_core import (
    PaperAnalysis as PaperAnalysis,
)
from src.paperloom.database.models_core import (
    PaperFigure as PaperFigure,
)
from src.paperloom.database.models_core import (
    PaperReference as PaperReference,
)
from src.paperloom.database.models_core import (
    PaperTable as PaperTable,
)
from src.paperloom.database.models_core import (
    User as User,
)
from src.paperloom.database.models_core import (
    _utcnow as _utcnow,
)
from src.paperloom.database.models_pipeline import (
    EntityAlias as EntityAlias,
)
from src.paperloom.database.models_pipeline import (
    GraphSnapshot as GraphSnapshot,
)
from src.paperloom.database.models_pipeline import (
    Job as Job,
)
from src.paperloom.database.models_pipeline import (
    JobStage as JobStage,
)
from src.paperloom.database.models_pipeline import (
    KnowledgeTriple as KnowledgeTriple,
)
from src.paperloom.database.models_pipeline import (
    LiteratureReview as LiteratureReview,
)
from src.paperloom.database.models_pipeline import (
    PaperComparison as PaperComparison,
)

__all__ = [
    "Base",
    "Chat",
    "EntityAlias",
    "GraphSnapshot",
    "Job",
    "JobStage",
    "KnowledgeTriple",
    "LiteratureReview",
    "Message",
    "PaperAnalysis",
    "PaperComparison",
    "PaperFigure",
    "PaperReference",
    "PaperTable",
    "User",
]
