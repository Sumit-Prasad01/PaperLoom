"""Focused SQLAlchemy 2.0 repositories (workspaces, papers, triples, jobs, snapshots)."""

from src.paperloom.database.repos import jobs, papers, snapshots, triples, workspaces

__all__ = ["jobs", "papers", "snapshots", "triples", "workspaces"]
