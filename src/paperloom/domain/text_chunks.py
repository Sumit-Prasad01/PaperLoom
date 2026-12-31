"""Local chunk model, recursive text splitter, and embedding protocol."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class Chunk:
    """Lightweight document/chunk container matching the minimal Document contract."""

    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class EmbeddingsProtocol(Protocol):
    """Minimal sync embedding interface used by CLI/eval helpers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class RecursiveTextSplitter:
    """Recursive separator-aware character splitter with overlap and optional start offsets."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Sequence[str] | None = None,
        add_start_index: bool = False,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = list(separators) if separators is not None else ["\n\n", "\n", " ", ""]
        self.add_start_index = add_start_index

    def _split_recursive(self, text: str, separators: Sequence[str]) -> list[str]:
        if len(text) <= self.chunk_size or not separators:
            if len(text) <= self.chunk_size:
                return [text] if text else []
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
                if text[i : i + self.chunk_size]
            ]

        sep = separators[0]
        rest = separators[1:]
        if not sep:
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
                if text[i : i + self.chunk_size]
            ]
        if sep not in text:
            return self._split_recursive(text, rest)

        pieces = text.split(sep)
        out: list[str] = []
        for idx, piece in enumerate(pieces):
            segment = piece if idx == 0 else sep + piece
            if not segment:
                continue
            if len(segment) > self.chunk_size:
                out.extend(self._split_recursive(segment, rest))
            else:
                out.append(segment)
        return out

    def _merge_splits(self, pieces: Sequence[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        total = 0

        for piece in pieces:
            plen = len(piece)
            if current and total + plen > self.chunk_size:
                merged = "".join(current).strip()
                if merged:
                    chunks.append(merged)
                while current and (total > self.chunk_overlap or total + plen > self.chunk_size):
                    removed = current.pop(0)
                    total -= len(removed)
            current.append(piece)
            total += plen

        if current:
            merged = "".join(current).strip()
            if merged:
                chunks.append(merged)
        return chunks

    def split_text(self, text: str) -> list[str]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            stripped = text.strip()
            return [stripped] if stripped else []
        raw_pieces = self._split_recursive(text, self.separators)
        return self._merge_splits(raw_pieces)

    def split_documents(self, documents: Sequence[Chunk]) -> list[Chunk]:
        out: list[Chunk] = []
        for doc in documents:
            content = doc.page_content or ""
            search_from = 0
            for piece in self.split_text(content):
                meta = dict(doc.metadata or {})
                if self.add_start_index:
                    pos = content.find(piece, search_from)
                    if pos == -1:
                        pos = content.find(piece)
                    if pos >= 0:
                        meta["start_index"] = pos
                        search_from = max(search_from, pos + 1)
                out.append(Chunk(page_content=piece, metadata=meta))
        return out


# Concise alias kept internal to migrate Document call sites cleanly.
Document = Chunk
