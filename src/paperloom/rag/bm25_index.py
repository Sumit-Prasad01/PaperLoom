"""Compact deterministic BM25Okapi index and thread-safe LRU/TTL cache."""

from __future__ import annotations

import math
import re
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable
from typing import Any

from src.paperloom.constants import BM25_FETCH_K
from src.paperloom.domain.text_chunks import Document
from src.paperloom.infra.executors import run_in_executor
from src.paperloom.utils.custom_exception import CustomException
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

_BM25_TTL = 300.0
_BM25_MAX_CHATS = 32
_BM25_MAX_DOCS = 10000
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


class _BM25Index:
    """Compact deterministic BM25Okapi index with optional `paper_ids` pre-filtering."""

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self._tf: list[Counter[str]] = []
        self._lengths: list[int] = []
        df: Counter[str] = Counter()
        for doc in docs:
            toks = _TOKEN_RE.findall((doc.page_content or "").lower())
            tf = Counter(toks)
            self._tf.append(tf)
            self._lengths.append(len(toks))
            for tok in tf:
                df[tok] += 1
        n = max(1, len(docs))
        self._avgdl = (sum(self._lengths) / n) if docs else 1.0
        self._idf = {
            tok: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0) for tok, freq in df.items()
        }

    def search(
        self,
        query: str,
        k: int = BM25_FETCH_K,
        paper_ids: list[str] | None = None,
    ) -> list[Document]:
        q_toks = _TOKEN_RE.findall((query or "").lower())
        if not q_toks or not self.docs:
            return []
        allowed = {str(p) for p in paper_ids} if paper_ids else None
        scored: list[tuple[float, int]] = []
        for idx, doc in enumerate(self.docs):
            if (
                allowed is not None
                and str((doc.metadata or {}).get("paper_id") or "") not in allowed
            ):
                continue
            tf = self._tf[idx]
            dl = self._lengths[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-6)))
            score = 0.0
            for tok in q_toks:
                freq = tf.get(tok, 0)
                if freq:
                    idf = self._idf.get(tok, 0.0)
                    score += idf * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            if score > 0.0:
                scored.append((score, idx))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            Document(
                page_content=self.docs[idx].page_content,
                metadata=dict(self.docs[idx].metadata or {}),
            )
            for _score, idx in scored[:k]
        ]


class _BM25Cache:
    def __init__(self, max_size: int = _BM25_MAX_CHATS, ttl_s: float = _BM25_TTL) -> None:
        self._cache: OrderedDict[str, tuple[_BM25Index, int, float]] = OrderedDict()
        self._max_size = max_size
        self._ttl_s = ttl_s
        self._lock = threading.Lock()

    def get(self, chat_id: str, version: int) -> _BM25Index | None:
        now = time.monotonic()
        with self._lock:
            entry = self._cache.get(chat_id)
            if not entry:
                return None
            index, cached_ver, ts = entry
            if cached_ver != version or (now - ts) >= self._ttl_s:
                self._cache.pop(chat_id, None)
                return None
            self._cache.move_to_end(chat_id)
            return index

    def set(self, chat_id: str, index: _BM25Index, version: int) -> None:
        with self._lock:
            self._cache[chat_id] = (index, version, time.monotonic())
            self._cache.move_to_end(chat_id)
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

    def invalidate(self, chat_id: str) -> None:
        with self._lock:
            self._cache.pop(chat_id, None)

    def invalidate_all(self) -> None:
        with self._lock:
            self._cache.clear()


def build_bm25_index(
    chat_id: str,
    scroll_fn: Callable[..., list[Document]],
    *,
    max_docs: int = _BM25_MAX_DOCS,
) -> _BM25Index:
    docs = scroll_fn(chat_id, exclude_community=True, max_docs=max_docs)
    if not docs:
        raise CustomException(f"No documents for chat_id={chat_id}")
    if len(docs) >= max_docs:
        logger.warning(
            f"[BM25] index hit max_docs={max_docs} cap [chat_id={chat_id}]; "
            "results may be truncated"
        )
    logger.info(f"[BM25] {len(docs)} docs indexed [chat_id={chat_id}]")
    return _BM25Index(docs)


async def get_bm25_index(
    chat_id: str,
    *,
    cache: _BM25Cache,
    get_version_fn: Callable[[str], Any],
    build_fn: Callable[[str], _BM25Index],
) -> _BM25Index:
    version = await get_version_fn(chat_id)
    cached = cache.get(chat_id, version)
    if cached is not None:
        return cached
    index = await run_in_executor(build_fn, chat_id)
    cache.set(chat_id, index, version)
    return index
