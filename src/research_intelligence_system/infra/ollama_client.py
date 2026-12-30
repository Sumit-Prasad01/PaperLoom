"""Shared async Ollama client (`qwen3.5:4b` chat/stream/JSON-schema/VLM + `embeddinggemma-2:740m`).

Uses a single shared `httpx.AsyncClient` with bounded transient retries,
native Ollama JSON Schema `format`, explicit `num_ctx`/`keep_alive`, true
incremental NDJSON streaming, SHA-256 VLM figure caching, and GPU serialization
through `ResourceCoordinator`.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.domain.prompts import VLM_FIGURE_PROMPT, wrap_data
from src.research_intelligence_system.infra.resources import Priority, coordinator
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import record_llm_usage
from src.research_intelligence_system.utils.prompt_guard import sanitize_untrusted_text
from src.research_intelligence_system.utils.text_utils import (
    strip_control_chars,
    strip_markdown_fences,
)

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_STATUSES = frozenset({500, 502, 503, 504})
_MAX_RETRIES = 2
_VLM_KEYWORDS = (
    "architecture",
    "overview",
    "pipeline",
    "framework",
    "diagram",
    "results",
    "ablation",
    "comparison",
    "accuracy",
    "bleu",
    "f1",
    "plot",
    "chart",
    "curve",
)

# Process-local SHA-256 VLM cache (avoids re-describing logos/re-uploads)
_vlm_cache: dict[str, str] = {}


@dataclass
class ChatMessage:
    content: str
    usage_metadata: dict[str, int] | None = None


class OllamaClient:
    """Shared async client for all local Ollama endpoints."""

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()

    def base_url(self) -> str:
        return (settings.OLLAMA_BASE_URL or "http://127.0.0.1:11434").strip().rstrip("/")

    def _timeout(self) -> httpx.Timeout:
        total = max(30.0, float(settings.OLLAMA_TIMEOUT_SECONDS or 180))
        return httpx.Timeout(connect=10.0, read=total, write=30.0, pool=10.0)

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is not None and not self._client.is_closed:
            return self._client
        async with self._lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.AsyncClient(timeout=self._timeout())
            return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def _post_with_retry(self, path: str, payload: dict[str, Any]) -> httpx.Response:
        client = await self._get_client()
        url = f"{self.base_url()}{path}"
        last_exc: Exception | None = None
        for attempt in range(_MAX_RETRIES + 1):
            try:
                resp = await client.post(url, json=payload)
                if resp.status_code in _RETRYABLE_STATUSES and attempt < _MAX_RETRIES:
                    logger.warning(
                        f"[OLLAMA] HTTP {resp.status_code} on {path}; retry {attempt + 1}/{_MAX_RETRIES}"
                    )
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"Ollama HTTP {resp.status_code} ({path}): {resp.text[:240]}"
                    )
                return resp
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                if attempt < _MAX_RETRIES:
                    logger.warning(
                        f"[OLLAMA] transient {type(exc).__name__} on {path}; retry {attempt + 1}/{_MAX_RETRIES}"
                    )
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"Ollama unreachable on {path}: {exc}") from exc
        raise RuntimeError(f"Ollama failed on {path}: {last_exc}")

    async def chat(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        json_schema: dict[str, Any] | None = None,
        json_mode: bool = False,
        priority: Priority = Priority.ANALYSIS,
    ) -> ChatMessage:
        """Non-streaming Ollama `/api/chat` call serialized on `ResourceCoordinator`."""
        resolved_model = (model or settings.OLLAMA_MODEL or "qwen3.5:4b").strip()
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "stream": False,
            "think": bool(settings.OLLAMA_THINK),
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": int(settings.OLLAMA_NUM_CTX),
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema
        elif json_mode:
            payload["format"] = "json"

        async with coordinator.ollama_slot(priority=priority):
            resp = await self._post_with_retry("/api/chat", payload)
        data = resp.json()
        text = str((data.get("message") or {}).get("content") or "")
        inp = int(data.get("prompt_eval_count") or 0)
        out = int(data.get("eval_count") or 0)
        msg = ChatMessage(
            content=text,
            usage_metadata={"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out},
        )
        record_llm_usage(resolved_model, msg)
        return msg

    async def stream_chat(
        self,
        prompt: str | list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        priority: Priority = Priority.QA,
    ) -> AsyncIterator[ChatMessage]:
        """True incremental NDJSON streaming from Ollama `/api/chat` (fixes H-17)."""
        resolved_model = (model or settings.OLLAMA_MODEL or "qwen3.5:4b").strip()
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        payload: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "stream": True,
            "think": bool(settings.OLLAMA_THINK),
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": int(settings.OLLAMA_NUM_CTX),
            },
        }
        client = await self._get_client()
        url = f"{self.base_url()}/api/chat"
        async with (
            coordinator.ollama_slot(priority=priority),
            client.stream("POST", url, json=payload) as resp,
        ):
            if resp.status_code != 200:
                body = await resp.aread()
                raise RuntimeError(
                    f"Ollama stream HTTP {resp.status_code}: {body.decode('utf-8', 'ignore')[:200]}"
                )
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                delta = (chunk.get("message") or {}).get("content")
                if delta:
                    yield ChatMessage(content=str(delta))
                if chunk.get("done"):
                    inp = int(chunk.get("prompt_eval_count") or 0)
                    out = int(chunk.get("eval_count") or 0)
                    final_msg = ChatMessage(
                        content="",
                        usage_metadata={
                            "input_tokens": inp,
                            "output_tokens": out,
                            "total_tokens": inp + out,
                        },
                    )
                    record_llm_usage(resolved_model, final_msg)
                    break

    async def structured_chat(
        self,
        prompt: str,
        schema: type[T],
        *,
        model: str | None = None,
        max_tokens: int = 2048,
        max_repairs: int = 1,
        priority: Priority = Priority.ANALYSIS,
    ) -> tuple[T, dict[str, Any]]:
        """Call Ollama with native JSON Schema `format` + Pydantic validation + bounded repair."""
        json_schema = schema.model_json_schema()
        current_prompt = prompt
        last_err: Exception | None = None
        total = 1 + max(0, max_repairs)

        for attempt in range(total):
            msg = await self.chat(
                current_prompt,
                model=model,
                temperature=0.0,
                max_tokens=max_tokens,
                json_schema=json_schema,
                priority=priority,
            )
            raw = strip_control_chars(strip_markdown_fences(msg.content)).strip()
            try:
                parsed_json = _decode_first_json(raw)
                validated = schema.model_validate(parsed_json)
                return validated, {"attempts": attempt + 1, "repaired": attempt > 0}
            except (ValueError, json.JSONDecodeError, ValidationError) as exc:
                last_err = exc
                logger.warning(
                    f"[STRUCTURED] {schema.__name__} failed ({attempt + 1}/{total}): {exc}"
                )
                if attempt + 1 < total:
                    safe_raw = wrap_data("untrusted_llm_output", raw[:2500], "structured_repair")
                    current_prompt = (
                        "Fix the JSON below to conform strictly to the required schema.\n"
                        f"Error: {str(exc)[:400]}\n"
                        f"Schema: {json.dumps(json_schema)[:1800]}\n"
                        f"{safe_raw}\nReturn ONLY valid JSON."
                    )
        raise ValueError(f"{schema.__name__} validation failed: {last_err}")

    async def embed_batch(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        batch_size: int = 16,
        priority: Priority = Priority.INGEST,
    ) -> list[list[float]]:
        """Sequential batched `/api/embed` (no GPU storm) with L2 norm and dim check."""
        if not texts:
            return []
        resolved_model = (
            model or settings.OLLAMA_EMBEDDING_MODEL or "embeddinggemma-2:740m"
        ).strip()
        target_dim = int(settings.EMBEDDING_DIM or 768)
        out: list[list[float]] = []

        async with coordinator.ollama_slot(priority=priority):
            for start in range(0, len(texts), max(1, batch_size)):
                batch = texts[start : start + batch_size]
                resp = await self._post_with_retry(
                    "/api/embed",
                    {
                        "model": resolved_model,
                        "input": batch,
                        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
                    },
                )
                raw_vecs = (resp.json() or {}).get("embeddings") or []
                if len(raw_vecs) != len(batch):
                    raise RuntimeError(
                        f"Ollama /api/embed returned {len(raw_vecs)} vectors for {len(batch)} inputs"
                    )
                for row in raw_vecs:
                    if len(row) < target_dim:
                        raise RuntimeError(
                            f"Embedding dim {len(row)} < expected {target_dim} for {resolved_model}"
                        )
                    sliced = row[:target_dim]
                    norm = math.sqrt(sum(float(x) * float(x) for x in sliced)) or 1e-12
                    out.append([float(x) / norm for x in sliced])
        return out

    async def describe_figure(
        self,
        image_bytes: bytes,
        caption: str = "",
    ) -> str:
        """Describe a single PDF figure using `qwen3.5:4b` vision with SHA-256 cache."""
        if not settings.ENABLE_FIGURE_VLM or not image_bytes:
            return ""
        digest = hashlib.sha256(image_bytes).hexdigest()
        cached = _vlm_cache.get(digest)
        if cached is not None:
            return cached
        b64 = base64.b64encode(image_bytes).decode("ascii")
        prompt = VLM_FIGURE_PROMPT
        if caption:
            prompt = f"{prompt}\n{wrap_data('untrusted_figure_caption', caption, 'vlm_caption')}"
        msg = await self.chat(
            [{"role": "user", "content": prompt, "images": [b64]}],
            model=settings.OLLAMA_VLM_MODEL,
            temperature=0.0,
            max_tokens=300,
            priority=Priority.INGEST,
        )
        cleaned = sanitize_untrusted_text(msg.content.strip(), source="ollama_vlm")
        if cleaned:
            if len(_vlm_cache) >= 512:
                _vlm_cache.pop(next(iter(_vlm_cache)))
            _vlm_cache[digest] = cleaned
        return cleaned

    async def describe_figures_sequential(
        self,
        figures: list[Any],
        max_figures: int | None = None,
    ) -> int:
        """Describe high-value PDF figures sequentially (concurrency=1 for 4 GB VRAM)."""
        if not figures or not settings.ENABLE_FIGURE_VLM:
            return 0
        cap = int(max_figures if max_figures is not None else settings.VLM_MAX_FIGURES_PER_PAPER)
        candidates = [
            f
            for f in figures
            if getattr(f, "image_bytes", None)
            and not getattr(f, "ocr_text", "")
            and _is_high_value_figure(f)
        ]
        # Prefer figures whose captions describe architecture/results/charts
        candidates.sort(key=lambda f: _figure_priority(getattr(f, "caption", "")), reverse=True)
        described = 0
        for fig in candidates[:cap]:
            try:
                text = await self.describe_figure(
                    fig.image_bytes, str(getattr(fig, "caption", "") or "")
                )
                if text:
                    fig.ocr_text = text
                    described += 1
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[OLLAMA VLM] figure failed p={getattr(fig, 'page', '?')}: {exc}")
        return described

    async def check_health(self, timeout_s: float = 2.0) -> bool:
        try:
            url = f"{self.base_url()}/api/tags"
            async with httpx.AsyncClient(timeout=timeout_s) as c:
                resp = await c.get(url)
                return resp.status_code == 200
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[OLLAMA] health check failed: {exc}")
            return False

    async def check_models(self, timeout_s: float = 2.0) -> dict[str, Any]:
        """Verify Ollama reachability and presence of configured LLM, VLM, and embedding models."""
        required = list(
            dict.fromkeys(
                m.strip()
                for m in (
                    settings.OLLAMA_MODEL,
                    settings.OLLAMA_VLM_MODEL,
                    settings.OLLAMA_EMBEDDING_MODEL,
                )
                if m and m.strip()
            )
        )
        try:
            url = f"{self.base_url()}/api/tags"
            async with httpx.AsyncClient(timeout=timeout_s) as c:
                resp = await c.get(url)
                if resp.status_code != 200:
                    return {
                        "reachable": False,
                        "available_models": [],
                        "missing_models": required,
                        "warning": f"Ollama returned HTTP {resp.status_code} on /api/tags.",
                    }
                data = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[OLLAMA] model check failed: {exc}")
            return {
                "reachable": False,
                "available_models": [],
                "missing_models": required,
                "warning": f"Ollama unreachable at {self.base_url()}: {exc}",
            }

        available = [
            str(m.get("name") or "").strip()
            for m in (data.get("models") or [])
            if str(m.get("name") or "").strip()
        ]
        avail_set = set(available)
        avail_base = {name.split(":", 1)[0] for name in available if name.endswith(":latest")}

        def _is_present(req: str) -> bool:
            if req in avail_set or f"{req}:latest" in avail_set:
                return True
            return ":" not in req and req in avail_base

        missing = [req for req in required if not _is_present(req)]
        warning = (
            "Missing Ollama model(s): "
            + ", ".join(missing)
            + ". Run: "
            + " && ".join(f"ollama pull {m}" for m in missing)
            if missing
            else None
        )
        if warning:
            logger.warning(f"[OLLAMA] {warning}")
        return {
            "reachable": True,
            "available_models": available,
            "missing_models": missing,
            "warning": warning,
        }


def _decode_first_json(raw: str) -> Any:
    if not raw:
        raise ValueError("Empty LLM response")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(raw[idx:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("No valid JSON object or array found in response")


def _is_high_value_figure(fig: Any) -> bool:
    w = int(getattr(fig, "width", 0) or 0)
    h = int(getattr(fig, "height", 0) or 0)
    if w > 0 and h > 0:
        if min(w, h) < 120:
            return False
        if max(w, h) / max(1, min(w, h)) > 5.0:
            return False
    return True


def _figure_priority(caption: str) -> int:
    low = (caption or "").lower()
    return sum(1 for kw in _VLM_KEYWORDS if kw in low)


ollama_client = OllamaClient()
