"""Shared message model, JSON/figure helpers, VLM cache, and Ollama health checks."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx

from src.paperloom.config.settings import settings
from src.paperloom.utils.logger import get_logger
from src.paperloom.utils.text_utils import decode_first_json

logger = get_logger(__name__)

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


def _build_chat_payload(
    prompt: str | list[dict[str, Any]],
    *,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    stream: bool = False,
    json_schema: dict[str, Any] | None = None,
    json_mode: bool = False,
) -> tuple[str, dict[str, Any]]:
    resolved_model = (model or settings.OLLAMA_MODEL or "qwen3.5:4b").strip()
    messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    payload: dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
        "stream": stream,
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
    return resolved_model, payload


def _decode_first_json(raw: str) -> Any:
    return decode_first_json(raw, allow_array=True)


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


async def check_health(
    base_url: str,
    timeout_s: float = 2.0,
    client: httpx.AsyncClient | None = None,
) -> bool:
    """Return True if Ollama responds HTTP 200 on `/api/tags`."""
    try:
        url = f"{base_url}/api/tags"
        if client is not None:
            resp = await client.get(url, timeout=timeout_s)
            return resp.status_code == 200
        async with httpx.AsyncClient(timeout=timeout_s) as c:
            resp = await c.get(url, timeout=timeout_s)
            return resp.status_code == 200
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[OLLAMA] health check failed: {exc}")
        return False


async def check_models(
    base_url: str,
    timeout_s: float = 2.0,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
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
        url = f"{base_url}/api/tags"
        if client is not None:
            resp = await client.get(url, timeout=timeout_s)
        else:
            async with httpx.AsyncClient(timeout=timeout_s) as c:
                resp = await c.get(url, timeout=timeout_s)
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
            "warning": f"Ollama unreachable at {base_url}: {exc}",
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


def _build_stream_timeout() -> httpx.Timeout:
    configured = max(30.0, float(settings.OLLAMA_TIMEOUT_SECONDS or 180))
    stall = min(60.0, configured)
    return httpx.Timeout(connect=10.0, read=stall, write=30.0, pool=10.0)


def _stream_wall_deadline() -> float:
    configured = max(30.0, float(settings.OLLAMA_TIMEOUT_SECONDS or 180))
    return time.monotonic() + max(360.0, configured * 2.0)


async def collect_stream_chat_message(resp: httpx.Response, *, path: str) -> ChatMessage:
    """Accumulate streamed Ollama NDJSON (or single-JSON test double) with wall-clock cap."""
    if resp.status_code != 200:
        body = await resp.aread()
        raise RuntimeError(
            f"Ollama stream HTTP {resp.status_code} ({path}): {body.decode('utf-8', 'ignore')[:240]}"
        )
    parts: list[str] = []
    inp = 0
    out = 0
    done_reason = ""
    deadline = _stream_wall_deadline()
    async for line in resp.aiter_lines():
        if time.monotonic() > deadline:
            raise RuntimeError(f"Ollama stream exceeded total wall-clock limit on {path}.")
        if not line:
            continue
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError:
            continue
        delta = (chunk.get("message") or {}).get("content")
        if delta:
            parts.append(str(delta))
        if chunk.get("prompt_eval_count") is not None:
            inp = int(chunk.get("prompt_eval_count") or 0)
        if chunk.get("eval_count") is not None:
            out = int(chunk.get("eval_count") or 0)
        if chunk.get("done_reason"):
            done_reason = str(chunk.get("done_reason"))
        if chunk.get("done"):
            break
    content = "".join(parts)
    if done_reason == "length":
        logger.warning(
            f"[OLLAMA] stream hit length limit on {path} (eval_count={out}, chars={len(content)})"
        )
    return ChatMessage(
        content=content,
        usage_metadata={"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out},
    )
