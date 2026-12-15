"""Shared utility helpers."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any


def setup_logging(level: str = "INFO") -> None:
    """Configure application logging once."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def truncate_text(text: str, limit: int = 6000) -> str:
    """Truncate long text while keeping the head and tail."""
    if len(text) <= limit:
        return text
    half = max(1, limit // 2)
    return (
        text[:half]
        + f"\n\n[... truncated {len(text) - limit} chars ...]\n\n"
        + text[-half:]
    )


def safe_json_loads(text: str) -> dict[str, Any] | None:
    """Best-effort JSON parsing from raw or fenced LLM output."""
    if not text:
        return None
    text = text.strip()
    # direct parse
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    # fenced block
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        try:
            obj = json.loads(fence.group(1))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    # first {...} block
    brace = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if brace:
        try:
            obj = json.loads(brace.group(1))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def clamp_text(text: str, max_chars: int) -> str:
    """Clamp text to a maximum number of characters."""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20] + "\n[clamped]"


def format_bytes(num_bytes: int) -> str:
    """Format bytes as a human-readable string."""
    step = 1024.0
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < step:
            return f"{size:.1f} {unit}"
        size /= step
    return f"{size:.1f} TB"


def normalize_whitespace(text: str) -> str:
    """Collapse excessive whitespace for cleaner prompts."""
    return re.sub(r"\s+", " ", text).strip()
