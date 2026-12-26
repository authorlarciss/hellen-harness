"""Safe redaction/preview helpers для tool arguments и audit."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

TOOL_AUDIT_INPUT_MAX_CHARS = 512
MAX_AUDIT_INPUT_CHARS = TOOL_AUDIT_INPUT_MAX_CHARS
_MAX_ARGUMENT_STRING = 120
_SECRET_KEY_PARTS = (
    "secret",
    "password",
    "passwd",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "auth",
    "cookie",
    "credential",
    "private_key",
    "blob",
    "base64",
    "data_url",
)
_BASE64_RE = re.compile(r"[A-Za-z0-9+/=_-]{64,}")


def _is_sensitive_key(key: object) -> bool:
    lowered = str(key).lower()
    return any(part in lowered for part in _SECRET_KEY_PARTS)


def _redact_string(value: str) -> str:
    lowered = value.lower()
    if (
        lowered.startswith("data:")
        or lowered.startswith("blob://")
        or "base64" in lowered
        or _BASE64_RE.fullmatch(value) is not None
    ):
        return "<redacted>"
    if len(value) > _MAX_ARGUMENT_STRING:
        return value[:_MAX_ARGUMENT_STRING] + "…"
    return value


def redact_tool_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Убрать secrets/blob/base64/bytes и обрезать длинные значения."""

    def visit(value: Any, key: object | None = None) -> Any:
        if key is not None and _is_sensitive_key(key):
            return "<redacted>"
        if isinstance(value, (bytes, bytearray, memoryview)):
            return f"<bytes:{len(value)}>"
        if isinstance(value, str):
            return _redact_string(value)
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for item_key, item_value in value.items():
                safe_key = "<redacted>" if _is_sensitive_key(item_key) else str(item_key)
                result[safe_key] = visit(item_value, item_key)
            return result
        if isinstance(value, (list, tuple)):
            return [visit(item) for item in value]
        return value

    result: dict[str, Any] = {}
    for key, value in arguments.items():
        safe_key = "<redacted>" if _is_sensitive_key(key) else str(key)
        result[safe_key] = visit(value, key)
    return result


def redact_audit_input(
    arguments: Mapping[str, Any],
    *,
    max_chars: int = TOOL_AUDIT_INPUT_MAX_CHARS,
) -> str:
    """JSON preview of redacted/truncated arguments, bounded by max_chars."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    redacted = redact_tool_arguments(arguments)
    raw = json.dumps(
        redacted,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    if len(raw) <= max_chars:
        return raw
    preview_limit = max(1, max_chars - 64)
    trimmed = raw[:preview_limit]
    while trimmed:
        wrapped = json.dumps(
            {"_truncated": True, "preview": trimmed + "…"},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if len(wrapped) <= max_chars:
            return wrapped
        excess = len(wrapped) - max_chars
        trimmed = trimmed[: max(0, len(trimmed) - max(1, excess))]
    fallback = json.dumps(
        {"_truncated": True, "preview": ""},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return fallback[:max_chars]


__all__ = [
    "MAX_AUDIT_INPUT_CHARS",
    "TOOL_AUDIT_INPUT_MAX_CHARS",
    "redact_audit_input",
    "redact_tool_arguments",
]
