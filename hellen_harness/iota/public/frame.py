"""Отпечаток контекста ответа: `sha256:` от канонического JSON.

Это первый срез: в отпечаток входят сессия, роль/ревизия и пользовательский
турн. Полная сборка контекста (`frame_id` из головы/окна/эффектов) — долг
`hellen-ledger`, а не подмена.
"""

from __future__ import annotations

import hashlib
import json


def frame_id(
    *,
    session_id: str,
    role: str,
    role_rev: int | None,
    user_turn_id: str,
    user_text: str,
    history_ids: tuple[str, ...] = (),
    prompt: str | None = None,
    version: int = 1,
) -> str:
    """Детерминированный отпечаток; одинаковый вход — одинаковый id."""
    payload = {
        "version": version,
        "session": session_id,
        "role": role,
        "role_rev": role_rev,
        "user_turn": user_turn_id,
        "user_text": user_text,
        "history": list(history_ids),
        "prompt": prompt,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


__all__ = ["frame_id"]
