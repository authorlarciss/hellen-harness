"""Отпечаток линейного префикса диалога."""

from __future__ import annotations

import hashlib
import json

from hellen_harness.psi.contracts.alpha import Turn


def line_hash(turns: tuple[Turn, ...]) -> str:
    """Детерминированный hash выбранного префикса/диапазона."""
    payload = [
        {
            "id": str(turn.id),
            "parent": None if turn.parent_id is None else str(turn.parent_id),
            "branch": turn.branch,
            "author": turn.author.value,
            "text": turn.text,
            "created_at": turn.created_at.isoformat(),
        }
        for turn in turns
    ]
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


__all__ = ["line_hash"]
