"""Утилиты: чистые функции без домена."""

from __future__ import annotations


def clamp(value: int, low: int, high: int) -> int:
    """Ограничить значение отрезком."""
    return max(low, min(value, high))
