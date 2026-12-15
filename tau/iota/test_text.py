"""tau/iota: утилиты."""

from __future__ import annotations

from hellen_harness.iota.public.text import clamp


def test_clamp() -> None:
    assert clamp(5, 0, 3) == 3
