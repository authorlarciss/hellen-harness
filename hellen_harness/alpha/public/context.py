"""Настройки контекста сессии: режим и размер сырого хвоста."""

from __future__ import annotations

from dataclasses import dataclass

from hellen_ledger.psi.contracts.alpha import ContextMode


@dataclass(frozen=True, slots=True)
class ContextSettings:
    """Как собирать prompt: static или dynamic + сколько последних турнов сырыми."""

    mode: ContextMode = ContextMode.DYNAMIC
    raw_tail: int = 6

    def __post_init__(self) -> None:
        if not isinstance(self.mode, ContextMode):
            object.__setattr__(self, "mode", ContextMode(self.mode))
        if isinstance(self.raw_tail, bool) or not isinstance(self.raw_tail, int):
            raise ValueError("context raw_tail must be an integer")
        if self.raw_tail < 0:
            raise ValueError("context raw_tail must be non-negative")


__all__ = ["ContextSettings"]
