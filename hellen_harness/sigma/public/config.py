"""Настройки журналирования."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class LoggingConfig:
    """Что и как писать в лог."""

    level: str = "INFO"
    format: Literal["text"] = "text"
    stream: Literal["stderr", "stdout"] = "stderr"
