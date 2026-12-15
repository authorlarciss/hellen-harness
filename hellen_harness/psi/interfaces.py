"""Интерфейс приложения."""

from __future__ import annotations

from typing import Protocol


class IApplication(Protocol):
    """Всё, что нужно от приложения: запуск."""

    def run(self) -> None: ...
