"""Публичный API журналирования.

`get_logger` работает всегда, даже без настройки: логи не должны зависеть
от того, успела ли сборка сконфигурировать handlers.
"""

from __future__ import annotations

import logging

__all__ = ["get_logger"]

ROOT = "hellen_harness"


def get_logger(name: str) -> logging.Logger:
    """Логгер проекта по имени модуля."""
    if name == ROOT or name.startswith(f"{ROOT}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT}.{name}")
