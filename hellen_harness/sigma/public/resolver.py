"""Фабрика настройки журналирования: единственный публичный путь к _internal."""

from __future__ import annotations

from hellen_harness.sigma.public.config import LoggingConfig


def setup_logging(config: LoggingConfig) -> None:
    """Настроить корневой логгер проекта."""
    # noinspection PyProtectedMember
    from hellen_harness.sigma._internal.setup import LoggingSetup

    LoggingSetup().setup(config)


__all__ = ["setup_logging"]
