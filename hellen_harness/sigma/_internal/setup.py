"""Реализация ILoggingSetup: handlers корневого логгера проекта."""

from __future__ import annotations

import logging
import sys

from hellen_harness.sigma.public.config import LoggingConfig

ROOT = "hellen_harness"
FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


class LoggingSetup:
    """Идемпотентная настройка корневого логгера."""

    def setup(self, config: LoggingConfig) -> None:
        """Заменить handlers, не дублируя их при повторном вызове."""
        root = logging.getLogger(ROOT)
        for handler in list(root.handlers):
            root.removeHandler(handler)
        stream = sys.stderr if config.stream == "stderr" else sys.stdout
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter(FORMAT))
        root.addHandler(handler)
        root.setLevel(config.level)
        root.propagate = False


__all__ = ["LoggingSetup"]
