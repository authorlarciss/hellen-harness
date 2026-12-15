"""Базовая реализация IApplication."""

from __future__ import annotations

from hellen_harness.psi.context import Context
from hellen_harness.psi.contracts.gamma import main as run_cli
from hellen_harness.psi.contracts.mu import __version__
from hellen_harness.psi.contracts.sigma import get_logger

logger = get_logger(__name__)


class Application:
    """Приложение с DI-контекстом.

    В конкретном проекте наследуется и переопределяет `run`.
    """

    def __init__(self, context: Context) -> None:
        self.context = context

    def run(self, argv: list[str] | None = None) -> int:
        """Запуск проекта. В каркасе — версия, с модулем gamma — командная строка."""
        logger.info("application started, version=%s", __version__)
        return run_cli(argv)
