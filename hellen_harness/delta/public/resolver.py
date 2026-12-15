"""Фабрики адаптеров рантайма."""

from __future__ import annotations

from pathlib import Path

from hellen_ledger.psi.core import Ledger

from hellen_harness.delta.public.interfaces import IResponder, ISessionLog


class AgentResolver:
    """Собрать адаптеры, не раскрывая `_internal` наружу."""

    def make_session_log(self, ledger: Ledger) -> ISessionLog:
        from hellen_harness.delta._internal.ledger_log import LedgerSessionLog

        return LedgerSessionLog(ledger)

    def make_echo_responder(self) -> IResponder:
        from hellen_harness.delta._internal.responder import EchoResponder

        return EchoResponder()

    def make_command_responder(
        self,
        command: tuple[str, ...],
        *,
        timeout: float = 60.0,
        cwd: Path | None = None,
    ) -> IResponder:
        from hellen_harness.delta._internal.command import CommandResponder

        return CommandResponder(command=command, timeout=timeout, cwd=cwd)

    def make_http_responder(
        self,
        url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> IResponder:
        from hellen_harness.delta._internal.http import HttpResponder

        return HttpResponder(url=url, model=model, api_key=api_key, timeout=timeout)


__all__ = ["AgentResolver"]
