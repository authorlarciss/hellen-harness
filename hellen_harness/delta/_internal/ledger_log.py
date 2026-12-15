"""Адаптер летописи к порту `ISessionLog`."""

from __future__ import annotations

from datetime import datetime

from hellen_ledger.psi.contracts.alpha import (
    ClientId,
    DynTurn,
    Lease,
    LogRecord,
    Session,
    SessionId,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_ledger.psi.core import Ledger


class LedgerSessionLog:
    """Тонкая обёртка: рантайм не импортирует `psi.core` летописи."""

    def __init__(self, ledger: Ledger) -> None:
        self._ledger = ledger

    async def create_session(self, session: Session) -> Session:
        return await self._ledger.create_session(session)

    async def session(self, session_id: SessionId) -> Session:
        return await self._ledger.session(session_id)

    async def sessions(self) -> tuple[Session, ...]:
        return await self._ledger.sessions()

    async def read(self, session_id: SessionId) -> tuple[LogRecord, ...]:
        return await self._ledger.read(session_id)

    async def acquire(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        host: str,
        pid: int,
        ttl_seconds: int,
        now: datetime,
    ) -> Lease:
        return await self._ledger.acquire(
            session_id,
            client_id=client_id,
            host=host,
            pid=pid,
            ttl_seconds=ttl_seconds,
            now=now,
        )

    async def heartbeat(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Lease:
        return await self._ledger.heartbeat(session_id, client_id=client_id, now=now)

    async def append_turn(
        self,
        session_id: SessionId,
        *,
        author: TurnAuthor,
        text: str,
        now: datetime,
        client_id: ClientId,
        parent_id: TurnId | None = None,
        frame_id: str | None = None,
    ) -> Turn:
        return await self._ledger.append_turn(
            session_id,
            author=author,
            text=text,
            now=now,
            client_id=client_id,
            parent_id=parent_id,
            frame_id=frame_id,
        )

    async def dyn(self, session_id: SessionId) -> tuple[DynTurn, ...]:
        return await self._ledger.dyn(session_id)

    async def write_dyn(
        self,
        session_id: SessionId,
        *,
        at_turn: TurnId,
        text: str,
        client_id: ClientId,
        now: datetime,
    ) -> DynTurn:
        return await self._ledger.write_dyn(
            session_id,
            at_turn=at_turn,
            text=text,
            client_id=client_id,
            now=now,
        )

    async def release(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> None:
        await self._ledger.release(session_id, client_id=client_id, now=now)


__all__ = ["LedgerSessionLog"]
