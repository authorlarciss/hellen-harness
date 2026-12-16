"""ISessionLog-адаптер поверх ArchiveSessionStore.

Узкий срез миграции: session/turn/read идут через ArchiveSessionStore.
Lease и dyn пока in-memory; это явно отмечено в docstring и будет
перенесено в storage/archive type позже. Default SessionService не
заменяется.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from datetime import datetime

from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.beta.public.history import next_branch
from hellen_harness.psi.contracts.alpha import (
    SESSION_CREATED,
    TURN_AGENT,
    TURN_USER,
    ClientId,
    DynAuthor,
    DynTurn,
    Lease,
    LeaseMismatchError,
    LogRecord,
    Session,
    SessionBusyError,
    SessionId,
    ToolStep,
    Turn,
    TurnAuthor,
    TurnId,
    UnknownSessionError,
)
from hellen_harness.psi.contracts.delta import ISessionLeaseBackend
from hellen_harness.psi.contracts.iota import new_dyn_id, new_turn_id


#: TODO: lease пока in-memory; dyn уже хранится в ArchiveEngine/storage.
class ArchiveSessionLog:
    """ISessionLog поверх ArchiveSessionStore.

    `create_session`, `session`, `sessions`, `read`, `append_turn`
    делегируются в archive store. Lease и dyn временно хранятся в памяти
    процесса; контракт ISessionLog сохранён.
    """

    def __init__(
        self,
        store: ArchiveSessionStore,
        *,
        clock: Callable[[], datetime] | None = None,
        lease_backend: ISessionLeaseBackend | None = None,
    ) -> None:
        self._store = store
        self._clock = clock
        self._lease_backend = lease_backend
        self._leases: dict[SessionId, Lease] = {}

    async def ensure_schema(self) -> tuple[str, ...]:
        return await self._store.ensure_schema()

    async def create_session(self, session: Session) -> Session:
        return await self._store.create_session(session)

    async def session(self, session_id: SessionId) -> Session:
        found = await self._store.get_session(session_id)
        if found is None:
            raise UnknownSessionError(f"session {session_id!r} not found")
        return found

    async def sessions(self) -> tuple[Session, ...]:
        return await self._store.list_sessions()

    async def read(self, session_id: SessionId) -> tuple[LogRecord, ...]:
        session = await self.session(session_id)
        turns = await self._store.history(session_id)
        records: list[LogRecord] = [
            LogRecord(
                seq=1,
                at=session.created_at,
                kind=SESSION_CREATED,
                payload={
                    "role": session.role,
                    "role_rev": session.role_rev,
                    "cwd": session.cwd,
                    "context_mode": str(session.context_mode),
                    "project": session.project,
                    "parent_session": (
                        str(session.parent_session) if session.parent_session is not None else None
                    ),
                },
            )
        ]
        for index, turn in enumerate(turns, start=2):
            records.append(
                LogRecord(
                    seq=index,
                    at=turn.created_at,
                    kind=TURN_USER if turn.author is TurnAuthor.USER else TURN_AGENT,
                    payload={
                        "turn_id": str(turn.id),
                        "author": str(turn.author),
                        "text": turn.text,
                        "parent_id": str(turn.parent_id) if turn.parent_id is not None else None,
                        "branch": turn.branch,
                        "frame_id": turn.frame_id,
                        "attachments": [
                            {
                                "sha256": ref.sha256,
                                "media_type": ref.media_type,
                                "size": ref.size,
                            }
                            for ref in turn.attachments
                        ],
                    },
                )
            )
        return tuple(records)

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
        await self.session(session_id)
        if self._lease_backend is not None:
            lease = await self._lease_backend.acquire(
                session_id,
                client_id=client_id,
                host=host,
                pid=pid,
                ttl_seconds=ttl_seconds,
                now=now,
            )
            self._leases[session_id] = lease
            return lease
        current = self._leases.get(session_id)
        if current is not None and current.client_id != client_id and not current.expired(now):
            raise SessionBusyError(str(current.client_id), current.heartbeat_at.isoformat())
        if current is not None and current.client_id == client_id:
            lease = replace(current, heartbeat_at=now)
        else:
            lease = Lease(
                client_id=client_id,
                host=host,
                pid=pid,
                acquired_at=now,
                heartbeat_at=now,
                ttl_seconds=ttl_seconds,
            )
        self._leases[session_id] = lease
        return lease

    async def heartbeat(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Lease:
        if self._lease_backend is not None:
            lease = await self._lease_backend.heartbeat(
                session_id,
                client_id=client_id,
                now=now,
            )
            self._leases[session_id] = lease
            return lease
        current = self._require_lease(session_id, client_id)
        lease = replace(current, heartbeat_at=now)
        self._leases[session_id] = lease
        return lease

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
        attachments: tuple[BlobRef, ...] = (),
    ) -> Turn:
        self._require_lease(session_id, client_id)
        history = await self._store.history(session_id)
        turn = Turn(
            id=new_turn_id(),
            session_id=session_id,
            author=author,
            text=text,
            created_at=now,
            parent_id=parent_id,
            branch=next_branch(history, parent_id),
            frame_id=frame_id,
            attachments=attachments,
        )
        return await self._store.append_turn(turn)

    async def append_steps(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        steps: tuple[ToolStep, ...],
        *,
        client_id: ClientId,
        now: datetime,
    ) -> tuple[ToolStep, ...]:
        self._require_lease(session_id, client_id)
        return await self._store.append_steps(
            session_id,
            turn_id,
            steps,
            created_at=now,
        )

    async def list_steps(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[ToolStep, ...]:
        await self.session(session_id)
        return await self._store.list_steps(session_id, turn_id=turn_id)

    async def dyn(self, session_id: SessionId) -> tuple[DynTurn, ...]:
        return await self._store.list_dyn(session_id)

    async def write_dyn(
        self,
        session_id: SessionId,
        *,
        at_turn: TurnId,
        text: str,
        client_id: ClientId,
        now: datetime,
    ) -> DynTurn:
        self._require_lease(session_id, client_id)
        session = await self.session(session_id)
        if session.context_mode.value == "static":
            raise ValueError("static session has no dynamic layer")
        history = await self._store.history(session_id)
        indices = [index for index, turn in enumerate(history) if turn.id == at_turn]
        if not indices:
            raise KeyError(f"unknown turn: {at_turn}")
        position = indices[0]
        dyn = DynTurn(
            id=new_dyn_id(),
            session_id=session_id,
            static_turn_id=at_turn,
            covers_from=position,
            covers_to=position,
            text=text,
            author=DynAuthor.AGENT,
            created_at=now,
        )
        return await self._store.append_dyn(dyn)

    async def release(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> None:
        if self._lease_backend is not None:
            await self._lease_backend.release(
                session_id,
                client_id=client_id,
                now=now,
            )
            self._leases.pop(session_id, None)
            return
        self._require_lease(session_id, client_id)
        del self._leases[session_id]

    def _require_lease(self, session_id: SessionId, client_id: ClientId) -> Lease:
        current = self._leases.get(session_id)
        if current is None or current.client_id != client_id:
            raise LeaseMismatchError("operation requires the lease holder")
        return current


__all__ = ["ArchiveSessionLog"]
