"""ISessionLog-адаптер поверх ArchiveSessionStore.

Узкий срез миграции: session/turn/read идут через ArchiveSessionStore.
Lease и dyn пока in-memory; это явно отмечено в docstring и будет
перенесено в storage/archive type позже. Default SessionService не
заменяется.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.beta.public.history import next_branch
from hellen_harness.psi.contracts.alpha import (
    SESSION_CREATED,
    TURN_AGENT,
    TURN_USER,
    ClientId,
    DynAuthor,
    DynId,
    DynOwner,
    DynStatus,
    DynTurn,
    FinishReason,
    Lease,
    LeaseMismatchError,
    LogRecord,
    Note,
    NoteId,
    Participant,
    ParticipantStatus,
    Pin,
    PinId,
    Session,
    SessionBusyError,
    SessionId,
    Step,
    StepKind,
    TokenUsage,
    Turn,
    TurnAuthor,
    TurnId,
    TurnKind,
    TurnStatus,
    UnknownSessionError,
    UserInputStep,
)
from hellen_harness.psi.contracts.delta import ISessionLeaseBackend
from hellen_harness.psi.contracts.iota import new_dyn_id, new_turn_id


def _validate_lease_participant_id(participant_id: str | None) -> str | None:
    if participant_id is None:
        return None
    if not isinstance(participant_id, str) or not participant_id.strip():
        raise ValueError("participant_id must be a non-empty string or None")
    if participant_id != participant_id.strip() or any(
        character.isspace() for character in participant_id
    ):
        raise ValueError("participant_id must not contain whitespace")
    return participant_id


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
        self._leases: dict[tuple[SessionId, str | None], Lease] = {}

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

    async def append_participant(
        self,
        session_id: SessionId,
        participant: Participant,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Participant:
        self._require_lease(session_id, client_id)
        if participant.session_id != session_id:
            raise ValueError("participant session_id does not match session")
        return await self._store.append_participant(
            session_id,
            participant,
            created_at=now,
        )

    async def get_participant(
        self,
        session_id: SessionId,
        participant_id: str,
    ) -> Participant | None:
        await self.session(session_id)
        return await self._store.get_participant(session_id, participant_id)

    async def list_participants(
        self,
        session_id: SessionId,
        *,
        include_implicit_legacy: bool = True,
    ) -> tuple[Participant, ...]:
        await self.session(session_id)
        return await self._store.list_participants(
            session_id,
            include_implicit_legacy=include_implicit_legacy,
        )

    async def update_participant(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str | None = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Participant:
        self._require_lease(session_id, client_id)
        await self.session(session_id)
        return await self._store.update_participant(
            session_id,
            participant_id,
            status=status,
            metadata=metadata,
            updated_at=now,
        )

    async def update_participant_status(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Participant:
        self._require_lease(session_id, client_id)
        await self.session(session_id)
        return await self._store.update_participant_status(
            session_id,
            participant_id,
            status,
            updated_at=now,
        )

    async def append_pin(
        self,
        session_id: SessionId,
        pin: Pin,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Pin:
        self._require_lease(session_id, client_id)
        if pin.session_id != session_id:
            raise ValueError("pin session_id does not match session")
        return await self._store.append_pin(
            session_id,
            pin,
            created_at=now,
        )

    async def get_pin(self, session_id: SessionId, pin_id: PinId) -> Pin | None:
        await self.session(session_id)
        return await self._store.get_pin(session_id, pin_id)

    async def list_pins(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = False,
    ) -> tuple[Pin, ...]:
        await self.session(session_id)
        return await self._store.list_pins(
            session_id,
            owner=owner,
            active_only=active_only,
        )

    async def append_note(
        self,
        session_id: SessionId,
        note: Note,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Note:
        self._require_lease(session_id, client_id)
        if note.session_id != session_id:
            raise ValueError("note session_id does not match session")
        return await self._store.append_note(
            session_id,
            note,
            created_at=now,
        )

    async def get_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        *,
        owner: DynOwner | str | None = None,
    ) -> Note | None:
        await self.session(session_id)
        return await self._store.get_note(session_id, note_id, owner=owner)

    async def list_notes(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = False,
    ) -> tuple[Note, ...]:
        await self.session(session_id)
        return await self._store.list_notes(
            session_id,
            owner=owner,
            active_only=active_only,
        )

    async def update_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str | None = None,
        *,
        owner: DynOwner | str | None = None,
        client_id: ClientId,
        now: datetime,
    ) -> Note:
        self._require_lease(session_id, client_id)
        await self.session(session_id)
        return await self._store.update_note(
            session_id,
            note_id,
            text,
            owner=owner,
            updated_at=now,
        )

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
            assert turn.kind is not None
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
                        "status": turn.status.value,
                        "kind": turn.kind.value,
                        "owner": str(turn.owner),
                        "sender_participant_id": turn.sender_participant_id,
                        "target_participant_id": turn.target_participant_id,
                        "exchange_id": turn.exchange_id,
                        **(
                            {"finish_reason": turn.finish_reason.value}
                            if turn.finish_reason is not None
                            else {}
                        ),
                        **({"error_code": turn.error_code} if turn.error_code is not None else {}),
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
        participant_id: str | None = None,
    ) -> Lease:
        await self.session(session_id)
        participant = _validate_lease_participant_id(participant_id)
        if self._lease_backend is not None:
            lease = await self._lease_backend.acquire(
                session_id,
                client_id=client_id,
                host=host,
                pid=pid,
                ttl_seconds=ttl_seconds,
                now=now,
                participant_id=participant,
            )
            self._leases[(session_id, lease.participant_id)] = lease
            return lease
        for key, existing in list(self._leases.items()):
            if key[0] == session_id and existing.expired(now):
                self._leases.pop(key, None)
        if participant is None:
            default_key = (session_id, None)
            default_current = self._leases.get(default_key)
            if default_current is not None and default_current.client_id == client_id:
                lease = replace(default_current, heartbeat_at=now)
                self._leases[default_key] = lease
                return lease
            active = [
                lease
                for (lease_session, _), lease in self._leases.items()
                if lease_session == session_id and not lease.expired(now)
            ]
            if active:
                conflict = active[0]
                raise SessionBusyError(
                    str(conflict.client_id),
                    conflict.heartbeat_at.isoformat(),
                )
            lease = Lease(
                client_id=client_id,
                host=host,
                pid=pid,
                acquired_at=now,
                heartbeat_at=now,
                ttl_seconds=ttl_seconds,
                participant_id=None,
            )
            self._leases[default_key] = lease
            return lease
        default_key = (session_id, None)
        default_lease = self._leases.get(default_key)
        if default_lease is not None and not default_lease.expired(now):
            raise SessionBusyError(
                str(default_lease.client_id),
                default_lease.heartbeat_at.isoformat(),
            )
        lane_key = (session_id, participant)
        lane_current = self._leases.get(lane_key)
        if lane_current is not None and lane_current.client_id == client_id:
            lease = replace(lane_current, heartbeat_at=now)
            self._leases[lane_key] = lease
            return lease
        if lane_current is not None:
            raise SessionBusyError(
                str(lane_current.client_id),
                lane_current.heartbeat_at.isoformat(),
            )
        lease = Lease(
            client_id=client_id,
            host=host,
            pid=pid,
            acquired_at=now,
            heartbeat_at=now,
            ttl_seconds=ttl_seconds,
            participant_id=participant,
        )
        self._leases[lane_key] = lease
        return lease

    async def heartbeat(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
        participant_id: str | None = None,
    ) -> Lease:
        participant = _validate_lease_participant_id(participant_id)
        if self._lease_backend is not None:
            lease = await self._lease_backend.heartbeat(
                session_id,
                client_id=client_id,
                now=now,
                participant_id=participant,
            )
            self._leases[(session_id, lease.participant_id)] = lease
            return lease
        current = self._require_lease(
            session_id,
            client_id,
            participant_id=participant,
            any_lane=False,
        )
        lease = replace(current, heartbeat_at=now)
        self._leases[(session_id, current.participant_id)] = lease
        return lease

    async def lease_status(
        self,
        session_id: SessionId,
        *,
        participant_id: str | None = None,
    ) -> Lease | None:
        participant = _validate_lease_participant_id(participant_id)
        if self._lease_backend is not None:
            status = getattr(self._lease_backend, "status", None)
            if callable(status):
                raw = status(session_id, participant_id=participant)
                if hasattr(raw, "__await__"):
                    raw = await raw
                return cast(Lease | None, raw)
            return self._leases.get((session_id, participant))
        lease = self._leases.get((session_id, participant))
        if lease is None:
            return None
        now = self._clock() if self._clock is not None else datetime.now(UTC)
        if lease.expired(now):
            self._leases.pop((session_id, participant), None)
            return None
        return lease

    status = lease_status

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
        status: TurnStatus | str = TurnStatus.COMPLETE,
        finish_reason: FinishReason | str | None = None,
        error_code: str | None = None,
        kind: TurnKind | str | None = None,
        owner: DynOwner | str | None = None,
        sender_participant_id: str | None = None,
        target_participant_id: str | None = None,
        exchange_id: str | None = None,
    ) -> Turn:
        self._require_lease(session_id, client_id)
        history = await self._store.history(session_id)
        resolved_status = status if isinstance(status, TurnStatus) else TurnStatus(status)
        resolved_finish = (
            None
            if finish_reason is None
            else (
                finish_reason
                if isinstance(finish_reason, FinishReason)
                else FinishReason(finish_reason)
            )
        )
        resolved_kind = (
            None if kind is None else (kind if isinstance(kind, TurnKind) else TurnKind(kind))
        )
        resolved_owner: DynOwner = DynOwner.SHARED if owner is None else DynOwner.coerce(owner)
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
            status=resolved_status,
            finish_reason=resolved_finish,
            error_code=error_code,
            kind=resolved_kind,
            owner=resolved_owner,
            sender_participant_id=sender_participant_id,
            target_participant_id=target_participant_id,
            exchange_id=exchange_id,
        )
        return await self._store.append_turn(turn)

    async def append_steps(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        steps: Sequence[Step],
        *,
        client_id: ClientId,
        now: datetime,
        exchange_id: str | None = None,
    ) -> tuple[Step, ...]:
        self._require_lease(session_id, client_id)
        return await self._store.append_steps(
            session_id,
            turn_id,
            steps,
            created_at=now,
            exchange_id=exchange_id,
        )

    async def append_user_input(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        step: UserInputStep,
        *,
        client_id: ClientId,
        now: datetime,
        exchange_id: str | None = None,
    ) -> UserInputStep:
        self._require_lease(session_id, client_id)
        return await self._store.append_user_input(
            session_id,
            turn_id,
            step,
            created_at=now,
            exchange_id=exchange_id,
        )

    async def append_input_step(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        step: UserInputStep,
        *,
        client_id: ClientId,
        now: datetime,
        exchange_id: str | None = None,
    ) -> UserInputStep:
        return await self.append_user_input(
            session_id,
            turn_id,
            step,
            client_id=client_id,
            now=now,
            exchange_id=exchange_id,
        )

    async def list_steps(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
        kind: StepKind | None = None,
    ) -> tuple[Step, ...]:
        await self.session(session_id)
        return await self._store.list_steps(session_id, turn_id=turn_id, kind=kind)

    async def list_user_inputs(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[UserInputStep, ...]:
        await self.session(session_id)
        return await self._store.list_user_inputs(session_id, turn_id=turn_id)

    async def dyn(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[DynTurn, ...]:
        return await self._store.list_dyn(session_id, owner=owner)

    async def write_dyn(
        self,
        session_id: SessionId,
        *,
        at_turn: TurnId | None = None,
        start_turn: TurnId | None = None,
        end_turn: TurnId | None = None,
        start_turn_id: TurnId | None = None,
        end_turn_id: TurnId | None = None,
        covers_from: int | None = None,
        covers_to: int | None = None,
        text: str,
        client_id: ClientId,
        now: datetime,
        status: DynStatus | str = DynStatus.ACTIVE,
        supersedes: DynId | str | None = None,
        owner: DynOwner | str | None = None,
        source: str | None = None,
        usage: TokenUsage | None = None,
    ) -> DynTurn:
        self._require_lease(session_id, client_id)
        session = await self.session(session_id)
        if session.context_mode.value == "static":
            raise ValueError("static session has no dynamic layer")
        range_specified = any(
            value is not None
            for value in (start_turn, end_turn, start_turn_id, end_turn_id, covers_from, covers_to)
        )
        start_raw = start_turn if start_turn is not None else start_turn_id
        end_raw = end_turn if end_turn is not None else end_turn_id
        if at_turn is not None:
            if start_raw is None:
                start_raw = at_turn
            elif start_raw != at_turn:
                raise ValueError("dyn at_turn conflicts with start_turn")
            if end_raw is None:
                end_raw = at_turn
        if start_raw is None:
            raise ValueError("write_dyn requires at_turn or start_turn/end_turn")
        if end_raw is None:
            end_raw = start_raw
        start_id = TurnId(str(start_raw))
        end_id = TurnId(str(end_raw))
        try:
            resolved_status = status if isinstance(status, DynStatus) else DynStatus(status)
        except ValueError as error:
            raise ValueError(f"invalid dyn status: {status!r}") from error
        resolved_owner = DynOwner.SHARED if owner is None else DynOwner.coerce(owner)
        full_history = await self._store.history(session_id)
        history = tuple(
            turn for turn in full_history if turn.owner.is_shared or turn.owner == resolved_owner
        )
        start_indices = [index for index, turn in enumerate(history) if turn.id == start_id]
        end_indices = [index for index, turn in enumerate(history) if turn.id == end_id]
        if not start_indices:
            full_start_found = any(turn.id == start_id for turn in full_history)
            if not range_specified and at_turn is not None and not full_start_found:
                raise KeyError(f"unknown turn: {at_turn}")
            raise ValueError(
                f"dyn range start turn {start_id!r} is out of range for owner-visible history"
            )
        if not end_indices:
            raise ValueError(
                f"dyn range end turn {end_id!r} is out of range for owner-visible history"
            )
        start_pos = start_indices[0]
        end_pos = end_indices[0]
        if start_pos > end_pos:
            raise ValueError("dyn range start turn is after end turn (out of range)")
        if covers_from is not None and covers_from != start_pos:
            raise ValueError("dyn covers_from does not match range (out of range)")
        if covers_to is not None and covers_to != end_pos:
            raise ValueError("dyn covers_to does not match range (out of range)")
        supersedes_id: DynId | None = None if supersedes is None else DynId(str(supersedes))
        new_positions = set(range(start_pos, end_pos + 1))
        existing_dyns = await self._store.list_dyn(session_id)
        if supersedes_id is not None:
            target = next(
                (item for item in existing_dyns if str(item.id) == str(supersedes_id)),
                None,
            )
            if target is not None and target.owner != resolved_owner:
                raise ValueError("dyn cannot supersede a summary owned by another owner")
        for existing in existing_dyns:
            if existing.owner != resolved_owner:
                continue
            ex_start_indices = [
                index for index, turn in enumerate(history) if turn.id == existing.start_turn
            ]
            ex_end_indices = [
                index for index, turn in enumerate(history) if turn.id == existing.end_turn
            ]
            if ex_start_indices and ex_end_indices:
                ex_start = ex_start_indices[0]
                ex_end = ex_end_indices[0]
                if ex_start > ex_end:
                    ex_start, ex_end = ex_end, ex_start
                existing_positions = set(range(ex_start, ex_end + 1))
            else:
                existing_positions = set(range(existing.covers_from, existing.covers_to + 1))
            if not (new_positions & existing_positions):
                continue
            if supersedes_id is not None and str(supersedes_id) == str(existing.id):
                continue
            raise ValueError(f"dyn range overlaps existing summary {existing.id!r}")
        dyn = DynTurn(
            id=new_dyn_id(),
            session_id=session_id,
            static_turn_id=start_id,
            covers_from=start_pos,
            covers_to=end_pos,
            text=text,
            author=DynAuthor.AGENT,
            created_at=now,
            supersedes=supersedes_id,
            start_turn_id=start_id,
            end_turn_id=end_id,
            status=resolved_status,
            owner=resolved_owner,
            source=source,
            usage=usage,
        )
        return await self._store.append_dyn(dyn)

    async def release(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
        participant_id: str | None = None,
    ) -> None:
        participant = _validate_lease_participant_id(participant_id)
        if self._lease_backend is not None:
            await self._lease_backend.release(
                session_id,
                client_id=client_id,
                now=now,
                participant_id=participant,
            )
            self._leases.pop((session_id, participant), None)
            return
        self._require_lease(
            session_id,
            client_id,
            participant_id=participant,
            any_lane=False,
        )
        del self._leases[(session_id, participant)]

    def _require_lease(
        self,
        session_id: SessionId,
        client_id: ClientId,
        *,
        participant_id: str | None = None,
        any_lane: bool = True,
    ) -> Lease:
        if participant_id is not None:
            current = self._leases.get((session_id, participant_id))
            if current is None or current.client_id != client_id:
                raise LeaseMismatchError("operation requires the lease holder")
            return current
        current = self._leases.get((session_id, None))
        if current is not None and current.client_id == client_id:
            return current
        if any_lane:
            for (lease_session, lease_participant), lease in self._leases.items():
                if (
                    lease_session == session_id
                    and lease_participant is not None
                    and lease.client_id == client_id
                ):
                    return lease
        raise LeaseMismatchError("operation requires the lease holder")


__all__ = ["ArchiveSessionLog"]
