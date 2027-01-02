"""Порты рантайма: журнал сессий и responder."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_axis.psi.contracts.alpha import Entity
from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.psi.contracts.alpha import (
    Approval,
    Budget,
    ChatRequest,
    ChatResult,
    ClientId,
    CompactionCheckpoint,
    CompactionId,
    CompactionStatus,
    ContentBlock,
    ContextMode,
    ContextSettings,
    DynId,
    DynOwner,
    DynStatus,
    DynTurn,
    FinishReason,
    Lease,
    LogRecord,
    Note,
    NoteAuthor,
    NoteId,
    Participant,
    ParticipantStatus,
    Pin,
    PinAuthor,
    PinId,
    ResponderReply,
    Session,
    SessionId,
    SessionProfile,
    Step,
    StreamChunk,
    StreamEvent,
    Summary,
    TokenUsage,
    Turn,
    TurnAuthor,
    TurnId,
    TurnKind,
    TurnStatus,
    UserInputStep,
)


class ISessionLog(Protocol):
    """Что рантайму нужно от летописи; ledger не знает модель."""

    async def create_session(self, session: Session) -> Session: ...

    async def session(self, session_id: SessionId) -> Session: ...

    async def sessions(self) -> tuple[Session, ...]: ...

    async def read(self, session_id: SessionId) -> tuple[LogRecord, ...]: ...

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
    ) -> Lease: ...

    async def heartbeat(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
        participant_id: str | None = None,
    ) -> Lease: ...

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
    ) -> Turn: ...

    async def append_steps(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        steps: tuple[Step, ...],
        *,
        client_id: ClientId,
        now: datetime,
        exchange_id: str | None = None,
    ) -> tuple[Step, ...]: ...

    async def append_user_input(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        step: UserInputStep,
        *,
        client_id: ClientId,
        now: datetime,
        exchange_id: str | None = None,
    ) -> UserInputStep: ...

    async def list_steps(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[Step, ...]: ...

    async def list_user_inputs(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[UserInputStep, ...]: ...

    async def append_participant(
        self,
        session_id: SessionId,
        participant: Participant,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Participant: ...

    async def get_participant(
        self,
        session_id: SessionId,
        participant_id: str,
    ) -> Participant | None: ...

    async def list_participants(
        self,
        session_id: SessionId,
        *,
        include_implicit_legacy: bool = True,
    ) -> tuple[Participant, ...]: ...

    async def update_participant(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str | None = None,
        metadata: Mapping[str, object] | None = None,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Participant: ...

    async def update_participant_status(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Participant: ...

    async def append_pin(
        self,
        session_id: SessionId,
        pin: Pin,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Pin: ...

    async def get_pin(self, session_id: SessionId, pin_id: PinId) -> Pin | None: ...

    async def list_pins(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = False,
    ) -> tuple[Pin, ...]: ...

    async def append_note(
        self,
        session_id: SessionId,
        note: Note,
        *,
        client_id: ClientId,
        now: datetime,
    ) -> Note: ...

    async def get_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        *,
        owner: DynOwner | str | None = None,
    ) -> Note | None: ...

    async def list_notes(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = False,
    ) -> tuple[Note, ...]: ...

    async def update_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str | None = None,
        *,
        owner: DynOwner | str | None = None,
        client_id: ClientId,
        now: datetime,
    ) -> Note: ...

    async def dyn(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[DynTurn, ...]: ...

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
    ) -> DynTurn: ...

    async def release(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
        participant_id: str | None = None,
    ) -> None: ...


class ISessionLeaseBackend(Protocol):
    """Опциональный backend lease для ArchiveSessionLog.

    Runtime может передать адаптер к своему SessionLeaseManager; standalone
    harness использует in-memory fallback.
    """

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
    ) -> Lease: ...

    async def heartbeat(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
        participant_id: str | None = None,
    ) -> Lease: ...

    async def release(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
        participant_id: str | None = None,
    ) -> None: ...


class IAgentRuntime(Protocol):
    """Что HTTP/CLI нужно от рантайма; psi реализует структурно."""

    async def create_session(
        self,
        role_id: str,
        *,
        cwd: str | None = None,
        project: str | None = None,
        context_mode: ContextMode = ContextMode.DYNAMIC,
        budget: Budget | None = None,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
        parent_session: SessionId | None = None,
        profile: SessionProfile | None = None,
    ) -> Session: ...

    async def list_sessions(self) -> tuple[Session, ...]: ...

    async def history(self, session_id: SessionId) -> tuple[Turn, ...]: ...

    async def line(self, session_id: SessionId) -> tuple[Turn, ...]: ...

    async def send(
        self,
        session_id: SessionId,
        text: str,
        *,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
        blocks: Sequence[ContentBlock] | None = None,
        attachments: Sequence[BlobRef] | None = None,
        participant_id: str | None = None,
        target_participant_id: str | None = None,
        exchange_id: str | None = None,
    ) -> ChatResult: ...

    def stream(
        self,
        session_id: SessionId,
        text: str,
        *,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
        blocks: Sequence[ContentBlock] | None = None,
        attachments: Sequence[BlobRef] | None = None,
        participant_id: str | None = None,
        target_participant_id: str | None = None,
        exchange_id: str | None = None,
    ) -> AsyncIterator[StreamEvent]: ...

    async def edit(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        text: str,
        *,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
    ) -> ChatResult: ...

    async def regenerate(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        *,
        actor: Actor = Actor.USER,
        approval_id: str | None = None,
        participant_id: str | None = None,
        target_participant_id: str | None = None,
        exchange_id: str | None = None,
    ) -> ChatResult: ...

    async def list_roles(self) -> tuple[Entity, ...]: ...
    async def update_participant(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Participant: ...

    async def append_pin(
        self,
        session_id: SessionId,
        pin: Pin | str,
        *,
        pin_id: PinId | None = None,
        author: PinAuthor | str = PinAuthor.USER,
        supersedes: PinId | str | None = None,
        owner: DynOwner | str | None = None,
    ) -> Pin: ...
    async def write_pin(
        self,
        session_id: SessionId,
        text: str,
        *,
        pin_id: PinId | None = None,
        author: PinAuthor | str = PinAuthor.USER,
        supersedes: PinId | str | None = None,
        owner: DynOwner | str | None = None,
    ) -> Pin: ...

    async def pins(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = True,
    ) -> tuple[Pin, ...]: ...

    async def get_pin(self, session_id: SessionId, pin_id: PinId) -> Pin | None: ...

    async def append_note(
        self,
        session_id: SessionId,
        note: Note | str,
        *,
        note_id: NoteId | None = None,
        author: NoteAuthor | str = NoteAuthor.AGENT,
        supersedes: NoteId | str | None = None,
        owner: DynOwner | str | None = None,
        updated_at: datetime | None = None,
    ) -> Note: ...

    async def write_note(
        self,
        session_id: SessionId,
        note: Note | str,
        *,
        note_id: NoteId | None = None,
        author: NoteAuthor | str = NoteAuthor.AGENT,
        supersedes: NoteId | str | None = None,
        owner: DynOwner | str | None = None,
        updated_at: datetime | None = None,
    ) -> Note: ...

    async def create_note(
        self,
        session_id: SessionId,
        note: Note | str,
        *,
        note_id: NoteId | None = None,
        author: NoteAuthor | str = NoteAuthor.AGENT,
        supersedes: NoteId | str | None = None,
        owner: DynOwner | str | None = None,
        updated_at: datetime | None = None,
    ) -> Note: ...

    async def notes(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = True,
    ) -> tuple[Note, ...]: ...

    async def list_notes(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = True,
    ) -> tuple[Note, ...]: ...

    async def get_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        *,
        owner: DynOwner | str | None = None,
    ) -> Note | None: ...

    async def update_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str | None = None,
        *,
        owner: DynOwner | str | None = None,
    ) -> Note: ...

    async def revise_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str,
        *,
        new_id: NoteId | None = None,
        author: NoteAuthor | str | None = None,
        owner: DynOwner | str | None = None,
    ) -> Note: ...

    async def supersede_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str,
        *,
        new_id: NoteId | None = None,
        author: NoteAuthor | str | None = None,
        owner: DynOwner | str | None = None,
    ) -> Note: ...

    async def write_summary(
        self,
        session_id: SessionId,
        turn_id: TurnId | None = None,
        text: str | None = None,
        **kwargs: Any,
    ) -> DynTurn: ...

    async def summaries(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[DynTurn, ...]: ...

    async def steps(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[Step, ...]: ...

    async def user_inputs(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[UserInputStep, ...]: ...

    async def append_user_input(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        step: UserInputStep,
        *,
        exchange_id: str | None = None,
    ) -> UserInputStep: ...

    async def context_settings(self, session_id: SessionId) -> ContextSettings: ...

    async def line_tip(self, session_id: SessionId) -> TurnId | None: ...

    async def set_line_tip(self, session_id: SessionId, tip: TurnId) -> None: ...

    async def set_context(
        self, session_id: SessionId, settings: ContextSettings
    ) -> ContextSettings: ...

    async def create_compaction_checkpoint(
        self,
        session_id: SessionId,
        text: str,
        *,
        checkpoint_id: CompactionId | None = None,
        turn_ids: tuple[TurnId, ...] | None = None,
        owner: DynOwner | str | None = None,
        status: CompactionStatus | str = CompactionStatus.ACTIVE,
        supersedes: CompactionId | str | None = None,
        sealed: bool = True,
    ) -> CompactionCheckpoint: ...

    async def compaction_checkpoints(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[CompactionCheckpoint, ...]: ...

    async def list_compaction_checkpoints(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[CompactionCheckpoint, ...]: ...

    async def get_compaction_checkpoint(
        self,
        session_id: SessionId,
        checkpoint_id: CompactionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> CompactionCheckpoint | None: ...

    async def summarize_range(
        self,
        session_id: SessionId,
        turn_ids: tuple[TurnId, ...],
        ratio: float,
        *,
        owner: DynOwner | str | None = None,
    ) -> Summary: ...

    async def range_summaries(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[Summary, ...]: ...

    async def list_approvals(self) -> tuple[Approval, ...]: ...

    async def approve(
        self,
        approval_id: str,
        *,
        by: str | None = None,
        principal: str | None = None,
    ) -> Approval: ...

    async def deny(
        self,
        approval_id: str,
        reason: str = "",
        *,
        by: str | None = None,
        principal: str | None = None,
    ) -> Approval: ...


class IResponder(Protocol):
    """Кто производит ответ агента; в первом срезе — echo."""

    async def respond(self, request: ChatRequest) -> ResponderReply: ...


@runtime_checkable
class IStreamingResponder(Protocol):
    """Responder, умеющий отдавать ответ кусками."""

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]: ...


__all__ = [
    "IAgentRuntime",
    "IResponder",
    "ISessionLeaseBackend",
    "ISessionLog",
    "IStreamingResponder",
]
