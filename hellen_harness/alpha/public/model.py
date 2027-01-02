"""DTO и идентификаторы сессионной модели harness."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, ClassVar, NewType

from hellen_alphabet.psi.contracts.alpha import Address, Kind
from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.alpha.public.usage import TokenUsage

if TYPE_CHECKING:
    from hellen_harness.alpha.public.identity import SessionProfile

# ------------------------------------------------------------------ ids
SessionId = NewType("SessionId", str)
SessionTopicId = NewType("SessionTopicId", str)
TopicId = SessionTopicId
TurnId = NewType("TurnId", str)
DynId = NewType("DynId", str)
PinId = NewType("PinId", str)
NoteId = NewType("NoteId", str)
EffectId = NewType("EffectId", str)
SummaryId = NewType("SummaryId", str)
CompactionId = NewType("CompactionId", str)
ClientId = NewType("ClientId", str)


# --------------------------------------------------------------- errors
class SchemaTooNewError(ValueError):
    """Запись/хранилище из будущей версии схемы."""


class RecordDecodeError(ValueError):
    """Известный вид записи имеет плохой payload."""


class StoreNotInitializedError(RuntimeError):
    """Хранилище ещё не создано."""


class SessionExistsError(RuntimeError):
    """Сессия с таким id уже есть."""


class UnknownSessionError(LookupError):
    """Сессии нет."""


class SessionBusyError(RuntimeError):
    """Сессию уже держит другой клиент."""

    def __init__(self, holder: str, since: str) -> None:
        self.holder = holder
        self.since = since
        super().__init__(f"session is busy: {holder} since {since}")


class LeaseMismatchError(RuntimeError):
    """Операция требует lease, а его нет или он чужой."""


class UnknownSummaryError(LookupError):
    """Выжимки нет."""


class ParticipantNotFoundError(LookupError, ValueError):
    """Участник сессии не найден."""

    code = "participant_not_found"


class ParticipantDisabledError(ValueError):
    """Участник отключён."""

    code = "participant_disabled"


class ParticipantNotAgentError(ValueError):
    """Участник не является агентом."""

    code = "participant_not_agent"


# --------------------------------------------------------------- kinds
SESSION_CREATED = Kind("session_created")
TURN_USER = Kind("turn_user")
TURN_AGENT = Kind("turn_agent")
EVENT = Kind("event")
DYN = Kind("dyn")
PIN = Kind("pin")
EFFECT = Kind("effect")
ATTACHMENT = Kind("attachment")
LEASE = Kind("lease")
ERROR = Kind("error")
BUILTIN_KINDS: tuple[Kind, ...] = (
    SESSION_CREATED,
    TURN_USER,
    TURN_AGENT,
    EVENT,
    DYN,
    PIN,
    EFFECT,
    ATTACHMENT,
    LEASE,
    ERROR,
)
TURN_KINDS: frozenset[Kind] = frozenset({TURN_USER, TURN_AGENT})


def is_builtin(kind: Kind) -> bool:
    return kind in BUILTIN_KINDS


# ------------------------------------------------------------- context
class ContextMode(StrEnum):
    DYNAMIC = "dynamic"
    STATIC = "static"


@dataclass(frozen=True, slots=True)
class Budget:
    turns: int | None = None
    tokens_in: int | None = None
    minutes: int | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("turns", self.turns),
            ("tokens_in", self.tokens_in),
            ("minutes", self.minutes),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"budget.{name} must be a positive integer or None")


# ------------------------------------------------------------ addresses
LEDGER_AUTHORITY = "ledger"


def session_address(session_id: SessionId) -> Address:
    return Address(authority=LEDGER_AUTHORITY, type="session", id=str(session_id))


def turn_address(turn_id: TurnId) -> Address:
    return Address(authority=LEDGER_AUTHORITY, type="turn", id=str(turn_id))


def summary_address(summary_id: SummaryId) -> Address:
    return Address(authority=LEDGER_AUTHORITY, type="summary", id=str(summary_id))


# ---------------------------------------------------------- participant
class ParticipantKind(StrEnum):
    USER = "user"
    AGENT = "agent"


class ParticipantStatus(StrEnum):
    ACTIVE = "active"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True)
class Participant:
    """First-class участник сессии (ADR-0011)."""

    participant_id: str
    session_id: SessionId
    kind: ParticipantKind
    display_name: str
    role_id: str | None = None
    profile_key: str | None = None
    status: ParticipantStatus = ParticipantStatus.ACTIVE
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.participant_id, str) or not self.participant_id.strip():
            raise ValueError("participant_id must be non-empty")
        if self.participant_id != self.participant_id.strip():
            raise ValueError("participant_id must not have surrounding whitespace")
        if any(character.isspace() for character in self.participant_id):
            raise ValueError("participant_id must not contain whitespace")
        if not str(self.session_id).strip():
            raise ValueError("participant session_id must be non-empty")
        if not isinstance(self.kind, ParticipantKind):
            object.__setattr__(self, "kind", ParticipantKind(self.kind))
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError("participant display_name must be non-empty")
        for name, value in (("role_id", self.role_id), ("profile_key", self.profile_key)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"participant {name} must be non-empty string or None")
        if self.status is None:
            object.__setattr__(self, "status", ParticipantStatus.ACTIVE)
        elif not isinstance(self.status, ParticipantStatus):
            object.__setattr__(self, "status", ParticipantStatus(self.status))
        if not isinstance(self.metadata, Mapping):
            raise ValueError("participant metadata must be a mapping")
        normalized: dict[str, Any] = {}
        for key, value in self.metadata.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("participant metadata keys must be non-empty strings")
            normalized[key] = value
        try:
            json.dumps(normalized, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("participant metadata must be JSON-serializable") from error
        object.__setattr__(self, "metadata", normalized)

    @classmethod
    def default_user(cls, session_id: SessionId) -> Participant:
        return cls(
            participant_id="user",
            session_id=session_id,
            kind=ParticipantKind.USER,
            display_name="User",
        )

    @property
    def id(self) -> str:
        return self.participant_id

    @property
    def is_active(self) -> bool:
        return self.status is ParticipantStatus.ACTIVE


# -------------------------------------------------------------- session
@dataclass(frozen=True, slots=True)
class Session:
    id: SessionId
    role: str
    cwd: str | None
    created_at: datetime
    project: str | None = None
    context_mode: ContextMode = ContextMode.DYNAMIC
    parent_session: SessionId | None = None
    budget: Budget | None = None
    role_rev: int | None = None
    profile: SessionProfile | None = None
    participants: tuple[Participant, ...] = ()
    topic_id: SessionTopicId | None = None
    pinned: bool = False
    pin_order: int | None = None

    def __post_init__(self) -> None:
        if not str(self.id):
            raise ValueError("session id must be non-empty")
        if not self.role.strip():
            raise ValueError("session role must be non-empty")
        if self.cwd is not None and (not isinstance(self.cwd, str) or not self.cwd.strip()):
            raise ValueError("session cwd must be non-empty or None")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("session created_at must be timezone-aware")
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        if not isinstance(self.context_mode, ContextMode):
            object.__setattr__(self, "context_mode", ContextMode(self.context_mode))
        if self.context_mode is ContextMode.STATIC and self.parent_session is not None:
            raise ValueError("static session cannot inherit another session")
        if self.role_rev is not None and (
            isinstance(self.role_rev, bool)
            or not isinstance(self.role_rev, int)
            or self.role_rev < 0
        ):
            raise ValueError("session role_rev must be a non-negative integer or None")
        if self.profile is not None:
            from hellen_harness.alpha.public.identity import SessionProfile

            if not isinstance(self.profile, SessionProfile):
                raise ValueError("session profile must be SessionProfile or None")
        if self.topic_id is not None:
            if not isinstance(self.topic_id, str) or not self.topic_id.strip():
                raise ValueError("session topic_id must be a non-empty string or None")
            if self.topic_id != self.topic_id.strip():
                raise ValueError("session topic_id must not have surrounding whitespace")
        if not isinstance(self.pinned, bool):
            raise ValueError("session pinned must be bool")
        if self.pin_order is not None and (
            isinstance(self.pin_order, bool)
            or not isinstance(self.pin_order, int)
            or self.pin_order < 0
        ):
            raise ValueError("session pin_order must be a non-negative integer or None")
        participants = () if self.participants is None else tuple(self.participants)
        for participant in participants:
            if not isinstance(participant, Participant):
                raise ValueError("session participants must contain Participant")
            if participant.session_id != self.id:
                raise ValueError("participant session_id must match session id")
        object.__setattr__(self, "participants", participants)

    @property
    def address(self) -> Address:
        return session_address(self.id)

    @property
    def topic(self) -> SessionTopicId | None:
        return self.topic_id


# ------------------------------------------------------------- session topic
@dataclass(frozen=True, slots=True)
class SessionTopic:
    """Organizational session topic inside the session archive (not ACL)."""

    id: SessionTopicId
    title: str
    description: str | None = None
    icon: str | None = None
    color: str | None = None
    pinned: bool = False
    pin_order: int | None = None
    order: int | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("topic id must be a non-empty string")
        if self.id != self.id.strip():
            raise ValueError("topic id must not have surrounding whitespace")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("topic title must be a non-empty string")
        object.__setattr__(self, "title", self.title.strip())
        for field_name in ("description", "icon", "color"):
            value = getattr(self, field_name)
            if value is not None:
                if not isinstance(value, str):
                    raise ValueError(f"topic {field_name} must be a string or None")
                normalized = value.strip()
                object.__setattr__(self, field_name, normalized or None)
        if not isinstance(self.pinned, bool):
            raise ValueError("topic pinned must be bool")
        for field_name in ("pin_order", "order"):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"topic {field_name} must be a non-negative integer or None")
        if not isinstance(self.created_at, datetime):
            raise ValueError("topic created_at must be a datetime")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("topic created_at must be timezone-aware")
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        if self.updated_at is None:
            object.__setattr__(self, "updated_at", self.created_at)
        else:
            if not isinstance(self.updated_at, datetime):
                raise ValueError("topic updated_at must be a datetime")
            if self.updated_at.tzinfo is None or self.updated_at.utcoffset() is None:
                raise ValueError("topic updated_at must be timezone-aware")
            object.__setattr__(self, "updated_at", self.updated_at.astimezone(UTC))


# ----------------------------------------------------------------- turn
class TurnAuthor(StrEnum):
    USER = "user"
    AGENT = "agent"


class DynOwner(str):
    """Владелец/видимость dyn-выжимки: shared или participant:<id>."""

    SHARED: ClassVar[DynOwner]
    PARTICIPANT_PREFIX: ClassVar[str] = "participant:"

    def __new__(cls, value: object = "shared") -> DynOwner:
        if isinstance(value, DynOwner):
            return value
        if value is None:
            return str.__new__(cls, "shared")
        if not isinstance(value, str):
            raise ValueError("dyn owner must be a string")
        if value == "shared":
            return str.__new__(cls, "shared")
        if value.startswith(cls.PARTICIPANT_PREFIX):
            participant_id = value[len(cls.PARTICIPANT_PREFIX) :]
            if not participant_id or participant_id != participant_id.strip():
                raise ValueError("dyn owner participant id must be non-empty")
            if any(character.isspace() for character in participant_id):
                raise ValueError("dyn owner participant id must not contain whitespace")
            return str.__new__(cls, f"{cls.PARTICIPANT_PREFIX}{participant_id}")
        raise ValueError("dyn owner must be 'shared' or 'participant:<id>'")

    @classmethod
    def shared(cls) -> DynOwner:
        return cls("shared")

    @classmethod
    def participant(cls, participant_id: str) -> DynOwner:
        if not isinstance(participant_id, str):
            raise ValueError("participant id must be a string")
        return cls(f"{cls.PARTICIPANT_PREFIX}{participant_id}")

    @classmethod
    def coerce(cls, value: object) -> DynOwner:
        return value if isinstance(value, DynOwner) else cls(value)

    @property
    def value(self) -> str:
        return str(self)

    @property
    def is_shared(self) -> bool:
        return str(self) == "shared"

    @property
    def participant_id(self) -> str | None:
        if self.is_shared:
            return None
        return str(self)[len(self.PARTICIPANT_PREFIX) :]

    @property
    def visibility(self) -> str:
        return "shared" if self.is_shared else "participant"


DynOwner.SHARED = DynOwner("shared")


class TurnStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class FinishReason(StrEnum):
    STOP = "stop"
    MAX_OUTPUT = "max_output"
    INTERRUPTED = "interrupted"
    ERROR = "error"
    BUDGET_EXHAUSTED = "budget_exhausted"


TurnFinishReason = FinishReason

USER_TURN_STATUSES = frozenset({TurnStatus.COMPLETE})
AGENT_TURN_STATUSES = frozenset(
    {
        TurnStatus.COMPLETE,
        TurnStatus.PARTIAL,
        TurnStatus.INTERRUPTED,
        TurnStatus.FAILED,
    }
)


class TurnKind(StrEnum):
    USER_MESSAGE = "user_message"
    AGENT_RUN = "agent_run"


@dataclass(frozen=True, slots=True)
class Turn:
    id: TurnId
    session_id: SessionId
    author: TurnAuthor
    text: str
    created_at: datetime
    parent_id: TurnId | None = None
    branch: int = 0
    frame_id: str | None = None
    attachments: tuple[BlobRef, ...] = ()
    status: TurnStatus = TurnStatus.COMPLETE
    finish_reason: FinishReason | None = None
    error_code: str | None = None
    kind: TurnKind | None = None
    owner: DynOwner = DynOwner.SHARED
    sender_participant_id: str | None = None
    target_participant_id: str | None = None
    exchange_id: str | None = None

    def __post_init__(self) -> None:
        if not str(self.id):
            raise ValueError("turn id must be non-empty")
        if not str(self.session_id):
            raise ValueError("turn session_id must be non-empty")
        if not isinstance(self.author, TurnAuthor):
            object.__setattr__(self, "author", TurnAuthor(self.author))
        if self.status is None:
            object.__setattr__(self, "status", TurnStatus.COMPLETE)
        elif not isinstance(self.status, TurnStatus):
            object.__setattr__(self, "status", TurnStatus(self.status))
        if self.author is TurnAuthor.USER and self.status not in USER_TURN_STATUSES:
            raise ValueError("user turn status must be complete")
        if self.author is TurnAuthor.AGENT and self.status not in AGENT_TURN_STATUSES:
            raise ValueError("invalid agent turn status")
        default_kind = (
            TurnKind.USER_MESSAGE if self.author is TurnAuthor.USER else TurnKind.AGENT_RUN
        )
        if self.kind is None:
            resolved_kind = default_kind
        elif not isinstance(self.kind, TurnKind):
            resolved_kind = TurnKind(self.kind)
        else:
            resolved_kind = self.kind
        if self.author is TurnAuthor.USER and resolved_kind is not TurnKind.USER_MESSAGE:
            raise ValueError("user_message turn kind requires user author")
        if self.author is TurnAuthor.AGENT and resolved_kind is not TurnKind.AGENT_RUN:
            raise ValueError("agent_run turn kind requires agent author")
        object.__setattr__(self, "kind", resolved_kind)
        if self.owner is None:
            resolved_owner = DynOwner.SHARED
        elif isinstance(self.owner, DynOwner):
            resolved_owner = self.owner
        else:
            try:
                resolved_owner = DynOwner(self.owner)
            except ValueError as error:
                raise ValueError(f"invalid turn owner: {self.owner!r}") from error
        object.__setattr__(self, "owner", resolved_owner)
        default_sender = "user" if self.author is TurnAuthor.USER else "agent"
        sender = (
            default_sender if self.sender_participant_id is None else self.sender_participant_id
        )
        if (
            not isinstance(sender, str)
            or not sender.strip()
            or sender != sender.strip()
            or any(character.isspace() for character in sender)
        ):
            raise ValueError("turn sender_participant_id must be a non-empty id")
        object.__setattr__(self, "sender_participant_id", sender)
        for field_name, value in (
            ("target_participant_id", self.target_participant_id),
            ("exchange_id", self.exchange_id),
        ):
            if value is None:
                continue
            if (
                not isinstance(value, str)
                or not value.strip()
                or value != value.strip()
                or any(character.isspace() for character in value)
            ):
                raise ValueError(f"turn {field_name} must be a non-empty id or None")
        if not isinstance(self.text, str):
            raise ValueError("turn text must be a string")
        if self.status is TurnStatus.COMPLETE and not self.text.strip():
            raise ValueError("complete turn text must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("turn created_at must be timezone-aware")
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        if self.finish_reason is not None and not isinstance(self.finish_reason, FinishReason):
            object.__setattr__(self, "finish_reason", FinishReason(self.finish_reason))
        if self.error_code is not None and (
            not isinstance(self.error_code, str) or not self.error_code.strip()
        ):
            raise ValueError("turn error_code must be non-empty string or None")
        if self.parent_id == self.id:
            raise ValueError("turn cannot be its own parent")
        if isinstance(self.branch, bool) or not isinstance(self.branch, int) or self.branch < 0:
            raise ValueError("turn branch must be a non-negative integer")
        if self.author is TurnAuthor.AGENT and self.frame_id is None:
            raise ValueError("agent turn requires frame_id")
        if self.author is TurnAuthor.USER and self.frame_id is not None:
            raise ValueError("user turn cannot carry frame_id")
        attachments = () if self.attachments is None else tuple(self.attachments)
        for attachment in attachments:
            if not isinstance(attachment, BlobRef):
                raise ValueError("turn attachments must contain BlobRef")
        object.__setattr__(self, "attachments", attachments)

    @property
    def address(self) -> Address:
        return turn_address(self.id)

    @property
    def is_shared_owner(self) -> bool:
        return self.owner.is_shared

    @property
    def owner_participant_id(self) -> str | None:
        return self.owner.participant_id


# ------------------------------------------------------------------ dyn
class DynAuthor(StrEnum):
    AGENT = "agent"
    FALLBACK = "fallback"


class DynStatus(StrEnum):
    """Статус dyn-выжимки (ADR-0011)."""

    ACTIVE = "active"
    COMPLETE = "complete"
    OK = "ok"
    PARTIAL = "partial"
    STALE = "stale"
    SUPERSEDED = "superseded"
    UNKNOWN = "unknown"


DYN_APPLICABLE_STATUSES = frozenset({DynStatus.ACTIVE, DynStatus.COMPLETE, DynStatus.OK})


@dataclass(frozen=True, slots=True)
class DynTurn:
    id: DynId
    session_id: SessionId
    static_turn_id: TurnId
    covers_from: int
    covers_to: int
    text: str
    author: DynAuthor
    created_at: datetime
    supersedes: DynId | None = None
    dyn_parent: DynId | None = None
    start_turn_id: TurnId | None = None
    end_turn_id: TurnId | None = None
    status: DynStatus = DynStatus.ACTIVE
    owner: DynOwner = DynOwner.SHARED
    source: str | None = None
    usage: TokenUsage | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("id", self.id),
            ("session_id", self.session_id),
            ("static_turn_id", self.static_turn_id),
        ):
            if not str(value):
                raise ValueError(f"dyn {name} must be non-empty")
        if not self.text.strip():
            raise ValueError("dyn text must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("dyn created_at must be timezone-aware")
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        if not isinstance(self.author, DynAuthor):
            object.__setattr__(self, "author", DynAuthor(self.author))
        for name, position in (
            ("covers_from", self.covers_from),
            ("covers_to", self.covers_to),
        ):
            if isinstance(position, bool) or not isinstance(position, int) or position < 0:
                raise ValueError(f"dyn {name} must be a non-negative integer")
        if self.covers_to < self.covers_from:
            raise ValueError("dyn covers_to must be >= covers_from")
        if self.supersedes == self.id:
            raise ValueError("dyn turn cannot supersede itself")
        start_turn_id = self.start_turn_id or self.static_turn_id
        end_turn_id = self.end_turn_id or start_turn_id
        for name, value in (
            ("start_turn_id", start_turn_id),
            ("end_turn_id", end_turn_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"dyn {name} must be a non-empty TurnId")
        object.__setattr__(self, "start_turn_id", start_turn_id)
        object.__setattr__(self, "end_turn_id", end_turn_id)
        if self.status is None:
            object.__setattr__(self, "status", DynStatus.ACTIVE)
        elif not isinstance(self.status, DynStatus):
            object.__setattr__(self, "status", DynStatus(self.status))
        if self.owner is None:
            object.__setattr__(self, "owner", DynOwner.SHARED)
        elif not isinstance(self.owner, DynOwner):
            try:
                object.__setattr__(self, "owner", DynOwner(self.owner))
            except ValueError as error:
                raise ValueError(f"invalid dyn owner: {self.owner!r}") from error
        if self.source is not None and (
            not isinstance(self.source, str) or not self.source.strip()
        ):
            raise ValueError("dyn source must be non-empty string or None")
        if self.usage is not None and not isinstance(self.usage, TokenUsage):
            raise ValueError("dyn usage must be TokenUsage or None")

    @property
    def start_turn(self) -> TurnId:
        return self.start_turn_id or self.static_turn_id

    @property
    def end_turn(self) -> TurnId:
        return self.end_turn_id or self.start_turn

    @property
    def is_range(self) -> bool:
        return self.start_turn != self.end_turn

    @property
    def applicable(self) -> bool:
        return self.status in DYN_APPLICABLE_STATUSES

    @property
    def owner_participant_id(self) -> str | None:
        return self.owner.participant_id

    @property
    def is_shared_owner(self) -> bool:
        return self.owner.is_shared


DynSummary = DynTurn


# ---------------------------------------------------------------- lease
class LeaseEvent(StrEnum):
    ACQUIRED = "acquired"
    HEARTBEAT = "heartbeat"
    RELEASED = "released"
    TAKEN_OVER = "taken_over"


@dataclass(frozen=True, slots=True)
class Lease:
    client_id: ClientId
    host: str
    pid: int
    acquired_at: datetime
    heartbeat_at: datetime
    ttl_seconds: int
    participant_id: str | None = None

    def __post_init__(self) -> None:
        if not str(self.client_id):
            raise ValueError("lease client_id must be non-empty")
        if self.participant_id is not None:
            if not isinstance(self.participant_id, str) or not self.participant_id.strip():
                raise ValueError("lease participant_id must be a non-empty string or None")
            if self.participant_id != self.participant_id.strip() or any(
                character.isspace() for character in self.participant_id
            ):
                raise ValueError("lease participant_id must not contain whitespace")
        if not self.host.strip():
            raise ValueError("lease host must be non-empty")
        for name, number in (("pid", self.pid), ("ttl_seconds", self.ttl_seconds)):
            if isinstance(number, bool) or not isinstance(number, int) or number <= 0:
                raise ValueError(f"lease {name} must be a positive integer")
        for name, moment in (
            ("acquired_at", self.acquired_at),
            ("heartbeat_at", self.heartbeat_at),
        ):
            if moment.tzinfo is None or moment.utcoffset() is None:
                raise ValueError(f"lease {name} must be timezone-aware")
        acquired = self.acquired_at.astimezone(UTC)
        heartbeat = self.heartbeat_at.astimezone(UTC)
        if heartbeat < acquired:
            raise ValueError("lease heartbeat cannot precede acquisition")
        object.__setattr__(self, "acquired_at", acquired)
        object.__setattr__(self, "heartbeat_at", heartbeat)

    def expired(self, now: datetime) -> bool:
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        elapsed = (now.astimezone(UTC) - self.heartbeat_at).total_seconds()
        return elapsed > self.ttl_seconds


# ------------------------------------------------------------------ pin
class PinAuthor(StrEnum):
    USER = "user"
    AGENT = "agent"


@dataclass(frozen=True, slots=True)
class Pin:
    id: PinId
    session_id: SessionId
    text: str
    created_at: datetime
    author: PinAuthor = PinAuthor.USER
    supersedes: PinId | None = None
    owner: DynOwner = DynOwner.SHARED

    def __post_init__(self) -> None:
        if not str(self.id) or not str(self.session_id):
            raise ValueError("pin id and session_id must be non-empty")
        if not self.text.strip():
            raise ValueError("pin text must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("pin created_at must be timezone-aware")
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        if not isinstance(self.author, PinAuthor):
            object.__setattr__(self, "author", PinAuthor(self.author))
        if self.supersedes == self.id:
            raise ValueError("pin cannot supersede itself")
        if self.owner is None:
            object.__setattr__(self, "owner", DynOwner.SHARED)
        elif not isinstance(self.owner, DynOwner):
            try:
                object.__setattr__(self, "owner", DynOwner(self.owner))
            except ValueError as error:
                raise ValueError(f"invalid pin owner: {self.owner!r}") from error


# ---------------------------------------------------------------- note
class NoteAuthor(StrEnum):
    USER = "user"
    AGENT = "agent"


@dataclass(frozen=True, slots=True)
class Note:
    """Session-scoped agent/user memory note with owner visibility (ADR-0011)."""

    id: NoteId
    session_id: SessionId
    text: str
    created_at: datetime
    author: NoteAuthor = NoteAuthor.USER
    supersedes: NoteId | None = None
    owner: DynOwner = DynOwner.SHARED
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        if not str(self.id) or not str(self.session_id):
            raise ValueError("note id and session_id must be non-empty")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("note text must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("note created_at must be timezone-aware")
        created_at = self.created_at.astimezone(UTC)
        object.__setattr__(self, "created_at", created_at)
        if self.author is None:
            object.__setattr__(self, "author", NoteAuthor.USER)
        elif not isinstance(self.author, NoteAuthor):
            object.__setattr__(self, "author", NoteAuthor(self.author))
        if self.supersedes == self.id:
            raise ValueError("note cannot supersede itself")
        if self.owner is None:
            object.__setattr__(self, "owner", DynOwner.SHARED)
        elif not isinstance(self.owner, DynOwner):
            try:
                object.__setattr__(self, "owner", DynOwner(self.owner))
            except ValueError as error:
                raise ValueError(f"invalid note owner: {self.owner!r}") from error
        if self.updated_at is None:
            updated_at = created_at
        else:
            if self.updated_at.tzinfo is None or self.updated_at.utcoffset() is None:
                raise ValueError("note updated_at must be timezone-aware")
            updated_at = self.updated_at.astimezone(UTC)
            if updated_at < created_at:
                raise ValueError("note updated_at cannot precede created_at")
        object.__setattr__(self, "updated_at", updated_at)


# --------------------------------------------------------------- effect
class EffectKind(StrEnum):
    WRITE = "write"
    DELETE = "delete"
    EXEC = "exec"


@dataclass(frozen=True, slots=True)
class Effect:
    id: EffectId
    session_id: SessionId
    kind: EffectKind
    path: str
    created_at: datetime
    hash: str | None = None
    undo_ref: str | None = None
    irreversible: bool = False

    def __post_init__(self) -> None:
        if not str(self.id) or not str(self.session_id):
            raise ValueError("effect id and session_id must be non-empty")
        if not self.path.strip():
            raise ValueError("effect path must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("effect created_at must be timezone-aware")
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        if not isinstance(self.kind, EffectKind):
            object.__setattr__(self, "kind", EffectKind(self.kind))
        if self.irreversible and self.undo_ref is not None:
            raise ValueError("irreversible effect cannot carry undo_ref")
        if self.kind is EffectKind.WRITE and self.undo_ref is None and not self.irreversible:
            raise ValueError("write effect requires undo_ref or irreversible=True")


# -------------------------------------------------------------- summary
@dataclass(frozen=True, slots=True)
class Snapshot:
    line_hash: str
    context_mode: ContextMode
    tip: TurnId | None = None
    frame_id: str | None = None

    def __post_init__(self) -> None:
        if not self.line_hash.strip():
            raise ValueError("snapshot line_hash must be non-empty")
        if not isinstance(self.context_mode, ContextMode):
            object.__setattr__(self, "context_mode", ContextMode(self.context_mode))


@dataclass(frozen=True, slots=True)
class Summary:
    id: SummaryId
    text: str
    turns: tuple[TurnId, ...]
    snapshot: Snapshot
    source_session: SessionId
    created_at: datetime
    ratio: float | None = None
    orphaned: bool = False
    owner: DynOwner = DynOwner.SHARED

    def __post_init__(self) -> None:
        if not str(self.id) or not str(self.source_session):
            raise ValueError("summary id and source_session must be non-empty")
        if not self.text.strip():
            raise ValueError("summary text must be non-empty")
        if not self.turns:
            raise ValueError("summary turns must be non-empty")
        if len(set(self.turns)) != len(self.turns):
            raise ValueError("summary turns must be unique")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("summary created_at must be timezone-aware")
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        if self.ratio is not None and not 0 < self.ratio <= 1:
            raise ValueError("summary ratio must be in (0, 1]")
        object.__setattr__(self, "turns", tuple(self.turns))
        if self.owner is None:
            object.__setattr__(self, "owner", DynOwner.SHARED)
        elif not isinstance(self.owner, DynOwner):
            try:
                object.__setattr__(self, "owner", DynOwner(self.owner))
            except ValueError as error:
                raise ValueError(f"invalid summary owner: {self.owner!r}") from error

    @property
    def address(self) -> Address:
        return summary_address(self.id)

    @property
    def is_shared_owner(self) -> bool:
        return self.owner.is_shared

    @property
    def owner_participant_id(self) -> str | None:
        return self.owner.participant_id


# ---------------------------------------------------------- compaction
class CompactionStatus(StrEnum):
    ACTIVE = "active"
    SEALED = "sealed"
    SUPERSEDED = "superseded"
    STALE = "stale"
    UNKNOWN = "unknown"


CompactionCheckpointStatus = CompactionStatus
COMPACTION_APPLICABLE_STATUSES = frozenset({CompactionStatus.ACTIVE, CompactionStatus.SEALED})


@dataclass(frozen=True, slots=True)
class CompactionCheckpoint:
    """Sealed prefix compaction checkpoint (ADR-0011)."""

    id: CompactionId
    session_id: SessionId
    turn_ids: tuple[TurnId, ...]
    snapshot: Snapshot
    text: str
    created_at: datetime
    owner: DynOwner = DynOwner.SHARED
    tip: TurnId | None = None
    context_mode: ContextMode | None = None
    source_hash: str | None = None
    status: CompactionStatus = CompactionStatus.ACTIVE
    supersedes: CompactionId | None = None
    sealed: bool = True

    def __post_init__(self) -> None:
        if not str(self.id) or not str(self.session_id):
            raise ValueError("compaction id and session_id must be non-empty")
        if not isinstance(self.snapshot, Snapshot):
            raise ValueError("compaction snapshot must be Snapshot")
        turns = tuple(self.turn_ids)
        if not turns:
            raise ValueError("compaction turn_ids must be non-empty")
        if len(set(turns)) != len(turns):
            raise ValueError("compaction turn_ids must be unique")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("compaction text must be non-empty")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("compaction created_at must be timezone-aware")
        object.__setattr__(self, "created_at", self.created_at.astimezone(UTC))
        object.__setattr__(self, "turn_ids", turns)
        if self.owner is None:
            object.__setattr__(self, "owner", DynOwner.SHARED)
        elif not isinstance(self.owner, DynOwner):
            try:
                object.__setattr__(self, "owner", DynOwner(self.owner))
            except ValueError as error:
                raise ValueError(f"invalid compaction owner: {self.owner!r}") from error
        tip = self.tip if self.tip is not None else self.snapshot.tip
        if tip is not None and not str(tip).strip():
            raise ValueError("compaction tip must be non-empty or None")
        object.__setattr__(self, "tip", tip)
        mode = self.context_mode if self.context_mode is not None else self.snapshot.context_mode
        if not isinstance(mode, ContextMode):
            mode = ContextMode(mode)
        object.__setattr__(self, "context_mode", mode)
        source_hash = self.source_hash
        if source_hash is None:
            source_hash = self.snapshot.line_hash
        if not isinstance(source_hash, str) or not source_hash.strip():
            raise ValueError("compaction source_hash must be non-empty")
        object.__setattr__(self, "source_hash", source_hash)
        if self.status is None:
            object.__setattr__(self, "status", CompactionStatus.ACTIVE)
        elif not isinstance(self.status, CompactionStatus):
            object.__setattr__(self, "status", CompactionStatus(self.status))
        if self.supersedes == self.id:
            raise ValueError("compaction cannot supersede itself")
        if not isinstance(self.sealed, bool):
            raise ValueError("compaction sealed must be bool")

    @property
    def is_sealed(self) -> bool:
        return self.sealed

    @property
    def read_only(self) -> bool:
        return True

    @property
    def is_shared_owner(self) -> bool:
        return self.owner.is_shared

    @property
    def owner_participant_id(self) -> str | None:
        return self.owner.participant_id


# ------------------------------------------------------------- log record
SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class LogRecord:
    seq: int
    at: datetime
    kind: Kind
    payload: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or not isinstance(self.schema_version, int):
            raise ValueError("record schema_version must be an integer")
        if self.schema_version < 1:
            raise ValueError("record schema_version must be positive")
        if self.schema_version > SCHEMA_VERSION:
            raise SchemaTooNewError(
                f"record schema {self.schema_version} is newer than {SCHEMA_VERSION}"
            )
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 1:
            raise ValueError("record seq must be a positive integer")
        if self.at.tzinfo is None or self.at.utcoffset() is None:
            raise ValueError("record at must be timezone-aware")
        object.__setattr__(self, "at", self.at.astimezone(UTC))
        if not isinstance(self.kind, Kind):
            object.__setattr__(self, "kind", Kind(self.kind))
        if not isinstance(self.payload, dict):
            raise TypeError("record payload must be an object")
        object.__setattr__(self, "payload", dict(self.payload))


__all__ = [
    "CompactionId",
    "COMPACTION_APPLICABLE_STATUSES",
    "CompactionStatus",
    "CompactionCheckpointStatus",
    "CompactionCheckpoint",
    "ParticipantNotAgentError",
    "ParticipantDisabledError",
    "ParticipantNotFoundError",
    "ParticipantStatus",
    "ParticipantKind",
    "Participant",
    "ATTACHMENT",
    "BUILTIN_KINDS",
    "Budget",
    "ClientId",
    "ContextMode",
    "DYN",
    "DynAuthor",
    "DynId",
    "DynTurn",
    "DynSummary",
    "DynOwner",
    "EFFECT",
    "ERROR",
    "EVENT",
    "Effect",
    "EffectId",
    "EffectKind",
    "LEASE",
    "LEDGER_AUTHORITY",
    "Lease",
    "LeaseEvent",
    "LeaseMismatchError",
    "LogRecord",
    "PIN",
    "Note",
    "NoteAuthor",
    "NoteId",
    "Pin",
    "PinAuthor",
    "PinId",
    "SCHEMA_VERSION",
    "SESSION_CREATED",
    "SchemaTooNewError",
    "Session",
    "SessionBusyError",
    "SessionExistsError",
    "SessionId",
    "SessionTopic",
    "SessionTopicId",
    "TopicId",
    "Snapshot",
    "StoreNotInitializedError",
    "Summary",
    "SummaryId",
    "TURN_AGENT",
    "TURN_KINDS",
    "TURN_USER",
    "Turn",
    "TurnAuthor",
    "TurnKind",
    "TurnStatus",
    "FinishReason",
    "TurnFinishReason",
    "USER_TURN_STATUSES",
    "AGENT_TURN_STATUSES",
    "TurnId",
    "UnknownSessionError",
    "UnknownSummaryError",
    "is_builtin",
    "session_address",
    "summary_address",
    "turn_address",
]
