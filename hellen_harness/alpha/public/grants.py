"""DTO для session/turn-scoped ToolGrant (ADR-0009)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

from hellen_alphabet.psi.contracts.alpha import Actor


class GrantScope(StrEnum):
    """Срок жизни гранта."""

    TURN = "turn"
    SESSION = "session"


class GrantAuditEventType(StrEnum):
    ISSUED = "issued"
    USED = "used"
    REVOKED = "revoked"
    EXPIRED = "expired"


@dataclass(frozen=True, slots=True)
class ToolGrant:
    """Явный read-only grant на tool/scope + resource в turn/session."""

    grant_id: str
    tool: str
    resource: str | None = None
    scope: GrantScope = GrantScope.TURN
    session_id: str | None = None
    turn_id: str | None = None
    expires_at: datetime | None = None
    issued_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    issued_by: str = "user"
    used_at: datetime | None = None
    used_count: int = 0
    revoked_at: datetime | None = None
    revoked_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.grant_id, str) or not self.grant_id.strip():
            raise ValueError("grant_id must be non-empty")
        if not isinstance(self.tool, str) or not self.tool.strip():
            raise ValueError("tool grant tool/scope must be non-empty")
        if self.resource is not None and (
            not isinstance(self.resource, str) or not self.resource.strip()
        ):
            raise ValueError("grant resource must be non-empty or None")
        if not isinstance(self.scope, GrantScope):
            object.__setattr__(self, "scope", GrantScope(self.scope))
        for name, value in (
            ("session_id", self.session_id),
            ("turn_id", self.turn_id),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"grant {name} must be non-empty or None")
        if not isinstance(self.issued_at, datetime) or self.issued_at.tzinfo is None:
            raise ValueError("grant issued_at must be timezone-aware")
        object.__setattr__(self, "issued_at", self.issued_at.astimezone(UTC))
        for name in ("expires_at", "used_at", "revoked_at"):
            value = getattr(self, name)
            if value is not None:
                if value.tzinfo is None or value.utcoffset() is None:
                    raise ValueError(f"grant {name} must be timezone-aware")
                object.__setattr__(self, name, value.astimezone(UTC))
        if isinstance(self.used_count, bool) or not isinstance(self.used_count, int):
            raise ValueError("grant used_count must be int")
        if self.used_count < 0:
            raise ValueError("grant used_count must be non-negative")

    @property
    def revoked(self) -> bool:
        return self.revoked_at is not None

    @property
    def used(self) -> bool:
        return self.used_at is not None or self.used_count > 0

    @property
    def status(self) -> str:
        if self.revoked:
            return "revoked"
        if self.used:
            return "used"
        return "issued"

    def is_expired(self, now: datetime) -> bool:
        if self.expires_at is None:
            return False
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        return now.astimezone(UTC) >= self.expires_at


@dataclass(frozen=True, slots=True)
class GrantAuditEvent:
    """Аудит-событие жизненного цикла grant."""

    event_type: GrantAuditEventType
    grant_id: str
    tool: str
    at: datetime = field(default_factory=lambda: datetime.now(UTC))
    actor: Actor | None = None
    session_id: str | None = None
    turn_id: str | None = None
    reason: str = ""
    issued_by: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.event_type, GrantAuditEventType):
            object.__setattr__(self, "event_type", GrantAuditEventType(self.event_type))
        if self.at.tzinfo is None or self.at.utcoffset() is None:
            raise ValueError("grant audit at must be timezone-aware")
        object.__setattr__(self, "at", self.at.astimezone(UTC))

    @property
    def type(self) -> str:
        return self.event_type.value

    @property
    def action(self) -> str:
        return self.event_type.value

    @property
    def event(self) -> str:
        return self.event_type.value


__all__ = [
    "GrantAuditEvent",
    "GrantAuditEventType",
    "GrantScope",
    "ToolGrant",
]
