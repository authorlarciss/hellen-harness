"""Запрос на approval: данные модели, не UI-состояние."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.alpha.public.model import ContextMode


class ApprovalStatus(StrEnum):
    """Жизненный цикл запроса."""

    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    CONSUMED = "consumed"


@dataclass(frozen=True, slots=True)
class Approval:
    """Запрос на разрешение роли/сессии."""

    id: str
    role: str
    actor: Actor
    cwd: str | None
    project: str | None
    context_mode: ContextMode
    status: ApprovalStatus
    requested_at: datetime
    decided_at: datetime | None = None
    decided_by: str | None = None
    reason: str | None = None
    tool_name: str | None = None
    tool_call_id: str | None = None
    input_hash: str | None = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("approval id must be non-empty")
        if not self.role.strip():
            raise ValueError("approval role must be non-empty")
        if self.cwd is not None and (not isinstance(self.cwd, str) or not self.cwd.strip()):
            raise ValueError("approval cwd must be non-empty or None")
        if not isinstance(self.actor, Actor):
            object.__setattr__(self, "actor", Actor(self.actor))
        if not isinstance(self.context_mode, ContextMode):
            object.__setattr__(self, "context_mode", ContextMode(self.context_mode))
        if not isinstance(self.status, ApprovalStatus):
            object.__setattr__(self, "status", ApprovalStatus(self.status))
        if self.requested_at.tzinfo is None or self.requested_at.utcoffset() is None:
            raise ValueError("approval requested_at must be timezone-aware")
        object.__setattr__(self, "requested_at", self.requested_at.astimezone(UTC))
        if self.decided_at is not None:
            if self.decided_at.tzinfo is None or self.decided_at.utcoffset() is None:
                raise ValueError("approval decided_at must be timezone-aware")
            object.__setattr__(self, "decided_at", self.decided_at.astimezone(UTC))
        for name, value in (
            ("tool_name", self.tool_name),
            ("tool_call_id", self.tool_call_id),
            ("input_hash", self.input_hash),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"approval {name} must be non-empty or None")


__all__ = ["Approval", "ApprovalStatus"]
