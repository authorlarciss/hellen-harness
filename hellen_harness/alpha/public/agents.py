"""DTO checkpoint'а long-lived агента для archive.type: agent."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from hellen_harness.alpha.public.identity import SessionProfile
from hellen_harness.alpha.public.model import SessionId
from hellen_harness.alpha.public.orchestration import (
    AgentKind,
    AgentResult,
    AgentStatus,
    ReviewReport,
)


@dataclass(frozen=True, slots=True)
class AgentRecordData:
    """Сериализуемое состояние агента/чекпоинта."""

    agent_id: str
    session_id: SessionId
    parent_session_id: SessionId
    role_id: str
    kind: AgentKind
    profile: SessionProfile | None = None
    project: str | None = None
    cwd: str | None = None
    timeout_sec: float | None = None
    status: AgentStatus = AgentStatus.STARTING
    result: AgentResult | None = None
    report: ReviewReport | None = None
    inbox: tuple[dict[str, object], ...] = ()
    created_at: datetime | None = None
    updated_at: datetime | None = None

    def __post_init__(self) -> None:
        if not self.agent_id.strip():
            raise ValueError("agent_id must be non-empty")
        if not str(self.session_id).strip() or not str(self.parent_session_id).strip():
            raise ValueError("session_id and parent_session_id must be non-empty")
        if not self.role_id.strip():
            raise ValueError("role_id must be non-empty")
        if self.cwd is not None and (not isinstance(self.cwd, str) or not self.cwd.strip()):
            raise ValueError("agent cwd must be non-empty or None")
        if not isinstance(self.kind, AgentKind):
            object.__setattr__(self, "kind", AgentKind(self.kind))
        if not isinstance(self.status, AgentStatus):
            object.__setattr__(self, "status", AgentStatus(self.status))
        if self.profile is not None and not isinstance(self.profile, SessionProfile):
            raise ValueError("agent profile must be SessionProfile or None")
        if self.result is not None and not isinstance(self.result, AgentResult):
            raise ValueError("agent result must be AgentResult or None")
        if self.report is not None and not isinstance(self.report, ReviewReport):
            raise ValueError("agent report must be ReviewReport or None")
        if self.timeout_sec is not None:
            if isinstance(self.timeout_sec, bool) or not isinstance(self.timeout_sec, int | float):
                raise ValueError("agent timeout_sec must be positive number or None")
            if self.timeout_sec <= 0:
                raise ValueError("agent timeout_sec must be positive")
            object.__setattr__(self, "timeout_sec", float(self.timeout_sec))
        inbox = tuple(dict(item) for item in self.inbox)
        if any(not isinstance(item, dict) for item in inbox):
            raise ValueError("agent inbox must contain objects")
        object.__setattr__(self, "inbox", inbox)
        for name, value in (("created_at", self.created_at), ("updated_at", self.updated_at)):
            if value is not None:
                if value.tzinfo is None or value.utcoffset() is None:
                    raise ValueError(f"agent {name} must be timezone-aware")
                object.__setattr__(self, name, value.astimezone(UTC))


#: Алиас для внешнего кода.
AgentCheckpoint = AgentRecordData

__all__ = ["AgentCheckpoint", "AgentRecordData"]
