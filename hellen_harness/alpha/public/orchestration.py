"""DTO оркестрации агентов: handles, статусы, результаты, review."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from hellen_harness.alpha.public.identity import SessionProfile
from hellen_harness.alpha.public.model import SessionId
from hellen_harness.alpha.public.usage import TokenUsage


class AgentKind(StrEnum):
    """Зачем создан дочерний агент."""

    SUBAGENT = "subagent"
    LONG_LIVED = "long_lived"
    REVIEWER = "reviewer"


class AgentStatus(StrEnum):
    """Состояние агента/его сессии."""

    STARTING = "starting"
    RUNNING = "running"
    WAITING = "waiting"
    DONE = "done"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class AgentHandle:
    """Стабильная ссылка на дочернего/долгоживущего агента."""

    agent_id: str
    session_id: SessionId
    parent_session_id: SessionId
    role_id: str
    kind: AgentKind
    profile: SessionProfile | None = None

    def __post_init__(self) -> None:
        if not self.agent_id.strip():
            raise ValueError("agent_id must be non-empty")
        if not self.role_id.strip():
            raise ValueError("role_id must be non-empty")
        if not isinstance(self.kind, AgentKind):
            object.__setattr__(self, "kind", AgentKind(self.kind))


@dataclass(frozen=True, slots=True)
class AgentResult:
    """Результат одного или завершённого запуска агента."""

    agent_id: str
    session_id: SessionId
    status: AgentStatus
    text: str = ""
    usage: TokenUsage | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if not self.agent_id.strip():
            raise ValueError("agent_id must be non-empty")
        if not isinstance(self.status, AgentStatus):
            object.__setattr__(self, "status", AgentStatus(self.status))


class AgentWaitOutcome(StrEnum):
    """Итог interruptible wait без остановки агента."""

    COMPLETED = "completed"
    TIMEOUT = "timeout"
    INTERRUPTED = "interrupted"


WaitOutcome = AgentWaitOutcome


@dataclass(frozen=True, slots=True)
class AgentWaitResult:
    """Outcome interruptible wait + текущий статус/результат агента."""

    outcome: AgentWaitOutcome
    status: AgentStatus
    result: AgentResult | None = None
    agent_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, AgentWaitOutcome):
            object.__setattr__(self, "outcome", AgentWaitOutcome(self.outcome))
        if not isinstance(self.status, AgentStatus):
            object.__setattr__(self, "status", AgentStatus(self.status))
        if self.result is not None and not isinstance(self.result, AgentResult):
            raise ValueError("wait result must be AgentResult or None")
        if self.agent_id and not self.agent_id.strip():
            raise ValueError("wait result agent_id must be non-empty")

    @property
    def kind(self) -> AgentWaitOutcome:
        return self.outcome

    @property
    def completed(self) -> bool:
        return self.outcome is AgentWaitOutcome.COMPLETED

    @property
    def timed_out(self) -> bool:
        return self.outcome is AgentWaitOutcome.TIMEOUT

    @property
    def interrupted(self) -> bool:
        return self.outcome is AgentWaitOutcome.INTERRUPTED


WaitResult = AgentWaitResult


@dataclass(frozen=True, slots=True)
class ReviewRequest:
    """Запрос ревизии у reviewer-агента."""

    parent_session_id: SessionId
    role_id: str
    target: str
    checklist: tuple[str, ...] = ()
    profile: SessionProfile | None = None

    def __post_init__(self) -> None:
        if not self.role_id.strip():
            raise ValueError("review role_id must be non-empty")
        if not self.target.strip():
            raise ValueError("review target must be non-empty")
        object.__setattr__(self, "checklist", tuple(self.checklist))


@dataclass(frozen=True, slots=True)
class ReviewFinding:
    """Одно замечание ревизора."""

    message: str
    severity: str = "info"
    location: str = ""

    def __post_init__(self) -> None:
        if not self.message.strip():
            raise ValueError("review finding message must be non-empty")
        if not self.severity.strip():
            raise ValueError("review finding severity must be non-empty")


@dataclass(frozen=True, slots=True)
class ReviewReport:
    """Результат review-запроса."""

    agent_id: str
    session_id: SessionId
    status: AgentStatus
    text: str = ""
    findings: tuple[ReviewFinding, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.agent_id.strip():
            raise ValueError("review agent_id must be non-empty")
        if not isinstance(self.status, AgentStatus):
            object.__setattr__(self, "status", AgentStatus(self.status))
        object.__setattr__(self, "findings", tuple(self.findings))


__all__ = [
    "WaitResult",
    "WaitOutcome",
    "AgentWaitResult",
    "AgentWaitOutcome",
    "AgentHandle",
    "AgentKind",
    "AgentResult",
    "AgentStatus",
    "ReviewFinding",
    "ReviewReport",
    "ReviewRequest",
]
