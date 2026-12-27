"""DTO и протокол agent-to-agent participant invoke (ADR-0011)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from hellen_harness.alpha.public.model import SessionId


def _validate_id(value: object, *, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"participant invocation {what} must be non-empty")
    if value != value.strip() or any(character.isspace() for character in value):
        raise ValueError(f"participant invocation {what} must not contain whitespace")
    return value


@dataclass(frozen=True, slots=True)
class ParticipantInvocation:
    """Запрос agent.invoke к выбранному participant."""

    target_participant_id: str
    message: str | None = None
    from_participant_id: str | None = None
    session_id: SessionId | None = None
    call_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    text: str | None = None
    from_participant: str | None = None

    def __post_init__(self) -> None:
        target = _validate_id(self.target_participant_id, what="target_participant_id")
        if self.message is not None and self.text is not None and self.message != self.text:
            raise ValueError("participant invocation message and text differ")
        message = self.message if self.message is not None else self.text
        if not isinstance(message, str) or not message.strip():
            raise ValueError("participant invocation message must be non-empty")
        if (
            self.from_participant_id is not None
            and self.from_participant is not None
            and self.from_participant_id != self.from_participant
        ):
            raise ValueError(
                "participant invocation from_participant_id and from_participant differ"
            )
        from_participant_id = (
            self.from_participant_id
            if self.from_participant_id is not None
            else self.from_participant
        )
        if from_participant_id is not None:
            from_participant_id = _validate_id(
                from_participant_id,
                what="from_participant_id",
            )
        if self.session_id is not None and not str(self.session_id).strip():
            raise ValueError("participant invocation session_id must be non-empty or None")
        if self.call_id is not None and (
            not isinstance(self.call_id, str) or not self.call_id.strip()
        ):
            raise ValueError("participant invocation call_id must be non-empty string or None")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("participant invocation metadata must be a mapping")
        object.__setattr__(self, "target_participant_id", target)
        object.__setattr__(self, "message", message)
        object.__setattr__(self, "text", message)
        object.__setattr__(self, "from_participant_id", from_participant_id)
        object.__setattr__(self, "from_participant", from_participant_id)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def participant_id(self) -> str:
        return self.target_participant_id

    @property
    def target_participant(self) -> str:
        return self.target_participant_id


@runtime_checkable
class ParticipantInvoker(Protocol):
    """Async/sync invoker участника; реализация обрабатывает resolution/queue."""

    def invoke(self, invocation: ParticipantInvocation) -> Any: ...


__all__ = ["ParticipantInvocation", "ParticipantInvoker"]
