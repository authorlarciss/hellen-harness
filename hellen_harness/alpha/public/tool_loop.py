"""DTO результата model/tool loop и ошибки лимита/таймаута."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.alpha.public.chat import ResponderReply
from hellen_harness.alpha.public.model import SessionId, TurnId
from hellen_harness.alpha.public.tools import (
    ToolCall,
    ToolResult,
    ToolResultStatus,
    ToolSpec,
)
from hellen_harness.alpha.public.usage import TokenUsage


class ToolLoopError(RuntimeError):
    """Базовая ошибка model/tool loop."""


class ToolLoopLimitError(ToolLoopError):
    """Модель превысила max_iterations, продолжая просить tools."""


class ToolLoopTimeoutError(ToolLoopError, TimeoutError):
    """Model/tool loop не уложился в timeout_s."""


class StepKind(StrEnum):
    """Вид шага turn'а в archive (legacy tool steps — tool_call)."""

    ASSISTANT = "assistant"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    APPROVAL = "approval"
    SUBAGENT = "subagent"
    USER_INPUT = "user_input"


class UserInputStatus(StrEnum):
    """Статус доставки вброшенного user input шага."""

    DELIVERED = "delivered"
    CANCELLED = "cancelled"


class DescriptionSource(StrEnum):
    """Источник нормализованного описания ToolStep."""

    AGENT = "agent"
    TOOL = "tool"
    GENERATOR = "generator"
    NONE = "none"


#: Алиас для внешнего кода.
ToolDescriptionSource = DescriptionSource


def resolve_tool_step_description(
    call: ToolCall,
    spec: ToolSpec | None = None,
) -> tuple[str, DescriptionSource]:
    """Agent description → ToolSpec.description → имя tool."""
    if call.description is not None and call.description.strip():
        return call.description.strip(), DescriptionSource.AGENT
    if spec is not None and spec.description.strip():
        return spec.description.strip(), DescriptionSource.TOOL
    return call.name, DescriptionSource.GENERATOR


def _validate_json_safe(value: Any, *, path: str = "input") -> Any:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"user input {path} must be finite JSON number")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"user input {path} keys must be strings")
            normalized[key] = _validate_json_safe(item, path=f"{path}.{key}")
        return normalized
    if isinstance(value, list | tuple):
        return [
            _validate_json_safe(item, path=f"{path}[{index}]") for index, item in enumerate(value)
        ]
    raise ValueError(f"user input {path} must be JSON-safe")


@dataclass(frozen=True, slots=True)
class ToolStep:
    """Один выполненный tool call внутри loop."""

    iteration: int
    tool_call: ToolCall
    tool_result: ToolResult
    model_text: str = ""
    description: str | None = None
    description_source: DescriptionSource = DescriptionSource.NONE
    kind: StepKind = StepKind.TOOL_CALL

    def __post_init__(self) -> None:
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int):
            raise ValueError("tool step iteration must be an integer")
        if self.iteration < 1:
            raise ValueError("tool step iteration must be positive")
        if not isinstance(self.tool_call, ToolCall):
            raise ValueError("tool step requires ToolCall")
        if not isinstance(self.tool_result, ToolResult):
            raise ValueError("tool step requires ToolResult")
        if self.description is not None and not isinstance(self.description, str):
            raise ValueError("tool step description must be a string or None")
        if not isinstance(self.description_source, DescriptionSource):
            object.__setattr__(
                self,
                "description_source",
                DescriptionSource(self.description_source),
            )
        if self.description_source is not DescriptionSource.NONE and (
            self.description is None or not self.description.strip()
        ):
            raise ValueError("tool step description_source requires non-empty description")
        if not isinstance(self.kind, StepKind):
            object.__setattr__(self, "kind", StepKind(self.kind))
        if self.kind is StepKind.USER_INPUT:
            raise ValueError("user_input step requires UserInputStep")

    @property
    def call(self) -> ToolCall:
        return self.tool_call

    @property
    def result(self) -> ToolResult:
        return self.tool_result

    @property
    def status(self) -> ToolResultStatus:
        return self.tool_result.status

    @property
    def error_code(self) -> str | None:
        return self.tool_result.error_code


@dataclass(frozen=True, slots=True)
class UserInputStep:
    """Immutable вброшенный пользователем шаг внутри turn'а (ADR-0011)."""

    message_id: str
    text: str | None = None
    inbox_id: str | None = None
    attachments: tuple[BlobRef, ...] = ()
    input: Any = None
    actor: Actor = Actor.USER
    status: UserInputStatus = UserInputStatus.DELIVERED
    iteration: int = 1
    kind: StepKind = StepKind.USER_INPUT
    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    exchange_id: str | None = None
    role: str = "user"

    def __post_init__(self) -> None:
        if not isinstance(self.message_id, str) or not self.message_id.strip():
            raise ValueError("user input message_id must be non-empty")
        if self.inbox_id is not None and (
            not isinstance(self.inbox_id, str) or not self.inbox_id.strip()
        ):
            raise ValueError("user input inbox_id must be non-empty string or None")
        if not isinstance(self.actor, Actor):
            object.__setattr__(self, "actor", Actor(self.actor))
        if self.actor is not Actor.USER:
            raise ValueError("user input step actor must be user")
        if self.status is None:
            object.__setattr__(self, "status", UserInputStatus.DELIVERED)
        elif not isinstance(self.status, UserInputStatus):
            object.__setattr__(self, "status", UserInputStatus(self.status))
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int):
            raise ValueError("user input iteration must be an integer")
        if self.iteration < 1:
            raise ValueError("user input iteration must be positive")
        if not isinstance(self.kind, StepKind):
            object.__setattr__(self, "kind", StepKind(self.kind))
        if self.kind is not StepKind.USER_INPUT:
            raise ValueError("UserInputStep kind must be user_input")
        if self.text is not None and not isinstance(self.text, str):
            raise ValueError("user input text must be string or None")
        attachments = () if self.attachments is None else tuple(self.attachments)
        for attachment in attachments:
            if not isinstance(attachment, BlobRef):
                raise ValueError("user input attachments must contain BlobRef")
        object.__setattr__(self, "attachments", attachments)
        normalized_input = None if self.input is None else _validate_json_safe(self.input)
        object.__setattr__(self, "input", normalized_input)
        if normalized_input is not None and (self.text is not None or attachments):
            raise ValueError("user input accepts text/attachments or input, not both")
        if (
            normalized_input is None
            and (self.text is None or not self.text.strip())
            and not attachments
        ):
            raise ValueError("user input requires non-empty text, attachments or input")
        for name, value in (
            ("session_id", self.session_id),
            ("turn_id", self.turn_id),
            ("exchange_id", self.exchange_id),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"user input {name} must be non-empty string or None")
        if self.role != "user":
            raise ValueError("user input message role must be 'user'")

    @property
    def content(self) -> Any:
        return self.text if self.text is not None else self.input


InputStep = UserInputStep
StepInput = UserInputStep
Step = ToolStep | UserInputStep


@dataclass(frozen=True, slots=True)
class ToolLoopResult:
    """Итог model/tool loop после финального ответа или ошибки."""

    reply: ResponderReply | None = None
    steps: tuple[Any, ...] = ()
    iterations: int = 1
    usage: TokenUsage | None = None
    stop_reason: str = "final"
    error: str | None = None
    approval_id: str | None = None

    def __post_init__(self) -> None:
        steps = tuple(self.steps)
        for step in steps:
            if not isinstance(step, ToolStep | UserInputStep):
                raise ValueError("tool loop steps must be ToolStep or UserInputStep")
        object.__setattr__(self, "steps", steps)
        if self.reply is not None and not isinstance(self.reply, ResponderReply):
            raise ValueError("tool loop result reply must be ResponderReply or None")
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise ValueError("tool loop iterations must be an integer")
        if self.iterations < 1:
            raise ValueError("tool loop iterations must be positive")
        if not isinstance(self.stop_reason, str) or not self.stop_reason.strip():
            raise ValueError("tool loop stop_reason must be non-empty")

    @property
    def text(self) -> str:
        return self.reply.text if self.reply is not None else ""

    @property
    def final_reply(self) -> ResponderReply | None:
        return self.reply

    @property
    def tool_steps(self) -> tuple[ToolStep, ...]:
        return tuple(step for step in self.steps if isinstance(step, ToolStep))

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(step.tool_call for step in self.tool_steps)

    @property
    def tool_results(self) -> tuple[ToolResult, ...]:
        return tuple(step.tool_result for step in self.tool_steps)

    @property
    def user_inputs(self) -> tuple[UserInputStep, ...]:
        return tuple(step for step in self.steps if isinstance(step, UserInputStep))

    @property
    def user_input_steps(self) -> tuple[UserInputStep, ...]:
        return self.user_inputs


class ToolStreamKind(StrEnum):
    """Тип события streaming model/tool loop."""

    DELTA = "delta"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    USER_INPUT = "user_input"
    INPUT = "user_input"
    DONE = "done"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ToolStreamEvent:
    """Одно событие streaming ToolLoop."""

    kind: ToolStreamKind
    iteration: int = 0
    text: str = ""
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None
    user_input: UserInputStep | None = None
    usage: TokenUsage | None = None
    result: ToolLoopResult | None = None
    error: str | None = None
    approval_id: str | None = None
    stop_reason: str | None = None
    error_code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ToolStreamKind):
            object.__setattr__(self, "kind", ToolStreamKind(self.kind))
        if self.iteration < 0:
            raise ValueError("tool stream iteration must be non-negative")
        if self.kind is ToolStreamKind.DELTA and not self.text:
            raise ValueError("delta event requires text")
        if self.kind is ToolStreamKind.TOOL_CALL and self.tool_call is None:
            raise ValueError("tool_call event requires tool_call")
        if self.kind is ToolStreamKind.TOOL_RESULT and self.tool_result is None:
            raise ValueError("tool_result event requires tool_result")
        if self.kind is ToolStreamKind.USER_INPUT and self.user_input is None:
            raise ValueError("user_input event requires user_input")
        if self.kind is ToolStreamKind.ERROR and not self.error:
            raise ValueError("error event requires error")
        if self.kind is ToolStreamKind.DONE and self.result is None:
            raise ValueError("done event requires result")
        if self.error_code is not None and (
            not isinstance(self.error_code, str) or not self.error_code.strip()
        ):
            raise ValueError("tool stream error_code must be non-empty string or None")

    @property
    def type(self) -> str:
        return self.kind.value

    @property
    def input_step(self) -> UserInputStep | None:
        return self.user_input

    @property
    def user_input_step(self) -> UserInputStep | None:
        return self.user_input


__all__ = [
    "DescriptionSource",
    "ToolDescriptionSource",
    "ToolLoopError",
    "ToolLoopLimitError",
    "ToolLoopResult",
    "ToolLoopTimeoutError",
    "ToolStep",
    "ToolStreamEvent",
    "ToolStreamKind",
    "resolve_tool_step_description",
]
