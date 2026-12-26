"""DTO результата model/tool loop и ошибки лимита/таймаута."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from hellen_harness.alpha.public.chat import ResponderReply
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


@dataclass(frozen=True, slots=True)
class ToolStep:
    """Один выполненный tool call внутри loop."""

    iteration: int
    tool_call: ToolCall
    tool_result: ToolResult
    model_text: str = ""
    description: str | None = None
    description_source: DescriptionSource = DescriptionSource.NONE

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
class ToolLoopResult:
    """Итог model/tool loop после финального ответа или ошибки."""

    reply: ResponderReply | None = None
    steps: tuple[ToolStep, ...] = ()
    iterations: int = 1
    usage: TokenUsage | None = None
    stop_reason: str = "final"
    error: str | None = None
    approval_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", tuple(self.steps))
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
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(step.tool_call for step in self.steps)

    @property
    def tool_results(self) -> tuple[ToolResult, ...]:
        return tuple(step.tool_result for step in self.steps)


class ToolStreamKind(StrEnum):
    """Тип события streaming model/tool loop."""

    DELTA = "delta"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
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
