"""DTO результата model/tool loop и ошибки лимита/таймаута."""

from __future__ import annotations

from dataclasses import dataclass

from hellen_harness.alpha.public.chat import ResponderReply
from hellen_harness.alpha.public.tools import ToolCall, ToolResult
from hellen_harness.alpha.public.usage import TokenUsage


class ToolLoopError(RuntimeError):
    """Базовая ошибка model/tool loop."""


class ToolLoopLimitError(ToolLoopError):
    """Модель превысила max_iterations, продолжая просить tools."""


class ToolLoopTimeoutError(ToolLoopError, TimeoutError):
    """Model/tool loop не уложился в timeout_s."""


@dataclass(frozen=True, slots=True)
class ToolStep:
    """Один выполненный tool call внутри loop."""

    iteration: int
    tool_call: ToolCall
    tool_result: ToolResult
    model_text: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int):
            raise ValueError("tool step iteration must be an integer")
        if self.iteration < 1:
            raise ValueError("tool step iteration must be positive")
        if not isinstance(self.tool_call, ToolCall):
            raise ValueError("tool step requires ToolCall")
        if not isinstance(self.tool_result, ToolResult):
            raise ValueError("tool step requires ToolResult")

    @property
    def call(self) -> ToolCall:
        return self.tool_call

    @property
    def result(self) -> ToolResult:
        return self.tool_result


@dataclass(frozen=True, slots=True)
class ToolLoopResult:
    """Итог model/tool loop после финального ответа модели."""

    reply: ResponderReply
    steps: tuple[ToolStep, ...] = ()
    iterations: int = 1
    usage: TokenUsage | None = None
    stop_reason: str = "final"
    error: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "steps", tuple(self.steps))
        if not isinstance(self.reply, ResponderReply):
            raise ValueError("tool loop result requires ResponderReply")
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise ValueError("tool loop iterations must be an integer")
        if self.iterations < 1:
            raise ValueError("tool loop iterations must be positive")
        if not isinstance(self.stop_reason, str) or not self.stop_reason.strip():
            raise ValueError("tool loop stop_reason must be non-empty")

    @property
    def text(self) -> str:
        return self.reply.text

    @property
    def final_reply(self) -> ResponderReply:
        return self.reply

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(step.tool_call for step in self.steps)

    @property
    def tool_results(self) -> tuple[ToolResult, ...]:
        return tuple(step.tool_result for step in self.steps)


__all__ = [
    "ToolLoopError",
    "ToolLoopLimitError",
    "ToolLoopResult",
    "ToolLoopTimeoutError",
    "ToolStep",
]
