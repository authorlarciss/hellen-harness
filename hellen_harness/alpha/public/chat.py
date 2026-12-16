"""Чат-цикл: запрос к рантайму и результат двух турнов."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from hellen_axis.psi.contracts.alpha import Entity

from hellen_harness.alpha.public.model import Session, Turn
from hellen_harness.alpha.public.tools import ToolCall, ToolResult, ToolSpec
from hellen_harness.alpha.public.usage import TokenUsage

if TYPE_CHECKING:
    from hellen_harness.alpha.public.tool_loop import ToolLoopResult, ToolStep


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """Контекст, который получает responder."""

    session: Session
    user_turn: Turn
    role: Entity
    history: tuple[Turn, ...] = ()
    prompt: str = ""
    tools: tuple[ToolSpec, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    approval_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "history", tuple(self.history))
        object.__setattr__(self, "tools", tuple(self.tools))
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))
        object.__setattr__(self, "tool_results", tuple(self.tool_results))
        if self.approval_id is not None and not self.approval_id.strip():
            raise ValueError("chat request approval_id must be non-empty or None")


@dataclass(frozen=True, slots=True)
class ResponderReply:
    """Ответ responder'а: текст, usage и/или tool calls.

    Пустой `text` допустим только при непустом `tool_calls`.
    """

    text: str = ""
    usage: TokenUsage | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError("responder reply text must be a string")
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))
        if any(not isinstance(call, ToolCall) for call in self.tool_calls):
            raise ValueError("responder reply tool_calls must contain ToolCall")
        if not self.text.strip() and not self.tool_calls:
            raise ValueError("responder reply text must be non-empty without tool_calls")


@dataclass(frozen=True, slots=True)
class StreamChunk:
    """Кусок потока: delta-текст, usage и/или tool_calls."""

    text: str = ""
    usage: TokenUsage | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))
        if any(not isinstance(call, ToolCall) for call in self.tool_calls):
            raise ValueError("stream chunk tool_calls must contain ToolCall")
        if not self.text and self.usage is None and not self.tool_calls:
            raise ValueError("stream chunk needs text, usage or tool_calls")


@dataclass(frozen=True, slots=True)
class ChatResult:
    """Записанные турны и отпечаток контекста ответа."""

    user_turn: Turn
    agent_turn: Turn
    frame_id: str
    usage: TokenUsage | None = None
    tool_steps: tuple[ToolStep, ...] = ()
    tool_loop: ToolLoopResult | None = None

    def __post_init__(self) -> None:
        if not self.frame_id.strip():
            raise ValueError("chat result frame_id must be non-empty")
        object.__setattr__(self, "tool_steps", tuple(self.tool_steps))

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        return tuple(step.tool_call for step in self.tool_steps)

    @property
    def tool_results(self) -> tuple[ToolResult, ...]:
        return tuple(step.tool_result for step in self.tool_steps)


__all__ = ["ChatRequest", "ChatResult", "ResponderReply", "StreamChunk"]
