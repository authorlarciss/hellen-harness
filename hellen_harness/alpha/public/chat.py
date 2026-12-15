"""Чат-цикл: запрос к рантайму и результат двух турнов."""

from __future__ import annotations

from dataclasses import dataclass

from hellen_axis.psi.contracts.alpha import Entity

from hellen_harness.alpha.public.model import Session, Turn
from hellen_harness.alpha.public.tools import ToolCall, ToolResult, ToolSpec
from hellen_harness.alpha.public.usage import TokenUsage


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """Контекст, который получает responder."""

    session: Session
    user_turn: Turn
    role: Entity
    history: tuple[Turn, ...] = ()
    prompt: str = ""
    tools: tuple[ToolSpec, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "history", tuple(self.history))
        object.__setattr__(self, "tools", tuple(self.tools))
        object.__setattr__(self, "tool_results", tuple(self.tool_results))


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
    """Кусок потока; usage может прийти отдельным финальным чанком."""

    text: str = ""
    usage: TokenUsage | None = None

    def __post_init__(self) -> None:
        if not self.text and self.usage is None:
            raise ValueError("stream chunk needs text or usage")


@dataclass(frozen=True, slots=True)
class ChatResult:
    """Записанные турны и отпечаток контекста ответа."""

    user_turn: Turn
    agent_turn: Turn
    frame_id: str
    usage: TokenUsage | None = None

    def __post_init__(self) -> None:
        if not self.frame_id.strip():
            raise ValueError("chat result frame_id must be non-empty")


__all__ = ["ChatRequest", "ChatResult", "ResponderReply", "StreamChunk"]
