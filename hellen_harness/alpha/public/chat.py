"""Чат-цикл: запрос к рантайму и результат двух турнов."""

from __future__ import annotations

from dataclasses import dataclass

from hellen_axis.psi.contracts.alpha import Entity

from hellen_harness.alpha.public.model import Session, Turn
from hellen_harness.alpha.public.usage import TokenUsage


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """Контекст, который получает responder."""

    session: Session
    user_turn: Turn
    role: Entity
    history: tuple[Turn, ...] = ()
    prompt: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "history", tuple(self.history))


@dataclass(frozen=True, slots=True)
class ResponderReply:
    """Ответ responder'а: текст и, если провайдер дал, usage."""

    text: str
    usage: TokenUsage | None = None

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("responder reply text must be non-empty")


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
