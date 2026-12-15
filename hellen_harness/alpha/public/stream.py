"""События потокового чата: user-turn, delta, done."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from hellen_ledger.psi.contracts.alpha import Turn, TurnAuthor

from hellen_harness.alpha.public.usage import TokenUsage


class StreamKind(StrEnum):
    """Что пришло в потоке."""

    USER = "user"
    DELTA = "delta"
    DONE = "done"


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Одно событие SSE/потока."""

    kind: StreamKind
    turn: Turn | None = None
    text: str | None = None
    frame_id: str | None = None
    usage: TokenUsage | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, StreamKind):
            object.__setattr__(self, "kind", StreamKind(self.kind))
        if self.kind is StreamKind.USER:
            if self.turn is None or self.turn.author is not TurnAuthor.USER:
                raise ValueError("user event requires a user turn")
            if self.text is not None or self.frame_id is not None:
                raise ValueError("user event carries only the turn")
        elif self.kind is StreamKind.DELTA:
            if self.turn is not None or self.frame_id is not None:
                raise ValueError("delta event carries only text")
            if not self.text:
                raise ValueError("delta event requires non-empty text")
        elif self.kind is StreamKind.DONE:
            if self.turn is None or self.turn.author is not TurnAuthor.AGENT:
                raise ValueError("done event requires an agent turn")
            if not self.frame_id:
                raise ValueError("done event requires frame_id")
            if self.text is not None:
                raise ValueError("done event does not carry text")


__all__ = ["StreamEvent", "StreamKind"]
