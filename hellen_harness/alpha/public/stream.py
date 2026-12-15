"""События потокового чата: user, delta, tool_call/result, done, error."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from hellen_harness.alpha.public.model import Turn, TurnAuthor
from hellen_harness.alpha.public.tools import ToolCall, ToolResult
from hellen_harness.alpha.public.usage import TokenUsage


class StreamKind(StrEnum):
    """Что пришло в потоке."""

    USER = "user"
    DELTA = "delta"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    DONE = "done"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Одно событие SSE/потока."""

    kind: StreamKind
    turn: Turn | None = None
    text: str | None = None
    frame_id: str | None = None
    usage: TokenUsage | None = None
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None
    error: str | None = None
    approval_id: str | None = None
    stop_reason: str | None = None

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
            if self.tool_call is not None or self.tool_result is not None or self.error is not None:
                raise ValueError("delta event carries only text")
        elif self.kind is StreamKind.TOOL_CALL:
            if self.tool_call is None:
                raise ValueError("tool_call event requires tool_call")
            if self.turn is not None or self.frame_id is not None or self.text is not None:
                raise ValueError("tool_call event carries only tool_call")
        elif self.kind is StreamKind.TOOL_RESULT:
            if self.tool_result is None:
                raise ValueError("tool_result event requires tool_result")
            if self.turn is not None or self.frame_id is not None or self.text is not None:
                raise ValueError("tool_result event carries only tool result/call")
        elif self.kind is StreamKind.DONE:
            if self.turn is None or self.turn.author is not TurnAuthor.AGENT:
                raise ValueError("done event requires an agent turn")
            if not self.frame_id:
                raise ValueError("done event requires frame_id")
            if self.text is not None:
                raise ValueError("done event does not carry text")
            if self.tool_call is not None or self.tool_result is not None or self.error is not None:
                raise ValueError("done event does not carry tool/error fields")
        elif self.kind is StreamKind.ERROR:
            if not self.error:
                raise ValueError("error event requires error")
            if self.turn is not None or self.frame_id is not None or self.text is not None:
                raise ValueError("error event does not carry turn/text/frame_id")


__all__ = ["StreamEvent", "StreamKind"]
