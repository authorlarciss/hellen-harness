"""Чат-цикл: запрос к рантайму и результат двух турнов."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from hellen_axis.psi.contracts.alpha import Entity

from hellen_harness.alpha.public.content_blocks import (
    BlobRefBlock,
    ContentBlock,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    blocks_from_prompt,
)
from hellen_harness.alpha.public.model import Session, Turn
from hellen_harness.alpha.public.tools import ToolCall, ToolResult, ToolSpec
from hellen_harness.alpha.public.usage import TokenUsage

if TYPE_CHECKING:
    from hellen_harness.alpha.public.identity import SessionProfile
    from hellen_harness.alpha.public.tool_loop import ToolLoopResult, ToolStep, UserInputStep


def _validate_profile(profile: object) -> None:
    if profile is None:
        return
    from hellen_harness.alpha.public.identity import SessionProfile

    if not isinstance(profile, SessionProfile):
        raise ValueError("chat request profile must be SessionProfile or None")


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
    content: tuple[ContentBlock, ...] = ()
    blocks: tuple[ContentBlock, ...] = ()
    profile: SessionProfile | None = None
    messages: tuple[UserInputStep, ...] = ()
    user_messages: tuple[UserInputStep, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "history", tuple(self.history))
        object.__setattr__(self, "tools", tuple(self.tools))
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))
        object.__setattr__(self, "tool_results", tuple(self.tool_results))
        if self.approval_id is not None and not self.approval_id.strip():
            raise ValueError("chat request approval_id must be non-empty or None")
        _validate_profile(self.profile)
        if (
            self.messages
            and self.user_messages
            and tuple(self.messages) != tuple(self.user_messages)
        ):
            raise ValueError("chat request messages and user_messages differ")
        messages = tuple(self.user_messages or self.messages)
        if messages:
            from hellen_harness.alpha.public.tool_loop import UserInputStep

            for message in messages:
                if not isinstance(message, UserInputStep):
                    raise ValueError("chat request user messages must be UserInputStep")
        object.__setattr__(self, "messages", messages)
        object.__setattr__(self, "user_messages", messages)
        content = tuple(self.content)
        blocks = tuple(self.blocks)
        if content and blocks and content != blocks:
            raise ValueError("chat request content and blocks differ")
        chosen = blocks or content
        for block in chosen:
            if not isinstance(block, (TextBlock, BlobRefBlock, ToolCallBlock, ToolResultBlock)):
                raise ValueError(f"unsupported chat content block {block!r}")
        if not chosen and self.prompt.strip():
            chosen = blocks_from_prompt(self.prompt)
        if not self.prompt.strip() and chosen:
            texts = [block.text for block in chosen if isinstance(block, TextBlock)]
            if texts:
                object.__setattr__(self, "prompt", "\n".join(texts))
        object.__setattr__(self, "content", chosen)
        object.__setattr__(self, "blocks", chosen)

    @property
    def injected_inputs(self) -> tuple[UserInputStep, ...]:
        return self.user_messages

    @property
    def user_inputs(self) -> tuple[UserInputStep, ...]:
        return self.user_messages

    @property
    def input_messages(self) -> tuple[UserInputStep, ...]:
        return self.user_messages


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
