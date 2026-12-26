"""tau/beta: token-aware truncation of tool results sent to the model."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.beta.public.tool_loop import DEFAULT_MAX_RESULT_TOKENS
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    EchoTool,
    ModelManifest,
    ResponderReply,
    Session,
    SessionId,
    StreamChunk,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class BigResultTool:
    manifest = ToolSpec(
        name="big_result",
        description="Returns a big result",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    def __init__(self) -> None:
        self.result = ToolResult(
            ok=False,
            error="big failure",
            status=ToolResultStatus.UNKNOWN,
            error_code="handler_error",
            output={"payload": "x" * 5000, "small": "ok"},
        )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return self.result


class TokenProvider:
    manifest = ModelManifest(
        provider_id="main",
        model="main-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(
        self,
        replies: list[ResponderReply],
        *,
        count_mode: str = "none",
    ) -> None:
        self.replies = list(replies)
        self.requests: list[ChatRequest] = []
        self.count_mode = count_mode
        self.count_calls = 0

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        self.count_calls += 1
        if self.count_mode == "half":
            return max(1, len(text) // 2)
        return None


def _request() -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="run",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt="run")


def _replies() -> list[ResponderReply]:
    return [
        ResponderReply(tool_calls=(ToolCall(id="c1", name="big_result", arguments={}),)),
        ResponderReply(text="done"),
    ]


def _assert_truncated_copy(
    full: ToolResult,
    copy: ToolResult,
    *,
    max_tokens: int,
    estimator: Any,
) -> None:
    assert copy is not full
    assert copy.call_id == full.call_id
    assert copy.name == full.name
    assert copy.ok is False
    assert copy.error == "big failure"
    assert copy.status is ToolResultStatus.UNKNOWN
    assert copy.error_code == "handler_error"
    assert copy.output != full.output
    assert isinstance(copy.output, dict)
    assert copy.output["truncated"] is True
    assert "preview" in copy.output
    encoded = json.dumps(copy.output, ensure_ascii=False, sort_keys=True, default=str)
    json.loads(encoded)
    assert estimator(encoded) <= max_tokens
    assert len(full.output["payload"]) == 5000


async def test_short_result_is_not_truncated_and_default_constant() -> None:
    assert DEFAULT_MAX_RESULT_TOKENS == 4000
    provider = TokenProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "hi"}),)),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
    )
    result = await loop.run(_request())
    assert result.steps[0].tool_result.output == "echo: hi"
    copy = provider.requests[1].tool_results[0]
    assert copy.output == "echo: hi"
    assert copy.ok is True
    assert copy.status is ToolResultStatus.OK
    assert copy.error_code is None


async def test_long_result_truncated_sync_full_step_preserved() -> None:
    tool = BigResultTool()
    provider = TokenProvider(_replies())
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=80,
    )
    result = await loop.run(_request())
    full = result.steps[0].tool_result
    assert full.output == tool.result.output
    assert full.ok is False
    assert full.error == "big failure"
    assert full.status is ToolResultStatus.UNKNOWN
    assert full.error_code == "handler_error"
    copy = provider.requests[1].tool_results[0]
    _assert_truncated_copy(
        full,
        copy,
        max_tokens=80,
        estimator=lambda text: (len(text) + 3) // 4,
    )


async def test_long_result_truncated_stream_and_count_tokens_used() -> None:
    tool = BigResultTool()
    provider = TokenProvider(_replies(), count_mode="half")
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=200,
    )
    result = await loop.run_stream(_request())
    assert result.text == "done"
    full = result.steps[0].tool_result
    assert full.output == tool.result.output
    copy = provider.requests[1].tool_results[0]
    _assert_truncated_copy(
        full,
        copy,
        max_tokens=200,
        estimator=lambda text: max(1, len(text) // 2),
    )
    assert provider.count_calls > 0


async def test_truncation_is_per_loop_and_can_be_disabled() -> None:
    tool = BigResultTool()
    limited_provider = TokenProvider(_replies())
    limited = ToolLoop(
        limited_provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=50,
    )
    await limited.run(_request())
    limited_copy = limited_provider.requests[1].tool_results[0]
    assert limited_copy.output["truncated"] is True

    unlimited_provider = TokenProvider(_replies())
    unlimited = ToolLoop(
        unlimited_provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=None,
    )
    result = await unlimited.run(_request())
    assert result.steps[0].tool_result.output == tool.result.output
    assert unlimited_provider.requests[1].tool_results[0].output == tool.result.output
