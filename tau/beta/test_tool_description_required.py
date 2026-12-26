"""tau/beta: ToolSpec.description_required policy in dispatcher and ToolLoop."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.beta.public.tool_description import ToolDescriptionGenerator
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    DescriptionSource,
    ModelManifest,
    ResponderReply,
    Session,
    SessionId,
    StreamChunk,
    TokenUsage,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolPolicyDecision,
    ToolResult,
    ToolRisk,
    ToolSpec,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class RequiredTool:
    manifest = ToolSpec(
        name="required_tool",
        description="Required tool description from spec",
        risk=ToolRisk.READ,
        description_required=True,
        input_schema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "additionalProperties": False,
        },
    )

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls.append(dict(arguments))
        return ToolResult(ok=True, output="ok")


class OptionalTool:
    manifest = ToolSpec(
        name="optional_tool",
        description="Optional tool spec description",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls.append(dict(arguments))
        return ToolResult(ok=True, output="optional-ok")


class RecordingPolicy:
    def __init__(self) -> None:
        self.calls = 0

    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        self.calls += 1
        return ToolPolicyDecision(allowed=True, reason="ok")


class DescriptionProvider:
    manifest = ModelManifest(
        provider_id="desc",
        model="desc-1",
        capabilities=("chat",),
        context_window=2048,
        max_output=128,
        usage=True,
    )

    def __init__(
        self,
        text: str | None = "generated description",
        *,
        fail: bool = False,
    ) -> None:
        self.text = text
        self.fail = fail
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if self.fail:
            raise RuntimeError("generator failed")
        if self.text is None:
            return ResponderReply(text="   ")
        return ResponderReply(
            text=self.text,
            usage=TokenUsage(prompt_tokens=2, completion_tokens=3, total_tokens=5),
        )

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, usage=reply.usage)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


class CallProvider:
    manifest = ModelManifest(
        provider_id="main",
        model="main-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, replies: list[ResponderReply]) -> None:
        self.replies = list(replies)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


def _request() -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="hello",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt="hello")


def test_description_required_dto_validation_and_manifest() -> None:
    spec = ToolSpec(name="x", description="x", description_required=True)
    assert spec.description_required is True
    with pytest.raises(ValueError):
        ToolSpec(name="x", description="x", description_required="yes")  # type: ignore[arg-type]
    manifest = ToolManifest(
        name="y",
        description="y",
        description_required=True,
    )
    assert manifest.specs[0].description_required is True


async def test_dispatcher_direct_required_description() -> None:
    tool = RequiredTool()
    policy = RecordingPolicy()
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[tool]), policy=policy)

    missing = await dispatcher.execute(
        ToolCall(id="c1", name="required_tool", arguments={"value": "x"})
    )
    assert missing.ok is False
    assert missing.error_code == "description_required"
    assert "description" in (missing.error or "")
    assert tool.calls == []
    assert policy.calls == 0
    assert dispatcher.audit[-1].error_code == "description_required"
    assert dispatcher.audit[-1].reason == "description_required"

    provided = await dispatcher.execute(
        ToolCall(
            id="c2",
            name="required_tool",
            arguments={"value": "x"},
            description="why",
        )
    )
    assert provided.ok is True
    assert tool.calls == [{"value": "x"}]
    assert policy.calls == 1

    via_reserved = await dispatcher.execute(
        ToolCall(
            id="c3",
            name="required_tool",
            arguments={"value": "y", "description": "reserved why"},
        )
    )
    assert via_reserved.ok is True
    assert tool.calls[-1] == {"value": "y"}
    assert via_reserved.output == "ok"


async def test_loop_required_missing_generator_and_agent() -> None:
    # Missing: no generator, no agent description -> error, handler not called.
    tool = RequiredTool()
    provider = CallProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="required_tool", arguments={}),)),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(provider, ToolDispatcher(ToolRegistry(builtins=[tool])))
    result = await loop.run(_request())
    assert result.text == "done"
    step = result.steps[0]
    assert step.tool_result.ok is False
    assert step.tool_result.error_code == "description_required"
    assert step.description is None
    assert step.description_source is DescriptionSource.NONE
    assert tool.calls == []

    # Generator available -> handler runs, source generator.
    tool = RequiredTool()
    desc_provider = DescriptionProvider("generated description")
    generator = ToolDescriptionGenerator(desc_provider, max_chars=80, timeout=1)
    provider = CallProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="required_tool", arguments={}),)),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        description_generator=generator,
    )
    result = await loop.run(_request())
    assert result.text == "done"
    step = result.steps[0]
    assert step.tool_result.ok is True
    assert step.description == "generated description"
    assert step.description_source is DescriptionSource.GENERATOR
    assert step.tool_call.description is None
    assert tool.calls == [{}]
    assert len(desc_provider.requests) == 1
    assert result.usage is not None and result.usage.total_tokens == 5

    # Generator fails -> description_required, no silent ToolSpec fallback.
    tool = RequiredTool()
    fail_generator = ToolDescriptionGenerator(
        DescriptionProvider(fail=True),
        max_chars=80,
        timeout=1,
    )
    provider = CallProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="required_tool", arguments={}),)),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        description_generator=fail_generator,
    )
    result = await loop.run(_request())
    step = result.steps[0]
    assert step.tool_result.error_code == "description_required"
    assert step.description is None
    assert step.description_source is DescriptionSource.NONE
    assert tool.calls == []

    # Agent description wins; generator is not called.
    tool = RequiredTool()
    desc_provider = DescriptionProvider("should not be used")
    generator = ToolDescriptionGenerator(desc_provider, max_chars=80, timeout=1)
    provider = CallProvider(
        [
            ResponderReply(
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="required_tool",
                        arguments={},
                        description="agent why",
                    ),
                )
            ),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        description_generator=generator,
    )
    result = await loop.run(_request())
    step = result.steps[0]
    assert step.description == "agent why"
    assert step.description_source is DescriptionSource.AGENT
    assert tool.calls == [{}]
    assert desc_provider.requests == []


async def test_optional_tool_keeps_fallback_without_required_error() -> None:
    tool = OptionalTool()
    provider = CallProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="optional_tool", arguments={}),)),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(provider, ToolDispatcher(ToolRegistry(builtins=[tool])))
    result = await loop.run(_request())
    step = result.steps[0]
    assert step.tool_result.ok is True
    assert step.description == "Optional tool spec description"
    assert step.description_source is DescriptionSource.TOOL
    assert tool.calls == [{}]


async def test_stream_required_missing_and_generated_events() -> None:
    tool = RequiredTool()
    provider = CallProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="required_tool", arguments={}),)),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(provider, ToolDispatcher(ToolRegistry(builtins=[tool])))
    events = [event async for event in loop.stream(_request())]
    tool_result_events = [event for event in events if event.kind.value == "tool_result"]
    assert len(tool_result_events) == 1
    event = tool_result_events[0]
    assert event.tool_result is not None
    assert event.tool_result.error_code == "description_required"
    assert event.error_code == "description_required"
    final = [event for event in events if event.kind.value == "done"][-1]
    assert final.result is not None
    assert final.result.steps[0].tool_result.error_code == "description_required"
    assert tool.calls == []

    tool = RequiredTool()
    desc_provider = DescriptionProvider("stream generated")
    generator = ToolDescriptionGenerator(desc_provider, max_chars=80, timeout=1)
    provider = CallProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="required_tool", arguments={}),)),
            ResponderReply(text="stream done"),
        ]
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        description_generator=generator,
    )
    events = [event async for event in loop.stream(_request())]
    event = next(event for event in events if event.kind.value == "tool_result")
    assert event.tool_result is not None
    assert event.tool_result.ok is True
    assert event.error_code is None
    final = [item for item in events if item.kind.value == "done"][-1]
    assert final.result is not None
    step = final.result.steps[0]
    assert step.description == "stream generated"
    assert step.description_source is DescriptionSource.GENERATOR
    assert tool.calls == [{}]
