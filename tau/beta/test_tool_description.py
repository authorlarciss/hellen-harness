"""tau/beta: ToolCall/ToolStep descriptions and fallback sources."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    DescriptionSource,
    EchoTool,
    ModelManifest,
    ResponderReply,
    Session,
    SessionId,
    StreamChunk,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolRisk,
    ToolSpec,
    ToolStep,
    Turn,
    TurnAuthor,
    TurnId,
    normalize_tool_call_description,
    resolve_tool_step_description,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class RecordingTool:
    def __init__(self) -> None:
        self.arguments: list[dict[str, Any]] = []
        self.manifest = ToolSpec(
            name="record",
            description="Record arguments",
            risk=ToolRisk.READ,
        )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.arguments.append(dict(arguments))
        return ToolResult(ok=True, output=arguments)


class RecordingPolicy:
    def __init__(self) -> None:
        self.calls: list[ToolCall] = []

    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> Any:
        self.calls.append(call)
        from hellen_harness.psi.contracts.alpha import ToolPolicyDecision

        return ToolPolicyDecision(allowed=True, reason="ok")


class CallProvider:
    manifest = ModelManifest(
        provider_id="scripted",
        model="scripted-1",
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


def test_tool_call_description_validation_and_normalization() -> None:
    call = ToolCall(
        id="c1",
        name="echo",
        arguments={"text": "hi", "description": "say hi"},
    )
    normalized = normalize_tool_call_description(call)
    assert normalized.arguments == {"text": "hi"}
    assert normalized.description == "say hi"
    assert normalized.id == "c1" and normalized.name == "echo"
    assert normalize_tool_call_description(normalized) is normalized
    with pytest.raises(ValueError):
        ToolCall(id="c2", name="echo", description=123)  # type: ignore[arg-type]


def test_tool_step_description_validation_and_resolution() -> None:
    call = ToolCall(id="c1", name="echo", description="why")
    spec = ToolSpec(name="echo", description="Echo input text")
    assert resolve_tool_step_description(call, spec) == ("why", DescriptionSource.AGENT)
    no_desc = ToolCall(id="c2", name="echo")
    assert resolve_tool_step_description(no_desc, spec) == (
        "Echo input text",
        DescriptionSource.TOOL,
    )
    assert resolve_tool_step_description(no_desc, None) == (
        "echo",
        DescriptionSource.GENERATOR,
    )
    step = ToolStep(
        iteration=1,
        tool_call=call,
        tool_result=ToolResult(call_id="c1", name="echo", ok=True),
        description="why",
        description_source="agent",  # type: ignore[arg-type]
    )
    assert step.description_source is DescriptionSource.AGENT
    with pytest.raises(ValueError):
        ToolStep(
            iteration=1,
            tool_call=call,
            tool_result=ToolResult(call_id="c1", name="echo", ok=True),
            description="",
            description_source=DescriptionSource.AGENT,
        )


async def test_dispatcher_extracts_description_from_arguments() -> None:
    tool = RecordingTool()
    policy = RecordingPolicy()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        policy=policy,
    )
    result = await dispatcher.execute(
        ToolCall(
            id="c1",
            name="record",
            arguments={"value": 1, "description": "agent note"},
        )
    )
    assert result.ok is True
    assert tool.arguments == [{"value": 1}]
    assert policy.calls[0].description == "agent note"


async def test_tool_loop_preserves_agent_description_and_fallback() -> None:
    provider = CallProvider(
        [
            ResponderReply(
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="echo",
                        arguments={"text": "hi"},
                        description="say hi",
                    ),
                )
            ),
            ResponderReply(
                tool_calls=(ToolCall(id="c2", name="echo", arguments={"text": "auto"}),)
            ),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(provider, ToolDispatcher(ToolRegistry(builtins=[EchoTool()])))
    result = await loop.run(_request())
    assert result.text == "done"
    first, second = result.steps
    assert first.description == "say hi"
    assert first.description_source is DescriptionSource.AGENT
    assert first.tool_call.description == "say hi"
    assert first.tool_call.arguments == {"text": "hi"}
    assert second.description == "Echo input text"
    assert second.description_source is DescriptionSource.TOOL
    assert second.tool_call.arguments == {"text": "auto"}

    stream_provider = CallProvider(
        [
            ResponderReply(
                tool_calls=(
                    ToolCall(
                        id="c3",
                        name="echo",
                        arguments={"text": "stream", "description": "stream why"},
                    ),
                )
            ),
            ResponderReply(text="stream done"),
        ]
    )
    stream_loop = ToolLoop(
        stream_provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
    )
    stream_result = await stream_loop.run_stream(_request())
    step = stream_result.steps[0]
    assert step.tool_call.description == "stream why"
    assert step.tool_call.arguments == {"text": "stream"}
    assert step.description == "stream why"
    assert step.description_source is DescriptionSource.AGENT
