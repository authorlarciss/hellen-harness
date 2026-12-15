"""tau/beta: минимальный model/tool loop."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ChatRequest,
    EchoModelProvider,
    EchoTool,
    ModelManifest,
    PolicyDeniedError,
    ResponderReply,
    Session,
    SessionId,
    ToolCall,
    ToolContext,
    ToolLoopLimitError,
    ToolLoopTimeoutError,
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


def _request(text: str = "hello") -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    user_turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text=text,
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=user_turn, role=role, prompt=f"user: {text}")


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="scripted",
        model="scripted-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
        usage=False,
    )

    def __init__(self, replies: list[ResponderReply]) -> None:
        self._replies = list(replies)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if not self._replies:
            raise AssertionError("scripted provider ran out of replies")
        return self._replies.pop(0)

    def stream(self, request: ChatRequest) -> Any:
        async def gen() -> Any:
            yield await self.complete(request)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


class SlowProvider(ScriptedProvider):
    async def complete(self, request: ChatRequest) -> ResponderReply:
        await asyncio.sleep(0.05)
        return await super().complete(request)


class BrokenTool:
    manifest = ToolSpec(
        name="broken",
        description="Always fails",
        risk=ToolRisk.READ,
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        raise RuntimeError("boom")


class DangerTool:
    manifest = ToolSpec(
        name="danger",
        description="Needs approval",
        risk=ToolRisk.EXECUTE,
        requires_approval=True,
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output="danger-ok")


class DenyPolicy:
    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        return ToolPolicyDecision(allowed=False, reason="denied")


async def test_tool_loop_successful_call() -> None:
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="call-1", name="echo", arguments={"text": "hi"}),),
            ),
            ResponderReply(text="final answer"),
        ]
    )
    registry = ToolRegistry(builtins=[EchoTool()])
    loop = ToolLoop(provider, ToolDispatcher(registry))

    result = await loop.run(_request())

    assert result.text == "final answer"
    assert result.iterations == 2
    assert len(result.steps) == 1
    assert result.steps[0].tool_call.name == "echo"
    assert result.steps[0].tool_result.ok is True
    assert result.steps[0].tool_result.output == "echo: hi"
    assert provider.requests[0].tools[0].name == "echo"
    assert provider.requests[1].tool_results[0].output == "echo: hi"


async def test_tool_loop_multiple_iterations_and_registry_shorthand() -> None:
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "one"}),),
            ),
            ResponderReply(
                text="thinking",
                tool_calls=(ToolCall(id="c2", name="echo", arguments={"text": "two"}),),
            ),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        provider,
        ToolRegistry(builtins=[EchoTool()]),
        max_iterations=3,
    )

    result = await loop.execute(_request(), ToolContext(scopes=frozenset()))

    assert result.text == "done"
    assert result.iterations == 3
    assert [step.iteration for step in result.steps] == [1, 2]
    assert [step.tool_result.output for step in result.steps] == ["echo: one", "echo: two"]
    assert len(provider.requests[2].tool_results) == 2


async def test_tool_loop_echo_provider() -> None:
    loop = ToolLoop(EchoModelProvider(), ToolRegistry(builtins=[EchoTool()]))
    result = await loop.run(_request("hello"))
    assert result.text == "echo: hello"
    assert result.iterations == 1
    assert result.steps == ()
    assert result.usage is not None


async def test_tool_loop_denied_and_approval() -> None:
    denied_provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "x"}),),
            ),
            ResponderReply(text="never"),
        ]
    )
    denied = ToolLoop(
        denied_provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()]), policy=DenyPolicy()),
    )
    with pytest.raises(PolicyDeniedError):
        await denied.run(_request())

    approval_provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c2", name="danger", arguments={}),),
            ),
            ResponderReply(text="never"),
        ]
    )
    approval = ToolLoop(
        approval_provider,
        ToolDispatcher(ToolRegistry(builtins=[DangerTool()])),
    )
    with pytest.raises(ApprovalRequiredError):
        await approval.run(_request())


async def test_tool_loop_handler_error_is_returned_to_model() -> None:
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c1", name="broken", arguments={}),),
            ),
            ResponderReply(text="recovered"),
        ]
    )
    loop = ToolLoop(provider, ToolRegistry(builtins=[BrokenTool()]))
    result = await loop.run(_request())
    assert result.text == "recovered"
    assert len(result.steps) == 1
    assert result.steps[0].tool_result.ok is False
    assert result.steps[0].tool_result.error == "boom"
    assert provider.requests[1].tool_results[0].error == "boom"


async def test_tool_loop_limit_and_timeout() -> None:
    call = ToolCall(id="c1", name="echo", arguments={"text": "x"})
    provider = ScriptedProvider(
        [
            ResponderReply(text="", tool_calls=(call,)),
            ResponderReply(text="", tool_calls=(call,)),
        ]
    )
    limited = ToolLoop(
        provider,
        ToolRegistry(builtins=[EchoTool()]),
        max_iterations=2,
    )
    with pytest.raises(ToolLoopLimitError):
        await limited.run(_request())
    assert len(provider.requests) == 2

    slow = ToolLoop(
        SlowProvider([ResponderReply(text="late")]),
        ToolRegistry(builtins=[EchoTool()]),
        timeout_s=0.01,
    )
    with pytest.raises(ToolLoopTimeoutError):
        await slow.run(_request())
