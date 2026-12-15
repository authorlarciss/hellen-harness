"""tau/psi: optional ToolLoop wiring in SessionService.send."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ChatRequest,
    EchoModelProvider,
    EchoTool,
    ModelManifest,
    PolicyDeniedError,
    ResponderReply,
    RoleSpec,
    ToolCall,
    ToolManifest,
    ToolPolicyDecision,
    ToolResult,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="scripted",
        model="scripted-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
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


class FailResponder:
    async def respond(self, request: ChatRequest) -> ResponderReply:
        raise AssertionError("fallback responder must not be used")


class DangerTool:
    manifest = ToolManifest(
        name="danger",
        description="Needs approval",
        risk=ToolRisk.EXECUTE,
        requires_approval=True,
    )

    async def call(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        return ToolResult(ok=True, output="danger")


class DenyPolicy:
    def decide(self, spec: ToolSpec, call: ToolCall, context: Any) -> ToolPolicyDecision:
        return ToolPolicyDecision(allowed=False, reason="denied")


async def _runtime_with_role(tmp_path: Path, **kwargs: Any) -> Any:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        **kwargs,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    return runtime


async def test_send_with_echo_model_provider_and_echo_tool(tmp_path: Path) -> None:
    runtime = await _runtime_with_role(
        tmp_path,
        responder=FailResponder(),
        model_provider=EchoModelProvider(),
        tool_dispatcher=ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
    )
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert result.agent_turn.text == "echo: hello"
    assert result.usage is not None
    assert result.tool_steps == ()
    assert result.tool_loop is not None
    assert [turn.text for turn in await runtime.history(session.id)] == ["hello", "echo: hello"]


async def test_send_with_tool_call_returns_steps(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "hi"}),),
            ),
            ResponderReply(text="done"),
        ]
    )
    runtime = await _runtime_with_role(
        tmp_path,
        responder=FailResponder(),
        tool_loop=ToolLoop(provider, ToolRegistry(builtins=[EchoTool()])),
    )
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert result.agent_turn.text == "done"
    assert len(result.tool_steps) == 1
    assert result.tool_calls[0].name == "echo"
    assert result.tool_results[0].output == "echo: hi"
    assert provider.requests[0].tools[0].name == "echo"
    assert provider.requests[1].tool_results[0].output == "echo: hi"
    assert result.tool_loop is not None and result.tool_loop.iterations == 2


async def test_send_tool_policy_denied(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "x"}),),
            ),
            ResponderReply(text="never"),
        ]
    )
    runtime = await _runtime_with_role(
        tmp_path,
        responder=FailResponder(),
        model_provider=provider,
        tool_dispatcher=ToolDispatcher(ToolRegistry(builtins=[EchoTool()]), policy=DenyPolicy()),
    )
    session = await runtime.create_session("role-dev", cwd="/work")
    with pytest.raises(PolicyDeniedError):
        await runtime.send(session.id, "hello")


async def test_send_tool_approval_required(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c1", name="danger", arguments={}),),
            ),
            ResponderReply(text="never"),
        ]
    )
    runtime = await _runtime_with_role(
        tmp_path,
        responder=FailResponder(),
        model_provider=provider,
        tool_dispatcher=ToolDispatcher(ToolRegistry(builtins=[DangerTool()])),
    )
    session = await runtime.create_session("role-dev", cwd="/work")
    with pytest.raises(ApprovalRequiredError):
        await runtime.send(session.id, "hello")


async def test_send_fallback_without_tool_loop(tmp_path: Path) -> None:
    runtime = await _runtime_with_role(tmp_path)
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert result.agent_turn.text == "echo: hello"
    assert result.tool_steps == ()
    assert result.tool_loop is None
    assert result.usage is None
