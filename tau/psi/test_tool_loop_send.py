"""tau/psi: optional ToolLoop wiring in SessionService.send."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    MODEL_ENTRY_GROUP,
    TOOL_ENTRY_GROUP,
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
from hellen_harness.psi.contracts.beta import (
    ModelRegistry,
    ToolDispatcher,
    ToolLoop,
    ToolRegistry,
    ToolStep,
)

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
    persisted = await runtime.sessions.steps(session.id, turn_id=result.agent_turn.id)
    assert persisted == result.tool_steps
    assert [step.tool_call.name for step in persisted] == ["echo"]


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


async def test_send_steps_persist_after_json_reopen(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c-persist", name="echo", arguments={"text": "hi"}),),
            ),
            ResponderReply(text="saved"),
        ]
    )
    runtime = await _runtime_with_role(
        tmp_path,
        responder=FailResponder(),
        tool_loop=ToolLoop(provider, ToolRegistry(builtins=[EchoTool()])),
    )
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert len(result.tool_steps) == 1

    reopened = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    persisted = await reopened.sessions.steps(session.id, turn_id=result.agent_turn.id)
    assert await reopened.steps(session.id, turn_id=result.agent_turn.id) == persisted
    assert persisted == result.tool_steps
    assert isinstance(persisted[0], ToolStep)
    assert persisted[0].tool_call.arguments == {"text": "hi"}
    assert persisted[0].tool_result.output == "echo: hi"
    assert persisted[0].model_text == ""


class FakePoint:
    def __init__(self, name: str, group: str, loaded: Any) -> None:
        self.name = name
        self.group = group
        self._loaded = loaded

    def load(self) -> Any:
        return self._loaded


async def test_build_runtime_discover_plugins_builtins(tmp_path: Path) -> None:
    runtime = await _runtime_with_role(tmp_path, discover_plugins=True)
    assert runtime.tool_loop is not None
    assert runtime.model_registry is not None
    assert runtime.tool_registry is not None
    assert [item.manifest.key for item in runtime.model_registry.available] == ["echo/echo-1"]
    assert [spec.name for spec in runtime.tool_registry.tools] == [
        "archive",
        "echo",
        "workspace.apply_patch",
        "workspace.edit",
        "workspace.glob",
        "workspace.grep",
        "workspace.list",
        "workspace.read",
        "workspace.write",
    ]
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert result.agent_turn.text == "echo: hello"
    assert result.tool_loop is not None


async def test_build_runtime_uses_discovered_registries(tmp_path: Path) -> None:
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c-reg", name="echo", arguments={"text": "registry"}),),
            ),
            ResponderReply(text="registry-final"),
        ]
    )
    model_registry = ModelRegistry(
        [FakePoint(name="scripted", group=MODEL_ENTRY_GROUP, loaded=provider)],
        builtins=[],
    )
    tool_registry = ToolRegistry(
        [FakePoint(name="echo-remote", group=TOOL_ENTRY_GROUP, loaded=EchoTool())],
        builtins=[],
    )
    runtime = await _runtime_with_role(
        tmp_path,
        responder=FailResponder(),
        model_registry=model_registry,
        tool_registry=tool_registry,
    )
    assert runtime.tool_registry is tool_registry
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert result.agent_turn.text == "registry-final"
    assert result.tool_steps[0].tool_call.name == "echo"
    assert result.tool_steps[0].tool_result.output == "echo: registry"
    assert provider.requests[0].tools[0].name == "echo"
    assert await runtime.steps(session.id, turn_id=result.agent_turn.id) == result.tool_steps


async def test_build_runtime_falls_back_to_echo_when_registries_empty(tmp_path: Path) -> None:
    runtime = await _runtime_with_role(
        tmp_path,
        model_registry=ModelRegistry(builtins=[]),
        tool_registry=ToolRegistry(builtins=[]),
    )
    assert runtime.tool_loop is not None
    assert [spec.name for spec in runtime.tool_registry.tools] == [
        "archive",
        "echo",
        "workspace.apply_patch",
        "workspace.edit",
        "workspace.glob",
        "workspace.grep",
        "workspace.list",
        "workspace.read",
        "workspace.write",
    ]
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert result.agent_turn.text == "echo: hello"
