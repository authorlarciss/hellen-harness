"""tau/psi: build_runtime spill_sink/spill_provider wiring into ToolLoop."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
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
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class BigTool:
    manifest = ToolSpec(
        name="big_bootstrap_tool",
        description="big result for spill runtime test",
        input_schema={"type": "object"},
        risk=ToolRisk.READ,
    )

    def __init__(self) -> None:
        self.output = {"payload": "z" * 5000}
        self.calls = 0

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        self.calls += 1
        return ToolResult(
            call_id="c1",
            name="big_bootstrap_tool",
            ok=True,
            output=self.output,
        )


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="main",
        model="main-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, tool_name: str = "big_bootstrap_tool") -> None:
        self.tool_name = tool_name
        self.requests: list[ChatRequest] = []
        self.replies = [
            ResponderReply(tool_calls=(ToolCall(id="c1", name=tool_name, arguments={}),)),
            ResponderReply(text="done"),
        ]

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(
                text=reply.text,
                usage=reply.usage,
                tool_calls=reply.tool_calls,
            )

        return gen()

    def count_tokens(self, text: str) -> int | None:
        del text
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


async def test_build_runtime_spill_sink_reaches_created_tool_loop(
    tmp_path: Path,
) -> None:
    received: list[ToolResult] = []

    def sink(result: ToolResult) -> dict[str, Any]:
        received.append(result)
        return {"ref": "blob://runtime-spill", "sha256": "a" * 64}

    provider = ScriptedProvider()
    tool = BigTool()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=provider,
        tool_registry=ToolRegistry(builtins=[tool]),
        max_result_tokens=200,
        spill_sink=sink,
    )
    assert runtime.tool_loop is not None
    assert runtime.tool_loop.spill_sink is sink
    result = await runtime.tool_loop.run(_request())
    assert result.text == "done"
    assert tool.calls == 1
    assert len(received) == 1
    assert received[0].output == tool.output
    assert result.steps[0].tool_result.output == tool.output
    copy = provider.requests[1].tool_results[0]
    assert copy.output["truncated"] is True
    assert copy.output["spill_ref"] == {
        "ref": "blob://runtime-spill",
        "sha256": "a" * 64,
    }
    assert copy.output["spill"] == copy.output["spill_ref"]

    # Async provider alias + stream path also wired.
    async_received: list[ToolResult] = []

    async def async_provider_sink(result: ToolResult) -> str:
        async_received.append(result)
        return "artifact://runtime-stream"

    stream_provider = ScriptedProvider()
    stream_tool = BigTool()
    stream_runtime = await build_runtime(
        tmp_path / "ledger-stream",
        tmp_path / "model-stream",
        model_provider=stream_provider,
        tool_registry=ToolRegistry(builtins=[stream_tool]),
        max_result_tokens=100,
        spill_provider=async_provider_sink,
    )
    assert stream_runtime.tool_loop is not None
    assert stream_runtime.tool_loop.spill_provider is async_provider_sink
    stream_result = await stream_runtime.tool_loop.run_stream(_request())
    assert stream_result.text == "done"
    assert len(async_received) == 1
    stream_copy = stream_provider.requests[1].tool_results[0]
    assert stream_copy.output["spill_ref"] == "artifact://runtime-stream"
    assert stream_copy.output["spill"] == "artifact://runtime-stream"


async def test_build_runtime_spill_sink_triggers_plugin_mode_and_legacy_no_sink(
    tmp_path: Path,
) -> None:
    calls: list[ToolResult] = []

    def sink(result: ToolResult) -> str:
        calls.append(result)
        return "blob://plugin-mode"

    # Only spill_sink provided: plugin mode must create registry/loop.
    runtime = await build_runtime(
        tmp_path / "ledger-plugin",
        tmp_path / "model-plugin",
        spill_sink=sink,
    )
    assert runtime.tool_loop is not None
    assert runtime.tool_registry is not None
    assert runtime.tool_loop.spill_sink is sink
    assert "echo" in runtime.tool_registry
    assert calls == []

    # Without sink legacy runtime remains non-plugin and no web/spill wiring.
    legacy = await build_runtime(tmp_path / "ledger-legacy", tmp_path / "model-legacy")
    assert legacy.tool_loop is None
    assert legacy.tool_registry is None

    # With tool registry but no spill sink, truncation works without spill fields.
    provider = ScriptedProvider()
    tool = BigTool()
    no_sink_runtime = await build_runtime(
        tmp_path / "ledger-no-sink",
        tmp_path / "model-no-sink",
        model_provider=provider,
        tool_registry=ToolRegistry(builtins=[tool]),
        max_result_tokens=80,
    )
    assert no_sink_runtime.tool_loop is not None
    assert no_sink_runtime.tool_loop.spill_sink is None
    await no_sink_runtime.tool_loop.run(_request())
    copy = provider.requests[1].tool_results[0]
    assert copy.output["truncated"] is True
    assert "spill_ref" not in copy.output
    assert "spill" not in copy.output


async def test_build_runtime_preserves_custom_tool_loop_override_and_alias_conflict(
    tmp_path: Path,
) -> None:
    custom_calls: list[ToolResult] = []

    def custom_sink(result: ToolResult) -> str:
        custom_calls.append(result)
        return "blob://custom-loop"

    provider = ScriptedProvider()
    custom_loop = ToolLoop(
        provider,
        ToolRegistry(builtins=[BigTool()]),
        max_result_tokens=100,
        spill_sink=custom_sink,
    )
    runtime = await build_runtime(
        tmp_path / "ledger-custom",
        tmp_path / "model-custom",
        tool_loop=custom_loop,
        spill_sink=lambda result: "blob://runtime-ignored",
    )
    assert runtime.tool_loop is custom_loop
    assert runtime.tool_loop.spill_sink is custom_sink
    await runtime.tool_loop.run(_request())
    copy = provider.requests[1].tool_results[0]
    assert copy.output["spill_ref"] == "blob://custom-loop"
    assert len(custom_calls) == 1

    with pytest.raises(ValueError, match="spill_sink or spill_provider"):
        await build_runtime(
            tmp_path / "ledger-conflict",
            tmp_path / "model-conflict",
            spill_sink=lambda result: "a",
            spill_provider=lambda result: "b",
        )
