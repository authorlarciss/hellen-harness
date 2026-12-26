"""tau/gamma: HTTP step payloads include ToolResult status/error_code."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from hellen_harness.gamma.public.http_api import AgentApi
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    RoleSpec,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class PartialTool:
    manifest = ToolSpec(
        name="partial_tool",
        description="Partial result",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(
            ok=False,
            error="partial",
            status=ToolResultStatus.PARTIAL,
            error_code="handler_error",
        )


class TimeoutTool:
    manifest = ToolSpec(
        name="timeout_tool",
        description="Timeout result",
        risk=ToolRisk.READ,
        timeout_s=0.02,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        await asyncio.sleep(0.3)
        return ToolResult(ok=True, output="late")


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="scripted",
        model="scripted-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.replies = [
            ResponderReply(
                tool_calls=(
                    ToolCall(id="c1", name="partial_tool", arguments={}),
                    ToolCall(id="c2", name="timeout_tool", arguments={}),
                )
            ),
            ResponderReply(text="done"),
        ]

    async def complete(self, request: ChatRequest) -> ResponderReply:
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> Any:
        async def gen() -> Any:
            yield await self.complete(request)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


async def test_http_step_payload_status_error_code(tmp_path: Path) -> None:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=ScriptedProvider(),
        tool_dispatcher=ToolDispatcher(ToolRegistry(builtins=[PartialTool(), TimeoutTool()])),
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    api = AgentApi(runtime)
    response = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/messages",
        "",
        {"text": "hello"},
    )
    assert response.status == 200
    steps = response.body["steps"]
    assert steps[0]["status"] == "partial"
    assert steps[0]["error_code"] == "handler_error"
    assert steps[0]["tool_result"]["status"] == "partial"
    assert steps[0]["tool_result"]["error_code"] == "handler_error"
    assert steps[1]["status"] == "unknown"
    assert steps[1]["error_code"] == "timeout"
    assert steps[1]["tool_result"]["status"] == "unknown"
    assert steps[1]["tool_result"]["error_code"] == "timeout"
    assert response.body["agent"]["steps"][0]["status"] == "partial"

    turns = await api.handle("GET", f"/api/v1/agent/sessions/{session.id}/turns", "")
    assert turns.status == 200
    agent_steps = turns.body["turns"][-1]["steps"]
    assert [(step["status"], step["error_code"]) for step in agent_steps] == [
        ("partial", "handler_error"),
        ("unknown", "timeout"),
    ]
