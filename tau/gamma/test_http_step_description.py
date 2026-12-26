"""tau/gamma: ToolStep description in HTTP message/turns responses."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from hellen_harness.gamma.public.http_api import AgentApi
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    RoleSpec,
    StreamChunk,
    ToolCall,
)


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
                    ToolCall(
                        id="c1",
                        name="echo",
                        arguments={"text": "hi"},
                        description="why from agent",
                    ),
                )
            ),
            ResponderReply(text="done"),
        ]

    async def complete(self, request: ChatRequest) -> ResponderReply:
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


async def test_http_message_and_turns_include_step_description(tmp_path: Path) -> None:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=ScriptedProvider(),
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
    assert response.body["steps"][0]["description"] == "why from agent"
    assert response.body["steps"][0]["description_source"] == "agent"
    assert response.body["steps"][0]["tool_call"]["description"] == "why from agent"
    assert response.body["agent"]["steps"][0]["description"] == "why from agent"

    turns = await api.handle("GET", f"/api/v1/agent/sessions/{session.id}/turns", "")
    assert turns.status == 200
    agent_turn = turns.body["turns"][-1]
    assert agent_turn["steps"][0]["description"] == "why from agent"
    assert agent_turn["steps"][0]["description_source"] == "agent"
