"""tau/psi: ToolStep description persistence through archive/JSON reopen."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    DescriptionSource,
    ModelManifest,
    ResponderReply,
    RoleSpec,
    StreamChunk,
    ToolCall,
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
        self.replies = list(replies)

    async def complete(self, request: ChatRequest) -> ResponderReply:
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


async def test_step_description_persists_on_json_reopen(tmp_path: Path) -> None:
    root = tmp_path / "steps"
    provider = ScriptedProvider(
        [
            ResponderReply(
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="echo",
                        arguments={"text": "hi"},
                        description="agent explanation",
                    ),
                )
            ),
            ResponderReply(text="done"),
        ]
    )
    runtime = await build_runtime(
        root / "ledger",
        root / "model",
        model_provider=provider,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    step = result.tool_steps[0]
    assert step.description == "agent explanation"
    assert step.description_source is DescriptionSource.AGENT
    assert step.tool_call.description == "agent explanation"
    persisted = await runtime.steps(session.id, turn_id=result.agent_turn.id)
    assert persisted == result.tool_steps

    reopened = await build_runtime(root / "ledger", root / "model")
    after = await reopened.steps(session.id, turn_id=result.agent_turn.id)
    assert after == result.tool_steps
    tool_after = [step for step in after if isinstance(step, ToolStep)]
    assert len(tool_after) == len(after)
    assert tool_after[0].description == "agent explanation"
    assert tool_after[0].description_source is DescriptionSource.AGENT
    assert tool_after[0].tool_call.description == "agent explanation"
