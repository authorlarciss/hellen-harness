"""tau/psi: agent-выжимка заменяет исходный турн в prompt."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextSettings,
    ResponderReply,
    RoleSpec,
    StreamChunk,
)


class CaptureResponder:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.prompts.append(request.prompt)
        return ResponderReply(text="ok")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.prompts.append(request.prompt)
        yield StreamChunk(text="ok")


async def test_agent_summary_replaces_turn(tmp_path: Path) -> None:
    responder = CaptureResponder()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=responder,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")

    await runtime.send(session.id, "hello")
    assert "current user:\nhello" in responder.prompts[0]

    turns = await runtime.history(session.id)
    user_turn = turns[0]
    await runtime.write_summary(session.id, user_turn.id, "short hello")
    await runtime.set_context(session.id, ContextSettings(raw_tail=0))
    await runtime.send(session.id, "again")

    assert "user [summary]: short hello" in responder.prompts[1]
    assert "user: hello" not in responder.prompts[1]
    summaries = await runtime.summaries(session.id)
    assert any(summary.text == "short hello" for summary in summaries)
