"""tau/psi: tip, edit и regenerate не теряют ветки."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ResponderReply,
    RoleSpec,
    StreamChunk,
)


class Capture:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.prompts.append(request.prompt)
        return ResponderReply(text=f"answer:{request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.prompts.append(request.prompt)
        yield StreamChunk(text=f"answer:{request.user_turn.text}")


async def test_edit_regenerate_and_tip(tmp_path: Path) -> None:
    capture = Capture()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    first = await runtime.send(session.id, "one")
    assert await runtime.line_tip(session.id) == first.agent_turn.id

    regenerated = await runtime.regenerate(session.id, first.agent_turn.id)
    assert regenerated.user_turn.id == first.user_turn.id
    assert regenerated.agent_turn.text == "answer:one"
    assert await runtime.line_tip(session.id) == regenerated.agent_turn.id
    assert len(await runtime.history(session.id)) == 3

    edited = await runtime.edit(session.id, first.user_turn.id, "edited")
    assert edited.user_turn.text == "edited"
    assert edited.agent_turn.text == "answer:edited"
    assert await runtime.line_tip(session.id) == edited.agent_turn.id
    assert len(await runtime.history(session.id)) == 5

    await runtime.set_line_tip(session.id, first.agent_turn.id)
    current = await runtime.line(session.id)
    assert [turn.id for turn in current] == [first.user_turn.id, first.agent_turn.id]

    await runtime.send(session.id, "old path")
    assert "edited" not in capture.prompts[-1]
    assert "current user:\nold path" in capture.prompts[-1]
