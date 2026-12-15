"""tau/psi: range summary без записи turn и применение в prompt."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from hellen_ledger.psi.contracts.alpha import Summary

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
        return ResponderReply(text="short range")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.prompts.append(request.prompt)
        yield StreamChunk(text="short range")


async def test_range_summary_stored_and_applied(tmp_path: Path) -> None:
    capture = Capture()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    await runtime.send(session.id, "one")
    turns = await runtime.line(session.id)
    assert len(turns) == 2

    before = len(await runtime.history(session.id))
    summary = await runtime.summarize_range(
        session.id,
        (turns[0].id, turns[1].id),
        0.3,
    )
    assert isinstance(summary, Summary)
    assert summary.text == "short range"
    assert len(await runtime.history(session.id)) == before
    assert "[[SELECTED START]]" in capture.prompts[-1]
    assert "target_chars:" in capture.prompts[-1]
    assert [item.id for item in await runtime.range_summaries(session.id)] == [summary.id]

    await runtime.send(session.id, "next")
    assert "[range summary]: short range" in capture.prompts[-1]
    assert "user: one" not in capture.prompts[-1]


async def test_range_summary_not_applied_on_other_branch(tmp_path: Path) -> None:
    capture = Capture()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    first = await runtime.send(session.id, "one")
    turns = await runtime.line(session.id)
    await runtime.summarize_range(session.id, (turns[0].id, turns[1].id), 0.5)

    await runtime.edit(session.id, first.user_turn.id, "edited")
    await runtime.send(session.id, "after edit")
    assert "[range summary]" not in capture.prompts[-1]
    assert "user: edited" in capture.prompts[-1]
