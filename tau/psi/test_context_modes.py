"""tau/psi: static/dynamic и окно сырого хвоста."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from hellen_ledger.psi.contracts.alpha import ContextMode

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextSettings,
    ResponderReply,
    RoleSpec,
    StreamChunk,
)


class Capture:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.prompts.append(request.prompt)
        return ResponderReply(text="ok")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.prompts.append(request.prompt)
        yield StreamChunk(text="ok")


async def test_static_ignores_summary_and_dynamic_uses_it(tmp_path: Path) -> None:
    capture = Capture()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    await runtime.send(session.id, "hello")
    user_turn = (await runtime.history(session.id))[0]
    await runtime.write_summary(session.id, user_turn.id, "short hello")

    await runtime.set_context(session.id, ContextSettings(raw_tail=0))
    await runtime.send(session.id, "dynamic")
    assert "user [summary]: short hello" in capture.prompts[-1]

    await runtime.set_context(session.id, ContextSettings(mode=ContextMode.STATIC, raw_tail=0))
    await runtime.send(session.id, "static")
    assert "user: hello" in capture.prompts[-1]
    assert "user [summary]" not in capture.prompts[-1]

    settings = await runtime.context_settings(session.id)
    assert settings.mode is ContextMode.STATIC
