"""tau/psi: usage и бюджет токенов."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    BudgetExceededError,
    ChatRequest,
    ResponderReply,
    RoleSpec,
    StreamChunk,
    TokenUsage,
)


class UsageResponder:
    async def respond(self, request: ChatRequest) -> ResponderReply:
        return ResponderReply(text="ok", usage=TokenUsage(4, 6, 10))

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(text="ok", usage=TokenUsage(4, 6, 10))


async def test_usage_budget_and_result(tmp_path: Path) -> None:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=UsageResponder(),
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo", budget_tokens=15))
    session = await runtime.create_session("role-dev", cwd="/work")

    first = await runtime.send(session.id, "one")
    assert first.usage is not None
    assert first.usage.total_tokens == 10
    assert await runtime.total_usage(session.id) == 10

    await runtime.send(session.id, "two")
    assert await runtime.total_usage(session.id) == 20
    with pytest.raises(BudgetExceededError):
        await runtime.send(session.id, "three")


async def test_stream_done_carries_usage(tmp_path: Path) -> None:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=UsageResponder(),
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    events = [event async for event in runtime.stream(session.id, "one")]
    done = events[-1]
    assert done.usage is not None
    assert done.usage.total_tokens == 10
    assert await runtime.total_usage(session.id) == 10
