"""tau/beta: ToolQuotaPolicy rate/quota/concurrency limits in ToolDispatcher."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.psi.contracts.alpha import (
    SessionId,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import (
    ToolDispatcher,
    ToolQuotaPolicy,
    ToolRegistry,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class MutableClock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


class EchoTool:
    manifest = ToolSpec(
        name="quota_tool",
        description="Quota echo",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    def __init__(self) -> None:
        self.calls = 0

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls += 1
        return ToolResult(ok=True, output="ok")


class OtherTool:
    manifest = ToolSpec(
        name="other_tool",
        description="Other quota tool",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output="other")


class FailTool:
    manifest = ToolSpec(
        name="fail_tool",
        description="Quota fail tool",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        raise RuntimeError("boom")


class BlockingTool:
    manifest = ToolSpec(
        name="blocking_tool",
        description="Blocking tool",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0
        self.completed = 0

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls += 1
        self.started.set()
        await self.release.wait()
        self.completed += 1
        return ToolResult(ok=True, output="done")


def _ctx(
    *,
    session: str | None = None,
    actor: Actor = Actor.USER,
) -> ToolContext:
    return ToolContext(
        actor=actor,
        session_id=SessionId(session) if session is not None else None,
    )


async def _exec(
    dispatcher: ToolDispatcher,
    name: str,
    context: ToolContext,
    *,
    call_id: str = "c1",
) -> ToolResult:
    return await dispatcher.execute(
        ToolCall(id=call_id, name=name, arguments={}),
        context,
    )


async def test_sliding_window_per_tool_refresh_and_audit() -> None:
    clock = MutableClock()
    policy = ToolQuotaPolicy(per_tool=2, window_s=10.0, clock=clock)
    tool = EchoTool()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        quota_policy=policy,
        clock=clock,
    )
    ctx = _ctx(session="s1")

    first = await _exec(dispatcher, "quota_tool", ctx, call_id="c1")
    second = await _exec(dispatcher, "quota_tool", ctx, call_id="c2")
    assert first.ok is True and second.ok is True and tool.calls == 2

    denied = await _exec(dispatcher, "quota_tool", ctx, call_id="c3")
    assert denied.ok is False
    assert denied.status is ToolResultStatus.OK
    assert denied.error_code == "rate_limited"
    assert tool.calls == 2
    assert dispatcher.audit[-1].decision.value == "denied"
    assert dispatcher.audit[-1].error_code == "rate_limited"
    assert dispatcher.audit[-1].status is ToolResultStatus.OK

    clock.advance(5)
    still_denied = await _exec(dispatcher, "quota_tool", ctx, call_id="c4")
    assert still_denied.error_code == "rate_limited"
    assert tool.calls == 2

    clock.advance(5.1)
    refreshed = await _exec(dispatcher, "quota_tool", ctx, call_id="c5")
    assert refreshed.ok is True
    assert tool.calls == 3


async def test_sliding_window_expires_individual_timestamps() -> None:
    clock = MutableClock()
    policy = ToolQuotaPolicy(per_tool=2, window_s=10.0, clock=clock)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[EchoTool()]),
        quota_policy=policy,
        clock=clock,
    )
    ctx = _ctx(session="s1")
    assert (await _exec(dispatcher, "quota_tool", ctx, call_id="c1")).ok is True
    clock.advance(6)
    assert (await _exec(dispatcher, "quota_tool", ctx, call_id="c2")).ok is True
    clock.advance(4.5)  # first call expired, second still within window
    assert (await _exec(dispatcher, "quota_tool", ctx, call_id="c3")).ok is True
    denied = await _exec(dispatcher, "quota_tool", ctx, call_id="c4")
    assert denied.error_code == "rate_limited"


async def test_session_and_actor_isolation_with_quota_exceeded() -> None:
    policy = ToolQuotaPolicy(per_session=1, window_s=60.0)
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[EchoTool()]), quota_policy=policy)
    a = await _exec(dispatcher, "quota_tool", _ctx(session="s1"), call_id="c1")
    assert a.ok is True
    b_denied = await _exec(dispatcher, "quota_tool", _ctx(session="s1"), call_id="c2")
    assert b_denied.ok is False
    assert b_denied.error_code == "quota_exceeded"
    assert b_denied.status is ToolResultStatus.OK
    other_session = await _exec(dispatcher, "quota_tool", _ctx(session="s2"), call_id="c3")
    assert other_session.ok is True
    assert dispatcher.audit[-1].decision.value == "ok"

    actor_policy = ToolQuotaPolicy(per_actor=1, window_s=60.0)
    actor_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[EchoTool()]),
        quota_policy=actor_policy,
    )
    user1 = await _exec(
        actor_dispatcher, "quota_tool", _ctx(session="a", actor=Actor.USER), call_id="c1"
    )
    assert user1.ok is True
    user1_denied = await _exec(
        actor_dispatcher, "quota_tool", _ctx(session="b", actor=Actor.USER), call_id="c2"
    )
    assert user1_denied.error_code == "quota_exceeded"
    agent = await _exec(
        actor_dispatcher, "quota_tool", _ctx(session="a", actor=Actor.AGENT), call_id="c3"
    )
    assert agent.ok is True


async def test_max_concurrent_tool_and_release_after_error() -> None:
    tool = BlockingTool()
    policy = ToolQuotaPolicy(max_concurrent_tool=1, window_s=60.0)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        quota_policy=policy,
    )
    ctx = _ctx(session="s1")
    first_task = asyncio.create_task(_exec(dispatcher, "blocking_tool", ctx, call_id="c1"))
    await tool.started.wait()

    busy = await _exec(dispatcher, "blocking_tool", ctx, call_id="c2")
    assert busy.ok is False
    assert busy.status is ToolResultStatus.OK
    assert busy.error_code == "tool_busy"
    assert tool.calls == 1
    assert dispatcher.audit[-1].decision.value == "denied"
    assert dispatcher.audit[-1].error_code == "tool_busy"

    tool.release.set()
    completed = await first_task
    assert completed.ok is True
    assert tool.completed == 1
    assert policy.active_count(tool="blocking_tool") == 0
    again = await _exec(dispatcher, "blocking_tool", ctx, call_id="c3")
    assert again.ok is True

    # Release also happens when handler raises.
    fail_tool = FailTool()
    fail_policy = ToolQuotaPolicy(max_concurrent_tool=1)
    fail_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[fail_tool]),
        quota_policy=fail_policy,
    )
    failed = await _exec(fail_dispatcher, "fail_tool", ctx, call_id="f1")
    assert failed.ok is False and failed.error_code == "handler_error"
    assert fail_policy.active_count(tool="fail_tool") == 0
    # A subsequent call is not blocked by the failed call's concurrency lease.
    ok_tool = EchoTool()
    ok_policy = ToolQuotaPolicy(max_concurrent_tool=1)
    ok_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[ok_tool]),
        quota_policy=ok_policy,
    )
    assert (await _exec(ok_dispatcher, "quota_tool", ctx, call_id="f2")).ok is True


async def test_max_concurrent_session() -> None:
    slow = BlockingTool()
    # Need two different tool names for session concurrency check.
    other = OtherTool()
    policy = ToolQuotaPolicy(max_concurrent_session=1, window_s=60.0)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[slow, other]),
        quota_policy=policy,
    )
    ctx = _ctx(session="same")
    first_task = asyncio.create_task(_exec(dispatcher, "blocking_tool", ctx, call_id="c1"))
    await slow.started.wait()
    busy = await _exec(dispatcher, "other_tool", ctx, call_id="c2")
    assert busy.ok is False
    assert busy.error_code == "tool_busy"
    other_session = await _exec(
        dispatcher,
        "other_tool",
        _ctx(session="other"),
        call_id="c3",
    )
    assert other_session.ok is True
    slow.release.set()
    assert (await first_task).ok is True
    assert policy.active_count(session="same") == 0


async def test_default_disabled_policy_and_direct_acquire() -> None:
    policy = ToolQuotaPolicy()
    assert policy.enabled is False
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[EchoTool()]), quota_policy=policy)
    result = await _exec(dispatcher, "quota_tool", _ctx(session="s1"))
    assert result.ok is True
    assert dispatcher.quota_policy is policy

    with pytest.raises(ValueError):
        ToolQuotaPolicy(per_tool=0)
    with pytest.raises(ValueError):
        ToolQuotaPolicy(window_s=0)
    with pytest.raises(ValueError):
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()]), quota_policy=policy, quota=policy)
