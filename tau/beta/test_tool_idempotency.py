"""tau/beta: optional ToolDispatcher idempotency cache enforcement."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.beta.public.tools import (
    DEFAULT_IDEMPOTENCY_MAX_ENTRIES,
    DEFAULT_IDEMPOTENCY_TTL_S,
    TOOL_IDEMPOTENT_REPLAY_KEY,
    ToolDispatcher,
    ToolIdempotencyCache,
    ToolIdempotencyEntry,
)
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    SessionId,
    ToolAuditDecision,
    ToolCall,
    ToolContext,
    ToolPolicyDecision,
    ToolResult,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import (
    ToolIdempotencyCache as ExportedToolIdempotencyCache,
)
from hellen_harness.psi.contracts.beta import (
    ToolRegistry,
)


class CountingIdempotentTool:
    def __init__(
        self,
        name: str = "idempotent_tool",
        *,
        idempotent: bool = True,
        requires_approval: bool = False,
        risk: ToolRisk = ToolRisk.READ,
        timeout_s: float | None = None,
        output_schema: dict[str, Any] | None = None,
        output: Any = None,
        fail: bool = False,
        failed_result: bool = False,
    ) -> None:
        self.manifest = ToolSpec(
            name=name,
            description="idempotency test tool",
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "additionalProperties": False,
            },
            output_schema=output_schema,
            risk=risk,
            requires_approval=requires_approval,
            idempotent=idempotent,
            timeout_s=timeout_s,
            scopes=("test",),
        )
        self.calls = 0
        self.output = output
        self.fail = fail
        self.failed_result = failed_result

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls += 1
        if self.fail:
            raise RuntimeError("idempotent boom")
        if self.failed_result:
            return ToolResult(ok=False, error="failed result", error_code="handler_error")
        if self.output is not None:
            return ToolResult(ok=True, output=self.output)
        return ToolResult(ok=True, output={"echo": arguments.get("value", "")})


class PolicySpy:
    def __init__(self, *, allowed: bool = True) -> None:
        self.calls = 0
        self.allowed = allowed

    def decide(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> ToolPolicyDecision:
        del spec, call, context
        self.calls += 1
        return ToolPolicyDecision(allowed=self.allowed, reason="policy")


class GateSpy:
    def __init__(self, *, approved: bool = True) -> None:
        self.calls = 0
        self.approved = approved

    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        del spec, call, context
        self.calls += 1
        return self.approved


class NumericClock:
    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class DatetimeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


def _ctx(
    *,
    session: str = "s1",
    cwd: str = "/work",
    project: str | None = None,
    actor: Actor = Actor.USER,
) -> ToolContext:
    return ToolContext(
        actor=actor,
        scopes=frozenset({"test"}),
        session_id=SessionId(session),
        cwd=cwd,
        project=project,
    )


def _call(call_id: str = "c1", value: str = "x") -> ToolCall:
    return ToolCall(
        id=call_id,
        name="idempotent_tool",
        arguments={"value": value},
    )


async def test_idempotency_default_off_and_injected_cache_replay() -> None:
    tool = CountingIdempotentTool()
    off_dispatcher = ToolDispatcher(ToolRegistry(builtins=[tool]))
    assert off_dispatcher.idempotency_enabled is False
    assert off_dispatcher.idempotency_cache is None
    assert (await off_dispatcher.execute(_call("o1"), _ctx())).ok is True
    assert (await off_dispatcher.execute(_call("o2"), _ctx())).ok is True
    assert tool.calls == 2
    assert off_dispatcher.idempotency_key(_call("o2"), _ctx()) == off_dispatcher.idempotency_key(
        _call("o1"), _ctx()
    )
    off_dispatcher.clear_idempotency_cache()
    assert off_dispatcher.invalidate_idempotency("missing") == 0

    cache = ToolIdempotencyCache(ttl_s=60, max_entries=10)
    events: list[Any] = []
    tool = CountingIdempotentTool()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        audit_sink=events.append,
        idempotency_cache=cache,
    )
    assert dispatcher.idempotency_enabled is True
    assert dispatcher.idempotency_cache is cache
    first = await dispatcher.execute(_call("c1"), _ctx())
    second = await dispatcher.execute(_call("c2"), _ctx())
    assert first.ok is True
    assert second.ok is True
    assert first.call_id == "c1"
    assert second.call_id == "c2"
    assert second.name == "idempotent_tool"
    assert first.output == second.output == {"echo": "x"}
    assert tool.calls == 1
    assert len(cache) == 1
    key = dispatcher.idempotency_key(_call("c3"), _ctx())
    assert cache.get(key) is not None
    assert key in cache
    assert events[-1].metadata[TOOL_IDEMPOTENT_REPLAY_KEY] is True
    assert events[-1].metadata["idempotent_replay"] is True
    assert events[-1].reason == "idempotent replay"
    assert events[-1].decision is ToolAuditDecision.OK
    assert events[-1].output_hash == events[0].output_hash
    # Normal first event isn't marked as replay.
    assert events[0].metadata.get(TOOL_IDEMPOTENT_REPLAY_KEY, False) is False

    # Input key order and reserved description don't change canonical key.
    reordered = ToolCall(
        id="c4",
        name="idempotent_tool",
        arguments={"value": "x", "description": "reserved"},
    )
    assert dispatcher.idempotency_key(reordered, _ctx()) == key
    third = await dispatcher.execute(reordered, _ctx())
    assert third.ok is True
    assert third.call_id == "c4"
    assert tool.calls == 1

    # Non-idempotent tools bypass cache (handler runs every time).
    non_idem = CountingIdempotentTool(name="non_idempotent", idempotent=False)
    non_idem_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[non_idem]),
        idempotency_cache=cache,
    )
    non_call = ToolCall(id="n1", name="non_idempotent", arguments={"value": "x"})
    await non_idem_dispatcher.execute(non_call, _ctx())
    await non_idem_dispatcher.execute(
        ToolCall(id="n2", name="non_idempotent", arguments={"value": "x"}),
        _ctx(),
    )
    assert non_idem.calls == 2


async def test_idempotency_enabled_flag_auto_cache_with_datetime_clock() -> None:
    clock = DatetimeClock()
    tool = CountingIdempotentTool()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        idempotency=True,
        idempotency_ttl_s=10.0,
        idempotency_max_entries=4,
        clock=clock,
    )
    assert dispatcher.idempotency_cache is not None
    assert dispatcher.idempotency_cache.ttl_s == 10.0
    assert dispatcher.idempotency_cache.max_entries == 4
    await dispatcher.execute(_call("c1"), _ctx())
    await dispatcher.execute(_call("c2"), _ctx())
    assert tool.calls == 1
    clock.advance(11)
    await dispatcher.execute(_call("c3"), _ctx())
    assert tool.calls == 2


async def test_idempotency_security_policy_and_approval_checks_before_cache() -> None:
    cache = ToolIdempotencyCache(ttl_s=60)
    tool = CountingIdempotentTool(
        requires_approval=True,
        risk=ToolRisk.WRITE,
    )
    policy = PolicySpy()
    gate = GateSpy()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        policy=policy,
        approval_gate=gate,
        idempotency_cache=cache,
    )
    first = await dispatcher.execute(_call("c1"), _ctx())
    assert first.ok is True
    assert tool.calls == 1
    assert policy.calls == 1
    assert gate.calls == 1
    second = await dispatcher.execute(_call("c2"), _ctx())
    assert second.ok is True
    assert tool.calls == 1
    assert policy.calls == 2  # policy still enforced on replay
    assert gate.calls == 2  # approval still enforced on replay

    # Missing scope / invalid arguments still rejected before cache lookup.
    denied_scope_tool = CountingIdempotentTool(name="scoped", requires_approval=False)
    scoped_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[denied_scope_tool]),
        idempotency_cache=cache,
    )
    with pytest.raises(PolicyDeniedError):
        await scoped_dispatcher.execute(
            ToolCall(id="s1", name="scoped", arguments={"value": "x"}),
            ToolContext(scopes=frozenset(), session_id=SessionId("s1"), cwd="/work"),
        )
    assert denied_scope_tool.calls == 0
    invalid = await scoped_dispatcher.execute(
        ToolCall(id="s2", name="scoped", arguments={"bad": 1}),
        _ctx(),
    )
    assert invalid.ok is False
    assert invalid.error_code == "invalid_arguments"
    assert denied_scope_tool.calls == 0

    # Policy deny prevents cache replay even when entry exists.
    deny_tool = CountingIdempotentTool(name="policy_tool")
    deny_cache = ToolIdempotencyCache(ttl_s=60)
    allow_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[deny_tool]),
        idempotency_cache=deny_cache,
    )
    await allow_dispatcher.execute(
        ToolCall(id="p1", name="policy_tool", arguments={"value": "x"}),
        _ctx(),
    )
    assert deny_tool.calls == 1
    deny_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[deny_tool]),
        policy=PolicySpy(allowed=False),
        idempotency_cache=deny_cache,
    )
    with pytest.raises(PolicyDeniedError):
        await deny_dispatcher.execute(
            ToolCall(id="p2", name="policy_tool", arguments={"value": "x"}),
            _ctx(),
        )
    assert deny_tool.calls == 1

    # Approval denial/required prevents cache replay without gate.
    approval_tool = CountingIdempotentTool(name="approval_tool", requires_approval=True)
    approval_cache = ToolIdempotencyCache(ttl_s=60)
    populate_gate = GateSpy()
    populate = ToolDispatcher(
        ToolRegistry(builtins=[approval_tool]),
        approval_gate=populate_gate,
        idempotency_cache=approval_cache,
    )
    await populate.execute(
        ToolCall(id="a1", name="approval_tool", arguments={"value": "x"}),
        _ctx(),
    )
    assert approval_tool.calls == 1 and populate_gate.calls == 1
    no_gate = ToolDispatcher(
        ToolRegistry(builtins=[approval_tool]),
        idempotency_cache=approval_cache,
    )
    with pytest.raises(ApprovalRequiredError):
        await no_gate.execute(
            ToolCall(id="a2", name="approval_tool", arguments={"value": "x"}),
            _ctx(),
        )
    assert approval_tool.calls == 1
    deny_gate = GateSpy(approved=False)
    denied_gate_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[approval_tool]),
        approval_gate=deny_gate,
        idempotency_cache=approval_cache,
    )
    with pytest.raises(ApprovalRequiredError):
        await denied_gate_dispatcher.execute(
            ToolCall(id="a3", name="approval_tool", arguments={"value": "x"}),
            _ctx(),
        )
    assert approval_tool.calls == 1
    assert deny_gate.calls == 1


async def test_idempotency_context_isolation_session_cwd_project_actor() -> None:
    tool = CountingIdempotentTool()
    cache = ToolIdempotencyCache(ttl_s=60)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        idempotency_cache=cache,
    )
    contexts = [
        _ctx(session="s1", cwd="/work", project="p1", actor=Actor.USER),
        _ctx(session="s2", cwd="/work", project="p1", actor=Actor.USER),
        _ctx(session="s1", cwd="/other", project="p1", actor=Actor.USER),
        _ctx(session="s1", cwd="/work", project="p2", actor=Actor.USER),
        _ctx(session="s1", cwd="/work", project="p1", actor=Actor.AGENT),
    ]
    keys = {dispatcher.idempotency_key(_call(), ctx) for ctx in contexts}
    assert len(keys) == len(contexts)
    for index, ctx in enumerate(contexts):
        result = await dispatcher.execute(_call(f"c{index}"), ctx)
        assert result.ok is True
    assert tool.calls == len(contexts)
    assert len(cache) == len(contexts)
    # Replay only in the matching full context.
    replayed = await dispatcher.execute(_call("replay"), contexts[2])
    assert replayed.ok is True
    assert tool.calls == len(contexts)
    assert dispatcher.audit[-1].metadata[TOOL_IDEMPOTENT_REPLAY_KEY] is True


async def test_idempotency_failed_invalid_timeout_not_cached() -> None:
    # Handler exception.
    fail_tool = CountingIdempotentTool(name="fail_tool", fail=True)
    fail_cache = ToolIdempotencyCache(ttl_s=60)
    fail_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[fail_tool]),
        idempotency_cache=fail_cache,
    )
    fail_call = ToolCall(id="f1", name="fail_tool", arguments={"value": "x"})
    assert (await fail_dispatcher.execute(fail_call, _ctx())).error_code == "handler_error"
    assert (await fail_dispatcher.execute(fail_call, _ctx())).error_code == "handler_error"
    assert fail_tool.calls == 2
    assert len(fail_cache) == 0

    # Failed ToolResult.
    failed_tool = CountingIdempotentTool(name="failed_result", failed_result=True)
    failed_cache = ToolIdempotencyCache(ttl_s=60)
    failed_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[failed_tool]),
        idempotency_cache=failed_cache,
    )
    failed_call = ToolCall(id="fr1", name="failed_result", arguments={"value": "x"})
    assert (await failed_dispatcher.execute(failed_call, _ctx())).ok is False
    assert (await failed_dispatcher.execute(failed_call, _ctx())).ok is False
    assert failed_tool.calls == 2
    assert len(failed_cache) == 0

    # Invalid output.
    invalid_tool = CountingIdempotentTool(
        name="invalid_output_tool",
        output_schema={"type": "object", "required": ["ok"]},
        output={"bad": True},
    )
    invalid_cache = ToolIdempotencyCache(ttl_s=60)
    invalid_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[invalid_tool]),
        idempotency_cache=invalid_cache,
    )
    invalid_call = ToolCall(id="i1", name="invalid_output_tool", arguments={"value": "x"})
    first_invalid = await invalid_dispatcher.execute(invalid_call, _ctx())
    second_invalid = await invalid_dispatcher.execute(invalid_call, _ctx())
    assert first_invalid.error_code == "invalid_output"
    assert second_invalid.error_code == "invalid_output"
    assert invalid_tool.calls == 2
    assert len(invalid_cache) == 0

    # Timeout.
    class TimeoutTool(CountingIdempotentTool):
        async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
            self.calls += 1
            await asyncio.sleep(0.05)
            return ToolResult(ok=True, output={"echo": arguments.get("value", "")})

    timeout_tool = TimeoutTool(name="timeout_tool", timeout_s=0.01)
    timeout_cache = ToolIdempotencyCache(ttl_s=60)
    timeout_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[timeout_tool]),
        idempotency_cache=timeout_cache,
    )
    timeout_call = ToolCall(id="t1", name="timeout_tool", arguments={"value": "x"})
    assert (await timeout_dispatcher.execute(timeout_call, _ctx())).error_code == "timeout"
    assert (await timeout_dispatcher.execute(timeout_call, _ctx())).error_code == "timeout"
    assert timeout_tool.calls == 2
    assert len(timeout_cache) == 0


async def test_idempotency_ttl_clear_invalidate_max_entries() -> None:
    clock = NumericClock()
    cache = ToolIdempotencyCache(ttl_s=10, max_entries=2, clock=clock)
    tool = CountingIdempotentTool(name="ttl_tool")
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        idempotency_cache=cache,
    )
    call = ToolCall(id="t1", name="ttl_tool", arguments={"value": "a"})
    await dispatcher.execute(call, _ctx())
    clock.advance(9)
    await dispatcher.execute(call, _ctx())
    assert tool.calls == 1
    clock.advance(2)  # expired
    assert len(cache) == 0
    await dispatcher.execute(call, _ctx())
    assert tool.calls == 2
    key = dispatcher.idempotency_key(call, _ctx())
    assert cache.get(key) is not None

    dispatcher.clear_idempotency_cache()
    assert len(cache) == 0
    await dispatcher.execute(call, _ctx())
    assert tool.calls == 3
    assert cache.invalidate(key) == 1
    assert cache.get(key) is None
    await dispatcher.execute(call, _ctx())
    assert tool.calls == 4
    assert dispatcher.invalidate_idempotency(tool="ttl_tool") == 1
    assert len(cache) == 0

    # Max entries evicts oldest entry.
    clock2 = NumericClock()
    max_cache = ToolIdempotencyCache(ttl_s=60, max_entries=2, clock=clock2)
    max_tool = CountingIdempotentTool(name="max_tool")
    max_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[max_tool]),
        idempotency_cache=max_cache,
    )
    calls = [ToolCall(id=f"m{i}", name="max_tool", arguments={"value": str(i)}) for i in range(3)]
    for call in calls:
        await max_dispatcher.execute(call, _ctx())
    assert max_tool.calls == 3
    assert len(max_cache) == 2
    first_key = max_dispatcher.idempotency_key(calls[0], _ctx())
    assert max_cache.get(first_key) is None
    await max_dispatcher.execute(calls[0], _ctx())
    assert max_tool.calls == 4
    assert len(max_cache) == 2
    await max_dispatcher.execute(calls[2], _ctx())
    assert max_tool.calls == 4  # second occurrence still cached

    with pytest.raises(ValueError):
        ToolIdempotencyCache(ttl_s=0)
    with pytest.raises(ValueError):
        ToolIdempotencyCache(max_entries=0)
    assert DEFAULT_IDEMPOTENCY_TTL_S > 0
    assert DEFAULT_IDEMPOTENCY_MAX_ENTRIES > 0
    assert ExportedToolIdempotencyCache is ToolIdempotencyCache
    entry = ToolIdempotencyEntry(
        key="k",
        tool="t",
        result=ToolResult(ok=True, output="x"),
        stored_at=0.0,
        expires_at=1.0,
    )
    assert entry.expired(1.0) is True
    assert entry.expired(0.5) is False
