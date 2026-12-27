"""tau/beta: ADR-0009 fail-closed dangerous audit and read degrade."""

from __future__ import annotations

from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.beta.public.tools import (
    AUDIT_UNAVAILABLE_ERROR_CODE,
    TOOL_AUDIT_DEGRADED_KEY,
    TOOL_AUDIT_UNAVAILABLE,
    TOOL_AUDIT_UNAVAILABLE_ERROR_CODE,
    ToolDispatcher,
)
from hellen_harness.psi.contracts.alpha import (
    ToolAuditDecision,
    ToolAuditEvent,
    ToolCall,
    ToolContext,
    ToolPolicyDecision,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolRegistry


class CountingTool:
    def __init__(self, spec: ToolSpec) -> None:
        self.manifest = spec
        self.calls = 0

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        self.calls += 1
        return ToolResult(ok=True, output="handler-ok")


class FailingTool(CountingTool):
    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        self.calls += 1
        raise RuntimeError("handler boom")


class SpyPolicy:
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


class SpyGate:
    def __init__(self, *, approved: bool = True) -> None:
        self.calls = 0
        self.consumed = 0
        self.approved = approved

    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        del spec, call, context
        self.calls += 1
        self.consumed += 1
        return self.approved


class FailingSyncSink:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, event: ToolAuditEvent) -> None:
        del event
        self.calls += 1
        raise RuntimeError("audit sink down")


class FailingAsyncSink:
    def __init__(self) -> None:
        self.calls = 0

    async def record(self, event: ToolAuditEvent) -> None:
        del event
        self.calls += 1
        raise OSError("async audit down")


class UnavailableSink:
    """Not callable and has no record()."""


def _tool(
    name: str,
    risk: ToolRisk,
    *,
    requires_approval: bool = True,
    destructive: bool = False,
    failing: bool = False,
) -> CountingTool:
    spec = ToolSpec(
        name=name,
        description=f"{name} test tool",
        input_schema={"type": "object"},
        risk=risk,
        requires_approval=requires_approval,
        destructive=destructive,
        scopes=("test",),
    )
    return FailingTool(spec) if failing else CountingTool(spec)


@pytest.mark.parametrize(
    ("risk", "destructive"),
    [
        (ToolRisk.WRITE, False),
        (ToolRisk.EXECUTE, False),
        (ToolRisk.NETWORK, False),
        (ToolRisk.READ, True),
    ],
)
async def test_dangerous_sink_failure_is_fail_closed_without_policy_gate_handler(
    risk: ToolRisk,
    destructive: bool,
) -> None:
    tool = _tool("danger", risk, destructive=destructive)
    policy = SpyPolicy()
    gate = SpyGate()
    sink = FailingSyncSink()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        policy=policy,
        approval_gate=gate,
        audit_sink=sink,
    )
    result = await dispatcher.execute(
        ToolCall(id="c1", name="danger", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert result.ok is False
    assert result.status is ToolResultStatus.OK
    assert result.error_code == TOOL_AUDIT_UNAVAILABLE_ERROR_CODE
    assert "audit" in (result.error or "").lower()
    assert tool.calls == 0
    assert policy.calls == 0
    assert gate.calls == 0
    assert gate.consumed == 0
    assert sink.calls == 1
    assert dispatcher.audit_degraded is True
    assert dispatcher.audit_available is False
    assert dispatcher.audit_degraded_count >= 1
    assert dispatcher.last_audit_error is not None
    assert dispatcher.audit_degraded_events
    assert any(event.error_code == "audit_unavailable" for event in dispatcher.audit)
    assert all(event.audit_degraded for event in dispatcher.audit_degraded_events)
    assert any(
        event.decision is ToolAuditDecision.ERROR
        and event.error_code == "audit_unavailable"
        and event.status is ToolResultStatus.OK
        for event in dispatcher.audit
    )


async def test_dangerous_async_sink_failure_and_unavailable_sink_fail_closed() -> None:
    tool = _tool("write_async", ToolRisk.WRITE)
    policy = SpyPolicy()
    gate = SpyGate()
    async_sink = FailingAsyncSink()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        policy=policy,
        approval_gate=gate,
        audit_sink=async_sink,  # type: ignore[arg-type]
    )
    result = await dispatcher.execute(
        ToolCall(id="c1", name="write_async", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert result.ok is False
    assert result.status is ToolResultStatus.OK
    assert result.error_code == AUDIT_UNAVAILABLE_ERROR_CODE
    assert async_sink.calls == 1
    assert tool.calls == policy.calls == gate.calls == gate.consumed == 0
    assert dispatcher.audit_degraded is True
    assert "async audit down" in (dispatcher.last_audit_error or "")

    unavailable = UnavailableSink()
    tool2 = _tool("write_unavailable", ToolRisk.WRITE)
    dispatcher2 = ToolDispatcher(
        ToolRegistry(builtins=[tool2]),
        policy=policy,
        approval_gate=gate,
        audit_sink=unavailable,  # type: ignore[arg-type]
    )
    result2 = await dispatcher2.execute(
        ToolCall(id="c2", name="write_unavailable", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert result2.ok is False
    assert result2.error_code == TOOL_AUDIT_UNAVAILABLE_ERROR_CODE
    assert tool2.calls == 0
    assert dispatcher2.audit_degraded is True


async def test_read_sink_failure_is_suppressed_and_marks_audit_degraded() -> None:
    for sink in (FailingSyncSink(), FailingAsyncSink()):
        tool = _tool("read_only", ToolRisk.READ, requires_approval=False)
        policy = SpyPolicy()
        dispatcher = ToolDispatcher(
            ToolRegistry(builtins=[tool]),
            policy=policy,
            audit_sink=sink,  # type: ignore[arg-type]
        )
        result = await dispatcher.execute(
            ToolCall(id="r1", name="read_only", arguments={}),
            ToolContext(scopes=frozenset({"test"})),
        )
        assert result.ok is True
        assert result.output == "handler-ok"
        assert tool.calls == 1
        assert policy.calls == 1
        assert sink.calls == 1
        assert dispatcher.audit_degraded is True
        assert dispatcher.audit_degraded_count >= 1
        assert dispatcher.last_audit_error is not None
        last_event = dispatcher.audit[-1]
        assert last_event.decision is ToolAuditDecision.OK
        assert last_event.audit_degraded is True
        assert last_event.degraded is True
        assert last_event.metadata[TOOL_AUDIT_DEGRADED_KEY] is True
        assert last_event.metadata["audit_error"]
        assert dispatcher.audit_degraded_events == (last_event,)
        assert dispatcher.audit_available is False

    # Read approval still consumes gate normally (best-effort audit only).
    tool = _tool("read_approval", ToolRisk.READ, requires_approval=True)
    gate = SpyGate()
    read_sink = FailingSyncSink()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=gate,
        audit_sink=read_sink,
    )
    result = await dispatcher.execute(
        ToolCall(id="r2", name="read_approval", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert result.ok is True
    assert tool.calls == 1
    assert gate.calls == 1 and gate.consumed == 1
    assert dispatcher.audit_degraded is True


async def test_dangerous_healthy_sink_preflight_and_success_failure_events() -> None:
    events: list[ToolAuditEvent] = []
    tool = _tool("write_ok", ToolRisk.WRITE)
    policy = SpyPolicy()
    gate = SpyGate()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        policy=policy,
        approval_gate=gate,
        audit_sink=events.append,
    )
    result = await dispatcher.execute(
        ToolCall(id="w1", name="write_ok", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert result.ok is True
    assert result.output == "handler-ok"
    assert tool.calls == 1
    assert policy.calls == 1
    assert gate.calls == 1 and gate.consumed == 1
    assert len(events) >= 2
    assert events[0].decision is ToolAuditDecision.ALLOWED
    assert events[0].reason == "audit preflight"
    assert events[0].metadata["phase"] == "preflight"
    assert events[-1].decision is ToolAuditDecision.OK
    assert dispatcher.audit_degraded is False
    assert dispatcher.audit_available is True

    failing_tool = _tool("write_fail", ToolRisk.WRITE, failing=True)
    fail_events: list[ToolAuditEvent] = []
    fail_policy = SpyPolicy()
    fail_gate = SpyGate()
    fail_dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[failing_tool]),
        policy=fail_policy,
        approval_gate=fail_gate,
        audit_sink=fail_events.append,
    )
    failed = await fail_dispatcher.execute(
        ToolCall(id="w2", name="write_fail", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert failed.ok is False
    assert failed.error_code == "handler_error"
    assert "handler boom" in (failed.error or "")
    assert failing_tool.calls == 1
    assert fail_policy.calls == 1
    assert fail_gate.calls == 1 and fail_gate.consumed == 1
    assert fail_events[0].decision is ToolAuditDecision.ALLOWED
    assert fail_events[-1].decision is ToolAuditDecision.ERROR
    assert fail_events[-1].error_code == "handler_error"
    assert fail_dispatcher.audit_degraded is False


async def test_execute_network_async_sink_success_and_exports() -> None:
    delivered: list[ToolAuditEvent] = []

    async def async_sink(event: ToolAuditEvent) -> None:
        delivered.append(event)

    for risk in (ToolRisk.EXECUTE, ToolRisk.NETWORK):
        tool = _tool(f"run_{risk.value}", risk, requires_approval=False)
        dispatcher = ToolDispatcher(
            ToolRegistry(builtins=[tool]),
            audit_sink=async_sink,
        )
        result = await dispatcher.execute(
            ToolCall(id=f"c-{risk.value}", name=tool.manifest.name, arguments={}),
            ToolContext(scopes=frozenset({"test"})),
        )
        assert result.ok is True
        assert tool.calls == 1
        assert dispatcher.audit_degraded is False
    assert any(event.decision is ToolAuditDecision.ALLOWED for event in delivered)
    assert any(event.decision is ToolAuditDecision.OK for event in delivered)
    assert TOOL_AUDIT_UNAVAILABLE_ERROR_CODE == "audit_unavailable"
    assert AUDIT_UNAVAILABLE_ERROR_CODE == TOOL_AUDIT_UNAVAILABLE_ERROR_CODE
    assert TOOL_AUDIT_UNAVAILABLE == TOOL_AUDIT_UNAVAILABLE_ERROR_CODE
    assert TOOL_AUDIT_DEGRADED_KEY == "audit_degraded"

    event = ToolAuditEvent(
        call_id="e1",
        tool="x",
        actor=Actor.USER,
        decision=ToolAuditDecision.OK,
        audit_degraded=True,
        metadata={TOOL_AUDIT_DEGRADED_KEY: True},
    )
    assert event.degraded is True
    assert event.metadata[TOOL_AUDIT_DEGRADED_KEY] is True
    with pytest.raises(ValueError):
        ToolAuditEvent(
            call_id="e2",
            tool="x",
            actor=Actor.USER,
            decision=ToolAuditDecision.OK,
            audit_degraded="yes",  # type: ignore[arg-type]
        )
