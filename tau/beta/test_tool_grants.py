"""tau/beta: read-only ToolGrant, deny-cache and escalation caps (ADR-0009)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.beta.public.approval_gate import HarnessApprovalGate
from hellen_harness.beta.public.approvals import ApprovalRepository
from hellen_harness.beta.public.grants import (
    ApprovalDenyCache,
    EscalationPolicy,
    EscalationTracker,
    ToolGrantStore,
)
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    GrantAuditEventType,
    GrantScope,
    PolicyDeniedError,
    SessionId,
    ToolCall,
    ToolContext,
    ToolPolicyDecision,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class MutableClock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now = self.now + timedelta(seconds=seconds)


class StaticTool:
    def __init__(self, spec: ToolSpec, output: str = "ok") -> None:
        self.manifest = spec
        self.output = output
        self.calls: list[dict[str, Any]] = []

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls.append(dict(arguments))
        return ToolResult(ok=True, output=self.output)


class RecordingGate:
    def __init__(self, *, allow: bool = True) -> None:
        self.calls: list[tuple[ToolSpec, ToolCall, ToolContext]] = []
        self.allow = allow

    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        self.calls.append((spec, call, context))
        if not self.allow:
            raise ApprovalRequiredError("approval required")
        return True


class AllowPolicy:
    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        return ToolPolicyDecision(allowed=True, reason="allowed")


def _read_spec(
    name: str = "read_tool",
    *,
    requires_approval: bool = True,
    scope: str = "read.scope",
    destructive: bool = False,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description="Read-only tool",
        risk=ToolRisk.READ,
        requires_approval=requires_approval,
        scopes=(scope,),
        destructive=destructive,
        input_schema={"type": "object"},
    )


def _context(
    *,
    session: str = "s1",
    turn: str = "t1",
    scopes: frozenset[str] = frozenset({"read.scope"}),
    role: str = "role-dev",
    cwd: str = "/work",
    approval_id: str | None = None,
    escalation: bool = False,
    metadata: dict[str, Any] | None = None,
) -> ToolContext:
    return ToolContext(
        actor=Actor.USER,
        scopes=scopes,
        session_id=SessionId(session),
        turn_id=turn,
        role=role,
        cwd=cwd,
        project="p",
        approval_id=approval_id,
        escalation=escalation,
        metadata=metadata or {},
    )


async def _approvals() -> ApprovalRepository:
    approvals = ApprovalRepository(StorageResolver().make_memory_storage(), clock=lambda: NOW)
    await approvals.ensure_schema()
    return approvals


def test_grant_store_issue_read_only_validation_and_audit() -> None:
    clock = MutableClock()
    events: list[Any] = []
    store = ToolGrantStore(clock=clock, audit_sink=events.append)
    read_spec = _read_spec()
    grant = store.issue(
        read_spec,
        scope=GrantScope.SESSION,
        session_id="s1",
        turn_id="t1",
        resource="/work",
        expires_at=NOW + timedelta(seconds=30),
        issued_by="policy",
    )
    assert grant.grant_id.startswith("grant_")
    assert grant.tool == "read_tool"
    assert grant.scope is GrantScope.SESSION
    assert grant.session_id == "s1" and grant.turn_id == "t1"
    assert grant.resource == "/work"
    assert grant.issued_at == NOW
    assert grant.revoked is False and grant.used is False
    assert [event.event_type for event in store.audit] == [GrantAuditEventType.ISSUED]
    assert store.audit[0].type == "issued"
    assert store.audit[0].issued_by == "policy"
    assert events == list(store.audit)

    for risk in (ToolRisk.WRITE, ToolRisk.EXECUTE, ToolRisk.NETWORK):
        with pytest.raises(ValueError, match="READ"):
            store.issue(tool="x", risk=risk)
    with pytest.raises(ValueError, match="destructive"):
        store.issue(tool="x", destructive=True)
    with pytest.raises(ValueError, match="non-destructive"):
        store.issue(
            ToolSpec(
                name="destructive_read",
                description="destructive",
                risk=ToolRisk.READ,
                destructive=True,
            )
        )
    with pytest.raises(ValueError):
        ToolGrantStore().issue(tool="x", ttl_s=0)


async def test_turn_grant_bypasses_approval_audit_and_expires_on_turn() -> None:
    clock = MutableClock()
    store = ToolGrantStore(clock=clock)
    spec = _read_spec()
    tool = StaticTool(spec)
    gate = RecordingGate(allow=False)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=gate,
        grant_store=store,
        clock=clock,
    )
    call = ToolCall(id="c1", name="read_tool", arguments={})
    ctx = _context(role="role-dev")

    grant = store.issue_for(spec, call, ctx, scope=GrantScope.TURN)
    first = await dispatcher.execute(call, ctx)
    assert first.ok is True
    assert tool.calls == [{}]
    assert gate.calls == []
    final_event = dispatcher.audit[-1]
    assert final_event.grant_id == grant.grant_id
    assert final_event.grant_used is True
    assert final_event.auto_approved_by == "grant"
    assert store.get(grant.grant_id) is not None
    used = store.get(grant.grant_id)
    assert used is not None and used.used is True and used.used_count == 1
    assert [event.event_type for event in store.audit] == [
        GrantAuditEventType.ISSUED,
        GrantAuditEventType.USED,
    ]

    # Same call works again in same turn with the same turn grant.
    second = await dispatcher.execute(call, ctx)
    assert second.ok is True
    assert store.get(grant.grant_id).used_count == 2  # type: ignore[union-attr]
    assert gate.calls == []

    # New turn does not see the turn-scoped grant.
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(call, _context(turn="t2"))
    assert len(gate.calls) == 1
    assert len(tool.calls) == 2

    # New session is also isolated.
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(call, _context(session="s2", turn="t1"))
    assert len(gate.calls) == 2

    # Revocation is immediate.
    store.revoke(grant.grant_id, reason="user revoked")
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(call, ctx)
    assert len(gate.calls) == 3
    assert len(tool.calls) == 2
    revoked_event = store.audit[-1]
    assert revoked_event.event_type is GrantAuditEventType.REVOKED
    assert revoked_event.reason == "user revoked"


async def test_session_grant_survives_new_turn_but_not_new_session_or_expiry() -> None:
    clock = MutableClock()
    store = ToolGrantStore(clock=clock)
    spec = _read_spec()
    tool = StaticTool(spec)
    gate = RecordingGate(allow=False)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=gate,
        grant_store=store,
        clock=clock,
    )
    call = ToolCall(id="c1", name="read_tool", arguments={})
    ctx = _context(turn="t1")
    grant = store.issue_for(
        spec,
        call,
        ctx,
        scope=GrantScope.SESSION,
        expires_at=NOW + timedelta(seconds=10),
    )
    assert (await dispatcher.execute(call, ctx)).ok is True
    assert (await dispatcher.execute(call, _context(turn="t2"))).ok is True
    assert gate.calls == []
    assert store.get(grant.grant_id).used_count == 2  # type: ignore[union-attr]

    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(call, _context(session="s2", turn="t1"))
    assert len(gate.calls) == 1

    clock.advance(11)
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(call, ctx)
    assert len(gate.calls) == 2
    assert any(event.event_type is GrantAuditEventType.EXPIRED for event in store.audit)
    expired_events = [
        event for event in store.audit if event.event_type is GrantAuditEventType.EXPIRED
    ]
    assert len(expired_events) == 1
    # No duplicate expired audit events on repeated checks.
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(call, ctx)
    assert (
        len([event for event in store.audit if event.event_type is GrantAuditEventType.EXPIRED])
        == 1
    )


async def test_grant_does_not_cover_write_execute_network_or_destructive() -> None:
    store = ToolGrantStore()
    base_call = ToolCall(id="c1", name="dual_tool", arguments={})
    ctx = _context(scopes=frozenset({"write.scope", "exec.scope", "net.scope"}))
    store.issue_for(_read_spec("dual_tool"), base_call, ctx, scope=GrantScope.SESSION)

    for risk in (ToolRisk.WRITE, ToolRisk.EXECUTE, ToolRisk.NETWORK):
        spec = ToolSpec(
            name="dual_tool",
            description="Risky",
            risk=risk,
            requires_approval=True,
            scopes=("write.scope", "exec.scope", "net.scope"),
            input_schema={"type": "object"},
        )
        tool = StaticTool(spec)
        gate = RecordingGate()
        dispatcher = ToolDispatcher(
            ToolRegistry(builtins=[tool]),
            approval_gate=gate,
            grant_store=store,
        )
        result = await dispatcher.execute(base_call, ctx)
        assert result.ok is True
        assert len(gate.calls) == 1
        assert dispatcher.audit[-1].grant_used is False
        assert dispatcher.audit[-1].grant_id is None
        assert tool.calls == [{}]

    destructive_spec = ToolSpec(
        name="dual_tool",
        description="Destructive read",
        risk=ToolRisk.READ,
        requires_approval=True,
        scopes=("read.scope",),
        destructive=True,
        input_schema={"type": "object"},
    )
    destructive_tool = StaticTool(destructive_spec)
    gate2 = RecordingGate()
    dispatcher2 = ToolDispatcher(
        ToolRegistry(builtins=[destructive_tool]),
        approval_gate=gate2,
        grant_store=store,
    )
    result = await dispatcher2.execute(
        ToolCall(id="c2", name="dual_tool", arguments={}),
        _context(),
    )
    assert result.ok is True
    assert len(gate2.calls) == 1
    assert dispatcher2.audit[-1].grant_used is False


async def test_deny_cache_per_turn_and_input_hash() -> None:
    approvals = await _approvals()
    gate = HarnessApprovalGate(approvals)
    spec = _read_spec()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[StaticTool(spec)]),
        approval_gate=gate,
    )
    call = ToolCall(id="c1", name="read_tool", arguments={"x": 1})
    ctx = _context()

    with pytest.raises(ApprovalRequiredError) as required:
        await dispatcher.execute(call, ctx)
    approval_id = required.value.approval_id
    assert approval_id is not None
    await approvals.deny(approval_id, reason="no")

    # First retry discovers denial and caches it.
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(call, ctx)
    count_after_deny = len(await approvals.list_approvals())
    assert count_after_deny == 1

    # Repeated same turn/tool/input does not create a new pending approval.
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(ToolCall(id="c2", name="read_tool", arguments={"x": 1}), ctx)
    assert len(await approvals.list_approvals()) == count_after_deny

    # Different input_hash in the same turn is a new action.
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(
            ToolCall(id="c3", name="read_tool", arguments={"x": 2}),
            ctx,
        )
    assert len(await approvals.list_approvals()) == 2

    # New turn resets the deny-cache.
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(call, _context(turn="t2"))
    assert len(await approvals.list_approvals()) == 3

    # Denial via gate helper also populates cache immediately.
    pending = await approvals.request(
        role="role-dev",
        actor=Actor.USER,
        cwd="/work",
        project="p",
        context_mode=ToolContext().context_mode,
        tool_name="read_tool",
        tool_call_id="c4",
        input_hash=ToolCall(id="c4", name="read_tool", arguments={"x": 4}).input_hash,
    )
    call4 = ToolCall(id="c4", name="read_tool", arguments={"x": 4})
    ctx4 = _context(turn="t4")
    await gate.deny(pending.id, call=call4, context=ctx4, reason="gate deny")
    with pytest.raises(PolicyDeniedError):
        await gate.check(spec, call4, ctx4)
    assert gate.deny_cache.is_denied("read_tool", call4.input_hash, ctx4)
    assert isinstance(gate.deny_cache, ApprovalDenyCache)


async def test_escalation_caps_defaults_configurable_and_audit() -> None:
    spec = _read_spec(requires_approval=True)
    tool = StaticTool(spec)
    gate = RecordingGate()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=gate,
        escalation_policy=EscalationPolicy(max_per_call_turn=1, max_per_session=10),
    )
    escalation_ctx = _context(turn="t1", escalation=True)

    call1 = ToolCall(id="c1", name="read_tool", arguments={})
    assert (await dispatcher.execute(call1, escalation_ctx)).ok is True
    assert len(gate.calls) == 1
    repeat = await dispatcher.execute(call1, escalation_ctx)
    assert repeat.ok is False
    assert repeat.status is ToolResultStatus.OK
    assert repeat.error_code == "escalation_limit"
    assert len(gate.calls) == 1
    assert dispatcher.audit[-1].decision.value == "denied"
    assert dispatcher.audit[-1].error_code == "escalation_limit"

    # New turn resets per-call/turn cap but session cap persists.
    assert (await dispatcher.execute(call1, _context(turn="t2", escalation=True))).ok is True
    assert len(gate.calls) == 2

    # Session cap configurable via constructor args.
    tool2 = StaticTool(spec)
    gate2 = RecordingGate()
    limited = ToolDispatcher(
        ToolRegistry(builtins=[tool2]),
        approval_gate=gate2,
        max_escalations_per_session=2,
    )
    for index in range(2):
        result = await limited.execute(
            ToolCall(id=f"s{index}", name="read_tool", arguments={}),
            _context(turn="t1", escalation=True),
        )
        assert result.ok is True
    blocked = await limited.execute(
        ToolCall(id="s-blocked", name="read_tool", arguments={}),
        _context(turn="t1", escalation=True),
    )
    assert blocked.ok is False
    assert blocked.error_code == "escalation_limit"
    assert len(gate2.calls) == 2
    assert len(tool2.calls) == 2

    # Metadata/argument escalation markers are recognized too.
    tool3 = StaticTool(spec)
    gate3 = RecordingGate()
    metadata_loop = ToolDispatcher(
        ToolRegistry(builtins=[tool3]),
        approval_gate=gate3,
        max_escalations_per_session=1,
    )
    meta_ctx = _context(turn="t1", metadata={"sandbox_permissions": "danger-full-access"})
    first_meta = await metadata_loop.execute(
        ToolCall(id="m1", name="read_tool", arguments={}),
        meta_ctx,
    )
    assert first_meta.ok is True
    second_meta = await metadata_loop.execute(
        ToolCall(id="m2", name="read_tool", arguments={}),
        _context(turn="t1", metadata={"escalation": True}),
    )
    assert second_meta.error_code == "escalation_limit"
    assert len(gate3.calls) == 1


async def test_escalation_does_not_use_read_grant_or_count_approval_retry_twice() -> None:
    store = ToolGrantStore()
    spec = _read_spec()
    tool = StaticTool(spec)
    gate = RecordingGate()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=gate,
        grant_store=store,
    )
    ctx = _context(turn="t1", escalation=True)
    call = ToolCall(id="c1", name="read_tool", arguments={})
    grant = store.issue_for(spec, call, _context(turn="t1"), scope=GrantScope.TURN)

    # Escalation is outside read-only grant coverage: approval gate is still called.
    first = await dispatcher.execute(call, ctx)
    assert first.ok is True
    assert len(gate.calls) == 1
    assert dispatcher.audit[-1].grant_used is False
    assert not store.get(grant.grant_id).used  # type: ignore[union-attr]

    tracker = dispatcher.escalation_tracker
    assert isinstance(tracker, EscalationTracker)
    retry_context = _context(turn="t1", approval_id="approval-1")
    retry = tracker.acquire(call, retry_context, approval_retry=True)
    assert retry.allowed is True
    assert tracker.call_attempts(call, _context(turn="t1")) == 1
    second = tracker.acquire(call, _context(turn="t1"))
    assert second.allowed is False
    assert second.error_code == "escalation_limit"
