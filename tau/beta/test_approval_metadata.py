"""tau/beta: per-call tool approval metadata and context-only compat."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.beta.public.approval_gate import HarnessApprovalGate
from hellen_harness.beta.public.approvals import ApprovalRepository
from hellen_harness.beta.public.builtin_tools import WorkspaceTool
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ApprovalStatus,
    ContextMode,
    PolicyDeniedError,
    ToolCall,
    ToolContext,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


async def _approvals() -> ApprovalRepository:
    approvals = ApprovalRepository(StorageResolver().make_memory_storage(), clock=lambda: NOW)
    await approvals.ensure_schema()
    return approvals


def _context(approval_id: str | None = None) -> ToolContext:
    return ToolContext(
        actor=Actor.USER,
        scopes=frozenset({"workspace.write"}),
        role="role-dev",
        cwd="/work",
        project="p",
        context_mode=ContextMode.DYNAMIC,
        approval_id=approval_id,
    )


async def test_workspace_write_metadata_and_other_call_denied(tmp_path: Path) -> None:
    approvals = await _approvals()
    root = tmp_path / "ws"
    root.mkdir()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[WorkspaceTool(root=root)]),
        approval_gate=HarnessApprovalGate(approvals),
    )
    call1 = ToolCall(
        id="call-1",
        name="workspace.write",
        arguments={"path": "one.txt", "content": "one"},
    )
    with pytest.raises(ApprovalRequiredError) as required:
        await dispatcher.execute(call1, _context())
    approval_id = required.value.approval_id
    assert approval_id is not None
    pending = await approvals.get(approval_id)
    assert pending is not None
    assert pending.tool_name == "workspace.write"
    assert pending.tool_call_id == "call-1"
    assert pending.input_hash == call1.input_hash

    await approvals.approve(approval_id, by="reviewer")
    other = ToolCall(
        id="call-2",
        name="workspace.write",
        arguments={"path": "two.txt", "content": "two"},
    )
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(other, _context(approval_id=approval_id))
    assert not (root / "two.txt").exists()

    with pytest.raises(ApprovalRequiredError) as second:
        await dispatcher.execute(other, _context())
    second_id = second.value.approval_id
    assert second_id is not None and second_id != approval_id
    second_pending = await approvals.get(second_id)
    assert second_pending is not None
    assert second_pending.tool_call_id == "call-2"
    assert second_pending.input_hash == other.input_hash

    # Same call id but different arguments must not reuse approval either.
    changed = ToolCall(
        id="call-1",
        name="workspace.write",
        arguments={"path": "one.txt", "content": "changed"},
    )
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(changed, _context(approval_id=approval_id))


async def test_context_only_approval_backward_compat(tmp_path: Path) -> None:
    approvals = await _approvals()
    root = tmp_path / "ws"
    root.mkdir()
    pending = await approvals.request(
        role="role-dev",
        actor=Actor.USER,
        cwd="/work",
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    assert pending.tool_name is None
    assert pending.tool_call_id is None
    assert pending.input_hash is None
    await approvals.approve(pending.id)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[WorkspaceTool(root=root)]),
        approval_gate=HarnessApprovalGate(approvals),
    )
    result = await dispatcher.execute(
        ToolCall(
            id="legacy-call",
            name="workspace.write",
            arguments={"path": "legacy.txt", "content": "legacy"},
        ),
        _context(approval_id=pending.id),
    )
    assert result.ok is True
    assert (root / "legacy.txt").read_text(encoding="utf-8") == "legacy"
    consumed = await approvals.get(pending.id)
    assert consumed is not None and consumed.status is ApprovalStatus.CONSUMED


async def test_agent_runtime_approve_deny_by_and_request(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    requested = await runtime.request(
        role="role-dev",
        cwd="/work",
        project="p",
        context_mode=ContextMode.DYNAMIC,
        tool_name="workspace.write",
        tool_call_id="c-req",
        input_hash="sha256:abc",
    )
    assert requested.tool_name == "workspace.write"
    assert requested.tool_call_id == "c-req"
    approved = await runtime.approve(requested.id, by="reviewer")
    assert approved.decided_by == "reviewer"

    second = await runtime.request(role="role-dev", cwd="/work", project="p")
    denied = await runtime.deny(second.id, reason="no", principal="admin:alice")
    assert denied.decided_by == "admin:alice"
