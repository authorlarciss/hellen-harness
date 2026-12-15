"""tau/beta: HarnessApprovalGate + workspace.write approval flow."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    ChatRequest,
    ContextMode,
    ModelManifest,
    PolicyDeniedError,
    ResponderReply,
    RoleSpec,
    ToolCall,
    ToolContext,
    ToolPolicyDecision,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="scripted",
        model="scripted-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, replies: list[ResponderReply]) -> None:
        self._replies = list(replies)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return self._replies.pop(0)

    def stream(self, request: ChatRequest) -> Any:
        async def gen() -> Any:
            yield await self.complete(request)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


class DenyPolicy:
    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        return ToolPolicyDecision(allowed=False, reason="denied")


def _context(
    *,
    approval_id: str | None = None,
    project: str | None = "p",
    context_mode: ContextMode = ContextMode.DYNAMIC,
) -> ToolContext:
    return ToolContext(
        actor=Actor.USER,
        scopes=frozenset({"workspace.write"}),
        role="role-dev",
        cwd="/work",
        project=project,
        context_mode=context_mode,
        approval_id=approval_id,
    )


async def _approvals() -> ApprovalRepository:
    approvals = ApprovalRepository(StorageResolver().make_memory_storage(), clock=lambda: NOW)
    await approvals.ensure_schema()
    return approvals


async def test_harness_gate_request_approve_consume_workspace_write(tmp_path: Path) -> None:
    approvals = await _approvals()
    gate = HarnessApprovalGate(approvals)
    root = tmp_path / "ws"
    root.mkdir()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[WorkspaceTool(root=root)]),
        approval_gate=gate,
    )
    call = ToolCall(
        id="w1",
        name="workspace.write",
        arguments={"path": "out.txt", "content": "approved"},
    )

    with pytest.raises(ApprovalRequiredError) as required:
        await dispatcher.execute(call, _context())
    approval_id = required.value.approval_id
    assert approval_id is not None
    pending = await approvals.get(approval_id)
    assert pending is not None
    assert pending.status is ApprovalStatus.PENDING
    assert not (root / "out.txt").exists()

    await approvals.approve(approval_id)
    result = await dispatcher.execute(call, _context(approval_id=approval_id))
    assert result.ok is True
    assert (root / "out.txt").read_text(encoding="utf-8") == "approved"
    consumed = await approvals.get(approval_id)
    assert consumed is not None
    assert consumed.status is ApprovalStatus.CONSUMED

    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(call, _context(approval_id=approval_id))


async def test_harness_gate_denied_and_context_mismatch(tmp_path: Path) -> None:
    approvals = await _approvals()
    gate = HarnessApprovalGate(approvals)
    root = tmp_path / "ws"
    root.mkdir()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[WorkspaceTool(root=root)]),
        approval_gate=gate,
    )
    call = ToolCall(
        id="w2",
        name="workspace.write",
        arguments={"path": "denied.txt", "content": "no"},
    )
    with pytest.raises(ApprovalRequiredError) as required:
        await dispatcher.execute(call, _context(project="denied"))
    approval_id = required.value.approval_id
    assert approval_id is not None
    await approvals.deny(approval_id, reason="no")
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(call, _context(project="denied", approval_id=approval_id))
    assert not (root / "denied.txt").exists()

    with pytest.raises(ApprovalRequiredError) as second:
        await dispatcher.execute(call, _context(project="other"))
    second_id = second.value.approval_id
    assert second_id is not None
    await approvals.approve(second_id)
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(call, _context(project="mismatch", approval_id=second_id))


async def test_harness_gate_policy_deny(tmp_path: Path) -> None:
    approvals = await _approvals()
    root = tmp_path / "ws"
    root.mkdir()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[WorkspaceTool(root=root)]),
        policy=DenyPolicy(),
        approval_gate=HarnessApprovalGate(approvals),
    )
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(
                id="w3",
                name="workspace.write",
                arguments={"path": "no.txt", "content": "no"},
            ),
            _context(),
        )
    assert not (root / "no.txt").exists()


async def test_build_runtime_fallback_gate_approval_flow(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="workspace.write",
                        arguments={"path": "runtime.txt", "content": "runtime"},
                    ),
                ),
            ),
            ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="c2",
                        name="workspace.write",
                        arguments={"path": "runtime.txt", "content": "runtime"},
                    ),
                ),
            ),
            ResponderReply(text="approved write"),
        ]
    )
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=provider,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo", tools=("workspace.write",)))
    session = await runtime.create_session("role-dev", cwd=str(root), project="p")
    with pytest.raises(ApprovalRequiredError) as required:
        await runtime.send(session.id, "write")
    approval_id = required.value.approval_id
    assert approval_id is not None
    pending = await runtime.approvals.get(approval_id)
    assert pending is not None and pending.status is ApprovalStatus.PENDING

    await runtime.approve(approval_id)
    result = await runtime.send(session.id, "write", approval_id=approval_id)
    assert result.agent_turn.text == "approved write"
    assert (root / "runtime.txt").read_text(encoding="utf-8") == "runtime"
    consumed = await runtime.approvals.get(approval_id)
    assert consumed is not None and consumed.status is ApprovalStatus.CONSUMED
