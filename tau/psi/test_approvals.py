"""tau/psi: approval-цикл сессии."""

from __future__ import annotations

from pathlib import Path

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ApprovalStatus,
    PolicyDeniedError,
    PolicySpec,
    RoleSpec,
)


async def test_approval_then_session(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    await runtime.put_policy(
        PolicySpec(
            id="approval",
            role="hellen://axis/entity/role-dev",
            actor=Actor.USER,
            requires_approval=True,
        )
    )

    with pytest.raises(ApprovalRequiredError) as first:
        await runtime.create_session("role-dev", cwd="/work", project="p")
    approval_id = first.value.approval_id
    assert approval_id is not None

    pending = await runtime.list_approvals()
    assert pending[0].id == approval_id
    assert pending[0].status is ApprovalStatus.PENDING

    await runtime.approve(approval_id)
    session = await runtime.create_session(
        "role-dev",
        cwd="/work",
        project="p",
        approval_id=approval_id,
    )
    assert session.role_rev == 1

    approvals = await runtime.list_approvals()
    assert approvals[0].status is ApprovalStatus.CONSUMED

    result = await runtime.send(session.id, "hello")
    assert result.agent_turn.text == "echo: hello"

    with pytest.raises(ApprovalRequiredError):
        await runtime.create_session(
            "role-dev",
            cwd="/work",
            project="p",
            approval_id=approval_id,
        )


async def test_denied_approval_blocks_session(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    await runtime.put_policy(
        PolicySpec(
            id="approval",
            role="hellen://axis/entity/role-dev",
            actor=Actor.USER,
            requires_approval=True,
        )
    )
    with pytest.raises(ApprovalRequiredError) as first:
        await runtime.create_session("role-dev", cwd="/work", project="p")
    approval_id = first.value.approval_id
    assert approval_id is not None
    await runtime.deny(approval_id, reason="no")
    with pytest.raises(PolicyDeniedError):
        await runtime.create_session(
            "role-dev",
            cwd="/work",
            project="p",
            approval_id=approval_id,
        )
