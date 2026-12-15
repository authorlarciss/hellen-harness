"""tau/psi: роли, сессии и echo-чат через собранный рантайм."""

from __future__ import annotations

from pathlib import Path

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    BudgetExceededError,
    PolicyDeniedError,
    PolicySpec,
    RoleSpec,
)


async def test_session_role_rev_and_chat(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    role = await runtime.put_role(
        RoleSpec(id="role-dev", model="echo", budget_turns=2, persona="dev")
    )
    session = await runtime.create_session("role-dev", cwd="/work", project="p")
    assert session.role == "hellen://axis/entity/role-dev"
    assert session.role_rev == role.rev

    result = await runtime.send(session.id, "hello")
    assert result.user_turn.text == "hello"
    assert result.agent_turn.text == "echo: hello"
    assert result.agent_turn.frame_id == result.frame_id
    assert result.frame_id.startswith("sha256:")

    turns = await runtime.history(session.id)
    assert [turn.author.value for turn in turns] == ["user", "agent"]

    with pytest.raises(BudgetExceededError):
        await runtime.send(session.id, "again")


async def test_policy_deny_and_approval(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    await runtime.put_policy(
        PolicySpec(
            id="deny",
            role="hellen://axis/entity/role-dev",
            actor=Actor.USER,
            allow=False,
        )
    )
    with pytest.raises(PolicyDeniedError):
        await runtime.create_session("role-dev", cwd="/work")

    runtime2 = await build_runtime(tmp_path / "ledger2", tmp_path / "model2")
    await runtime2.put_role(RoleSpec(id="role-dev", model="echo"))
    await runtime2.put_policy(
        PolicySpec(
            id="approval",
            role="hellen://axis/entity/role-dev",
            actor=Actor.USER,
            requires_approval=True,
        )
    )
    with pytest.raises(ApprovalRequiredError):
        await runtime2.create_session("role-dev", cwd="/work")


async def test_role_persists_between_builds(tmp_path: Path) -> None:
    first = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await first.put_role(RoleSpec(id="role-dev", model="echo"))
    second = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    role = await second.roles.get_role("role-dev")
    assert role is not None
    assert role.facets["model"][0].value == "echo"  # type: ignore[union-attr]
