"""tau/beta: роли и политики как объекты модели."""

from __future__ import annotations

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_axis.psi.contracts.alpha import AxisKind
from hellen_ledger.psi.contracts.alpha import Budget
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.beta.public.policy import PolicyEngine
from hellen_harness.beta.public.roles import RoleRepository
from hellen_harness.psi.contracts.alpha import PolicySpec, RoleSpec


async def repository() -> RoleRepository:
    roles = RoleRepository(StorageResolver().make_memory_storage())
    await roles.ensure_schema()
    return roles


async def test_role_schema_and_roundtrip() -> None:
    roles = await repository()
    schema = await roles._storage.get_schema()  # noqa: SLF001 - тест схемы
    assert schema.axis("tool") is not None
    assert schema.axis("tool").kind is AxisKind.CATEGORICAL  # type: ignore[union-attr]
    assert schema.axis("persona") is not None

    role = await roles.put_role(
        RoleSpec(
            id="role-dev",
            model="echo",
            tools=("shell", "read"),
            max_depth=1,
            budget_turns=5,
            persona="developer",
        )
    )
    assert role.kind == "role"
    assert role.rev == 1
    assert role.address.id == "role-dev"
    fetched = await roles.get_role("role-dev")
    assert fetched is not None
    assert fetched.facets["tool"][0].value == "shell"  # type: ignore[union-attr]


async def test_role_update_keeps_revision() -> None:
    roles = await repository()
    first = await roles.put_role(RoleSpec(id="r", model="echo"))
    second = await roles.put_role(RoleSpec(id="r", model="echo-2"))
    assert second.rev == first.rev + 1
    assert second.facets["model"][0].value == "echo-2"  # type: ignore[union-attr]


async def test_policy_allow_deny_approval_budget() -> None:
    roles = await repository()
    role = await roles.put_role(RoleSpec(id="r", model="echo", budget_turns=5))
    policy = PolicyEngine(roles)

    no_policy = await policy.decide(role, Actor.USER)
    assert no_policy.allowed
    assert no_policy.budget.turns == 5

    await roles.put_policy(
        PolicySpec(
            id="p-deny",
            role="hellen://axis/entity/r",
            actor=Actor.AGENT,
            allow=False,
        )
    )
    denied = await policy.decide(role, Actor.AGENT)
    assert not denied.allowed

    await roles.put_policy(
        PolicySpec(
            id="p-allow",
            role="hellen://axis/entity/r",
            actor=Actor.USER,
            requires_approval=True,
            budget_turns=3,
        )
    )
    allowed = await policy.decide(role, Actor.USER, Budget(turns=4))
    assert allowed.allowed
    assert allowed.requires_approval
    assert allowed.budget.turns == 3


def test_role_spec_validation() -> None:
    with pytest.raises(ValueError):
        RoleSpec(id="", model="echo")
    with pytest.raises(ValueError):
        RoleSpec(id="r", model="")
    with pytest.raises(ValueError):
        RoleSpec(id="r", model="echo", budget_turns=0)
