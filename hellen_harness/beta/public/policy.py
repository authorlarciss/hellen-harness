"""Политика: применяет правила к роли; модель только хранит их."""

from __future__ import annotations

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_axis.psi.contracts.alpha import CategoricalValue, Entity, MeasurableValue
from hellen_ledger.psi.contracts.alpha import Budget

from hellen_harness.beta.public.roles import RoleRepository
from hellen_harness.psi.contracts.alpha import PolicyDecision


def _categorical(entity: Entity, axis: str) -> str | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return value.value if isinstance(value, CategoricalValue) else None


def _measurable(entity: Entity, axis: str) -> int | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return int(value.value) if isinstance(value, MeasurableValue) else None


def _min(*values: int | None) -> int | None:
    present = [value for value in values if value is not None]
    return min(present) if present else None


class PolicyEngine:
    """Правило: явный deny сильнее allow; бюджет — минимум всех источников."""

    def __init__(self, roles: RoleRepository) -> None:
        self._roles = roles

    async def decide(
        self,
        role: Entity,
        actor: Actor,
        requested_budget: Budget | None = None,
    ) -> PolicyDecision:
        policies = await self._roles.policies_for(str(role.id), actor)
        if any(_categorical(policy, "allow") == "deny" for policy in policies):
            return PolicyDecision(allowed=False, reason="explicit deny")

        approval = any(_categorical(policy, "requires_approval") == "true" for policy in policies)
        turns = [_measurable(role, "budget_turns")]
        turns.extend(_measurable(policy, "budget_turns") for policy in policies)
        tokens = [_measurable(role, "budget_tokens")]
        tokens.extend(_measurable(policy, "budget_tokens") for policy in policies)
        if requested_budget is not None:
            turns.append(requested_budget.turns)
            tokens.append(requested_budget.tokens_in)

        return PolicyDecision(
            allowed=True,
            reason="allowed" if policies else "no policy",
            requires_approval=approval,
            budget=Budget(
                turns=_min(*turns),
                tokens_in=_min(*tokens),
                minutes=requested_budget.minutes if requested_budget is not None else None,
            ),
        )


__all__ = ["PolicyEngine"]
