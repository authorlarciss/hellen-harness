"""Политика доступа как данные и результат её применения."""

from __future__ import annotations

from dataclasses import dataclass

from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.alpha.public.model import Budget


@dataclass(frozen=True, slots=True)
class PolicySpec:
    """Правило: кому и какую роль можно брать."""

    id: str
    role: str
    actor: Actor
    allow: bool = True
    requires_approval: bool = False
    budget_turns: int | None = None
    budget_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("policy id must be non-empty")
        if not self.role.strip():
            raise ValueError("policy role must be non-empty")
        if not isinstance(self.actor, Actor):
            object.__setattr__(self, "actor", Actor(self.actor))
        if not isinstance(self.allow, bool) or not isinstance(self.requires_approval, bool):
            raise ValueError("policy allow/requires_approval must be bool")
        for name, value in (
            ("budget_turns", self.budget_turns),
            ("budget_tokens", self.budget_tokens),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"policy {name} must be a positive integer or None")


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Итог: можно ли создавать/вести сессию и с какими пределами."""

    allowed: bool
    reason: str
    requires_approval: bool = False
    budget: Budget = Budget()


__all__ = ["PolicyDecision", "PolicySpec"]
