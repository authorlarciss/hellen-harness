"""Роль как данные: спецификация, которую пишут в модель."""

from __future__ import annotations

from dataclasses import dataclass

from hellen_harness.alpha.public.identity import ArchiveAccessPolicy


@dataclass(frozen=True, slots=True)
class RoleSpec:
    """Роль: инструменты, модель, бюджеты и персона.

    Это входные данные для `kind=role`; хранение и ревизии — в модели.
    """

    id: str
    model: str
    tools: tuple[str, ...] = ()
    max_depth: int = 0
    interrupt: bool = True
    budget_turns: int | None = None
    budget_tokens: int | None = None
    persona: str = ""
    cwd: str = ""
    role_version: str = "1"
    extends: str | None = None
    archive_policy: ArchiveAccessPolicy | None = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("role id must be non-empty")
        if not self.model.strip():
            raise ValueError("role model must be non-empty")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise ValueError("role max_depth must be an integer")
        if self.max_depth < 0:
            raise ValueError("role max_depth must be non-negative")
        for name, value in (
            ("budget_turns", self.budget_turns),
            ("budget_tokens", self.budget_tokens),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"role {name} must be a positive integer or None")
        object.__setattr__(self, "tools", tuple(self.tools))
        if self.archive_policy is not None and not isinstance(
            self.archive_policy, ArchiveAccessPolicy
        ):
            raise ValueError("role archive_policy must be ArchiveAccessPolicy or None")


__all__ = ["RoleSpec"]
