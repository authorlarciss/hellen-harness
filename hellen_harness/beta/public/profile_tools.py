"""Profile-aware visibility фильтра для tool specs."""

from __future__ import annotations

from collections.abc import Iterable

from hellen_harness.psi.contracts.alpha import SessionProfile, ToolSpec


def tool_visible_for_profile(spec: ToolSpec, profile: SessionProfile | None) -> bool:
    """Виден ли tool при profile.tools (имя tool или его scope).

    Пустой profile.tools сохраняет legacy-поведение: ограничение не задано.
    """
    if profile is None or not profile.tools:
        return True
    allowed = set(profile.tools)
    if spec.name in allowed:
        return True
    return any(scope in allowed for scope in spec.scopes)


def filter_tools_for_profile(
    specs: Iterable[ToolSpec],
    profile: SessionProfile | None,
) -> tuple[ToolSpec, ...]:
    return tuple(spec for spec in specs if tool_visible_for_profile(spec, profile))


__all__ = ["filter_tools_for_profile", "tool_visible_for_profile"]
