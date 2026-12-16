"""Переход от legacy role entity к раздельным role/profile/model."""

from __future__ import annotations

from hellen_axis.psi.contracts.alpha import CategoricalValue, Entity, MeasurableValue, TextValue

from hellen_harness.psi.contracts.alpha import (
    AgentRole,
    LarSettings,
    ModelBinding,
    SessionProfile,
)


def _text(entity: Entity, axis: str) -> str:
    values = entity.facets.get(axis, ())
    if not values:
        return ""
    value = values[0]
    return value.value if isinstance(value, TextValue) else ""


def _tools(entity: Entity) -> tuple[str, ...]:
    values = entity.facets.get("tool", ())
    return tuple(value.value for value in values if isinstance(value, CategoricalValue))


def _number(entity: Entity, axis: str) -> int | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return int(value.value) if isinstance(value, MeasurableValue) else None


def role_from_entity(entity: Entity) -> AgentRole:
    """Собрать AgentRole из legacy role entity, не перенося model."""
    return AgentRole(
        id=str(entity.id),
        lar=LarSettings(),
        persona=_text(entity, "persona"),
        instructions="",
        version=_text(entity, "role_version") or "1",
    )


def profile_from_entity(entity: Entity) -> SessionProfile:
    """Технический профиль, видимый агенту; model/provider не входит."""
    raw_max_depth = _number(entity, "max_depth")
    # Legacy RoleSpec.max_depth=0 means "unset"; positive values are kept.
    max_depth = raw_max_depth if raw_max_depth is not None and raw_max_depth > 0 else None
    return SessionProfile(
        tools=_tools(entity),
        capabilities=(),
        context_limit=None,
        architecture="",
        workspace_scope=None,
        max_depth=max_depth,
    )


def model_binding_from_config(
    *,
    provider: str,
    model: str,
    params: dict[str, object] | None = None,
    credential_ref: str | None = None,
) -> ModelBinding:
    """Скрытый model binding из конфигурации runtime, не из role."""
    return ModelBinding(
        provider=provider,
        model=model,
        params=dict(params or {}),
        credential_ref=credential_ref,
    )


__all__ = [
    "model_binding_from_config",
    "profile_from_entity",
    "role_from_entity",
]
