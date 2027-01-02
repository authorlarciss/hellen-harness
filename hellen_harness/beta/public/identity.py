"""Переход от legacy role entity к раздельным role/profile/model."""

from __future__ import annotations

import json

from hellen_axis.psi.contracts.alpha import CategoricalValue, Entity, MeasurableValue, TextValue

from hellen_harness.psi.contracts.alpha import (
    AgentRole,
    ArchiveAccessPolicy,
    ArchiveReadMode,
    ArchiveWriteMode,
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


def _categorical(entity: Entity, axis: str) -> str | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return value.value if isinstance(value, CategoricalValue) else None


def _optional_text(entity: Entity, axis: str) -> str | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    if not isinstance(value, TextValue):
        return None
    return value.value or None


def _texts(entity: Entity, axis: str) -> tuple[str, ...]:
    values = entity.facets.get(axis, ())
    return tuple(value.value for value in values if isinstance(value, TextValue) and value.value)


def archive_policy_from_entity(entity: Entity) -> ArchiveAccessPolicy | None:
    raw_policy = _optional_text(entity, "role_archive_policy")
    if raw_policy is not None:
        try:
            data = json.loads(raw_policy)
            if not isinstance(data, dict):
                raise ValueError("policy JSON must be an object")
            return ArchiveAccessPolicy.from_dict(data)
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid role archive_policy: {error}") from error
    policy_axes = (
        "role_archive_character_id",
        "role_archive_character_ref",
        "role_archive_allowed_archive_ids",
        "role_archive_allowed_kinds",
        "role_archive_read_mode",
        "role_archive_write_mode",
    )
    if not any(axis in entity.facets for axis in policy_axes):
        return None
    return ArchiveAccessPolicy(
        character_id=_optional_text(entity, "role_archive_character_id"),
        character_ref=_optional_text(entity, "role_archive_character_ref"),
        allowed_archive_ids=_texts(entity, "role_archive_allowed_archive_ids"),
        allowed_kinds=_texts(entity, "role_archive_allowed_kinds"),
        read_mode=ArchiveReadMode(_categorical(entity, "role_archive_read_mode") or "all"),
        write_mode=ArchiveWriteMode(_categorical(entity, "role_archive_write_mode") or "all"),
    )


def role_from_entity(entity: Entity) -> AgentRole:
    """Собрать AgentRole из legacy role entity, не перенося model."""
    return AgentRole(
        id=str(entity.id),
        lar=LarSettings(),
        persona=_text(entity, "persona"),
        instructions="",
        version=_text(entity, "role_version") or "1",
        archive_policy=archive_policy_from_entity(entity),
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
        archive_policy=archive_policy_from_entity(entity),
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
    "archive_policy_from_entity",
    "model_binding_from_config",
    "profile_from_entity",
    "role_from_entity",
]
