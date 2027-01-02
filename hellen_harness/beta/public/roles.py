"""Роли и политики как объекты модели: схема, чтение и запись."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime

from hellen_alphabet.psi.contracts.alpha import Actor, Capability, Kind, Provenance
from hellen_axis.psi.contracts.alpha import (
    AxisDefinition,
    AxisKind,
    CategoricalValue,
    DateValue,
    Entity,
    EntityId,
    Filter,
    MeasurableValue,
    Operator,
    Query,
    ReferenceValue,
    StorageSchema,
    TextValue,
)
from hellen_storage.psi.contracts.alpha import IStorageEngine

from hellen_harness.psi.contracts.alpha import PolicySpec, RoleSpec, RoleStoreError

KIND_ROLE = Kind("role")
KIND_POLICY = Kind("policy")

ROLE_AXES = (
    AxisDefinition(name="tool", kind=AxisKind.CATEGORICAL, multi=True),
    AxisDefinition(name="model", kind=AxisKind.TEXT),
    AxisDefinition(name="max_depth", kind=AxisKind.MEASURABLE),
    AxisDefinition(
        name="interrupt",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("true", "false"),
    ),
    AxisDefinition(name="budget_turns", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="budget_tokens", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="persona", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="cwd", kind=AxisKind.TEXT),
    AxisDefinition(name="role_version", kind=AxisKind.TEXT),
    AxisDefinition(name="extends", kind=AxisKind.TEXT),
    AxisDefinition(name="role_archive_policy", kind=AxisKind.TEXT),
    AxisDefinition(name="role_archive_character_id", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="role_archive_character_ref", kind=AxisKind.TEXT),
    AxisDefinition(
        name="role_archive_allowed_archive_ids",
        kind=AxisKind.TEXT,
        multi=True,
        searchable=True,
    ),
    AxisDefinition(
        name="role_archive_allowed_kinds",
        kind=AxisKind.TEXT,
        multi=True,
        searchable=True,
    ),
    AxisDefinition(
        name="role_archive_read_mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("all", "shared_related", "kind_filter"),
    ),
    AxisDefinition(
        name="role_archive_write_mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("all", "edit_own", "append_clarification", "approval_only"),
    ),
)

POLICY_AXES = (
    AxisDefinition(name="role", kind=AxisKind.TEXT),
    AxisDefinition(
        name="actor",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("user", "agent", "plugin", "policy"),
    ),
    AxisDefinition(
        name="allow",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("allow", "deny"),
    ),
    AxisDefinition(
        name="requires_approval",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("true", "false"),
    ),
)

#: Одна схема на роли и политики; общие бюджеты объявлены один раз.
ROLE_SCHEMA = StorageSchema(
    version=1,
    axes=tuple({axis.name: axis for axis in (*ROLE_AXES, *POLICY_AXES)}.values()),
)

_EDITABLE = frozenset({Capability.EDITABLE})

Facets = dict[
    str,
    tuple[CategoricalValue | DateValue | MeasurableValue | ReferenceValue | TextValue, ...],
]


def _clock() -> datetime:
    return datetime.now(UTC)


def _measurable(entity: Entity, axis: str) -> int | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    if isinstance(value, MeasurableValue):
        return int(value.value)
    return None


def _text(entity: Entity, axis: str) -> str | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return value.value if isinstance(value, TextValue) else None


def _categorical(entity: Entity, axis: str) -> str | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return value.value if isinstance(value, CategoricalValue) else None


class RoleRepository:
    """`kind=role`/`kind=policy` поверх порта хранения модели."""

    def __init__(self, storage: IStorageEngine, *, clock: Callable[[], datetime] = _clock) -> None:
        self._storage = storage
        self._clock = clock

    async def ensure_schema(self) -> None:
        """Добавить недостающие оси, не выбрасывая уже объявленные."""
        current = await self._storage.get_schema()
        names = {axis.name for axis in current.user_axes}
        missing = [axis for axis in ROLE_SCHEMA.user_axes if axis.name not in names]
        if not missing:
            return
        schema = StorageSchema(version=current.version, axes=(*current.user_axes, *missing))
        errors = await self._storage.set_schema(schema)
        if errors:
            raise RoleStoreError(f"schema rejected: {[error.code.value for error in errors]}")

    async def put_role(self, spec: RoleSpec) -> Entity:
        """Создать/обновить роль; ревизия сохраняется."""
        now = self._clock()
        existing = await self._storage.get(EntityId(spec.id))
        if existing is not None and existing.kind != KIND_ROLE:
            raise RoleStoreError(f"id {spec.id!r} is occupied by {existing.kind}")
        facets: Facets = {
            "model": (TextValue(value=spec.model),),
            "max_depth": (MeasurableValue(value=float(spec.max_depth)),),
            "interrupt": (CategoricalValue(value="true" if spec.interrupt else "false"),),
            "role_version": (TextValue(value=spec.role_version),),
        }
        if spec.tools:
            facets["tool"] = tuple(CategoricalValue(value=tool) for tool in spec.tools)
        if spec.budget_turns is not None:
            facets["budget_turns"] = (MeasurableValue(value=float(spec.budget_turns)),)
        if spec.budget_tokens is not None:
            facets["budget_tokens"] = (MeasurableValue(value=float(spec.budget_tokens)),)
        if spec.persona:
            facets["persona"] = (TextValue(value=spec.persona),)
        if spec.cwd:
            facets["cwd"] = (TextValue(value=spec.cwd),)
        if spec.extends is not None:
            facets["extends"] = (TextValue(value=spec.extends),)
        if spec.archive_policy is not None:
            policy = spec.archive_policy
            facets["role_archive_policy"] = (
                TextValue(
                    value=json.dumps(
                        policy.to_dict(),
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                ),
            )
            if policy.character_id is not None:
                facets["role_archive_character_id"] = (TextValue(value=policy.character_id),)
            if policy.character_ref is not None:
                facets["role_archive_character_ref"] = (TextValue(value=policy.character_ref),)
            if policy.allowed_archive_ids:
                facets["role_archive_allowed_archive_ids"] = tuple(
                    TextValue(value=item) for item in policy.allowed_archive_ids
                )
            if policy.allowed_kinds:
                facets["role_archive_allowed_kinds"] = tuple(
                    TextValue(value=item) for item in policy.allowed_kinds
                )
            facets["role_archive_read_mode"] = (CategoricalValue(value=policy.read_mode.value),)
            facets["role_archive_write_mode"] = (CategoricalValue(value=policy.write_mode.value),)

        entity = Entity(
            id=EntityId(spec.id),
            kind=KIND_ROLE,
            provenance=Provenance(actor=Actor.USER, source="agent", at=now),
            capabilities=_EDITABLE,
            facets=facets,
            rev=existing.rev if existing is not None else 0,
        )
        errors = await self._storage.upsert(
            entity,
            expected_rev=existing.rev if existing is not None else None,
        )
        if errors:
            raise RoleStoreError(f"role rejected: {[error.code.value for error in errors]}")
        stored = await self._storage.get(EntityId(spec.id))
        if stored is None:  # pragma: no cover - защита от бэкенда
            raise RoleStoreError("role disappeared after write")
        return stored

    async def put_policy(self, spec: PolicySpec) -> Entity:
        """Создать/обновить политику."""
        now = self._clock()
        existing = await self._storage.get(EntityId(spec.id))
        if existing is not None and existing.kind != KIND_POLICY:
            raise RoleStoreError(f"id {spec.id!r} is occupied by {existing.kind}")
        facets: Facets = {
            "role": (TextValue(value=spec.role),),
            "actor": (CategoricalValue(value=spec.actor.value),),
            "allow": (CategoricalValue(value="allow" if spec.allow else "deny"),),
            "requires_approval": (
                CategoricalValue(value="true" if spec.requires_approval else "false"),
            ),
        }
        if spec.budget_turns is not None:
            facets["budget_turns"] = (MeasurableValue(value=float(spec.budget_turns)),)
        if spec.budget_tokens is not None:
            facets["budget_tokens"] = (MeasurableValue(value=float(spec.budget_tokens)),)

        entity = Entity(
            id=EntityId(spec.id),
            kind=KIND_POLICY,
            provenance=Provenance(actor=Actor.USER, source="agent", at=now),
            capabilities=_EDITABLE,
            facets=facets,
            rev=existing.rev if existing is not None else 0,
        )
        errors = await self._storage.upsert(
            entity,
            expected_rev=existing.rev if existing is not None else None,
        )
        if errors:
            raise RoleStoreError(f"policy rejected: {[error.code.value for error in errors]}")
        stored = await self._storage.get(EntityId(spec.id))
        if stored is None:  # pragma: no cover - защита от бэкенда
            raise RoleStoreError("policy disappeared after write")
        return stored

    async def get_role(self, role_id: str) -> Entity | None:
        entity = await self._storage.get(EntityId(role_id))
        if entity is None or entity.kind != KIND_ROLE:
            return None
        return entity

    async def get_policy(self, policy_id: str) -> Entity | None:
        entity = await self._storage.get(EntityId(policy_id))
        if entity is None or entity.kind != KIND_POLICY:
            return None
        return entity

    async def list_roles(self) -> tuple[Entity, ...]:
        result = await self._storage.query(
            Query(all=(Filter(axis="kind", op=Operator.CONTAINS, values=("role",)),))
        )
        return await self._storage.fetch_many(result.ids)

    async def policies_for(self, role_id: str, actor: Actor) -> tuple[Entity, ...]:
        role_address = f"hellen://axis/entity/{role_id}"
        result = await self._storage.query(
            Query(
                all=(
                    Filter(axis="kind", op=Operator.CONTAINS, values=("policy",)),
                    Filter(
                        axis="role",
                        op=Operator.ANY_OF,
                        values=(role_address, role_id),
                    ),
                    Filter(axis="actor", op=Operator.ANY_OF, values=(actor.value,)),
                )
            )
        )
        return await self._storage.fetch_many(result.ids)


__all__ = [
    "KIND_POLICY",
    "KIND_ROLE",
    "POLICY_AXES",
    "ROLE_AXES",
    "ROLE_SCHEMA",
    "RoleRepository",
]
