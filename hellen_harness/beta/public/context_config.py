"""Durable-настройки контекста: режим и сырой хвост."""

from __future__ import annotations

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
    MeasurableValue,
    ReferenceValue,
    StorageSchema,
    TextValue,
)
from hellen_ledger.psi.contracts.alpha import ContextMode, SessionId
from hellen_storage.psi.contracts.alpha import IStorageEngine

from hellen_harness.psi.contracts.alpha import ContextSettings, RoleStoreError

KIND_CONTEXT = Kind("context_config")

CONTEXT_AXES = (
    AxisDefinition(name="session", kind=AxisKind.TEXT),
    AxisDefinition(
        name="mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("dynamic", "static"),
    ),
    AxisDefinition(name="raw_tail", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="updated_at", kind=AxisKind.TEXT, sortable=True),
)

_EDITABLE = frozenset({Capability.EDITABLE})
Facets = dict[
    str,
    tuple[CategoricalValue | DateValue | MeasurableValue | ReferenceValue | TextValue, ...],
]


def _clock() -> datetime:
    return datetime.now(UTC)


def _entity_id(session_id: SessionId) -> EntityId:
    return EntityId(f"context_{session_id}")


class ContextConfigRepository:
    """Одна запись на сессию; изменение — ревизия модели."""

    def __init__(self, storage: IStorageEngine, *, clock: Callable[[], datetime] = _clock) -> None:
        self._storage = storage
        self._clock = clock

    async def ensure_schema(self) -> None:
        current = await self._storage.get_schema()
        names = {axis.name for axis in current.user_axes}
        missing = [axis for axis in CONTEXT_AXES if axis.name not in names]
        if not missing:
            return
        schema = StorageSchema(version=current.version, axes=(*current.user_axes, *missing))
        errors = await self._storage.set_schema(schema)
        if errors:
            raise RoleStoreError(f"context schema rejected: {[e.code.value for e in errors]}")

    async def get(
        self,
        session_id: SessionId,
        default_mode: ContextMode,
    ) -> ContextSettings:
        entity = await self._storage.get(_entity_id(session_id))
        if entity is None:
            return ContextSettings(mode=default_mode)
        modes = entity.facets.get("mode", ())
        tails = entity.facets.get("raw_tail", ())
        mode = (
            ContextMode(modes[0].value)
            if modes and isinstance(modes[0], CategoricalValue)
            else default_mode
        )
        tail = int(tails[0].value) if tails and isinstance(tails[0], MeasurableValue) else 6
        return ContextSettings(mode=mode, raw_tail=tail)

    async def set(self, session_id: SessionId, settings: ContextSettings) -> ContextSettings:
        existing = await self._storage.get(_entity_id(session_id))
        facets: Facets = {
            "session": (TextValue(value=str(session_id)),),
            "mode": (CategoricalValue(value=settings.mode.value),),
            "raw_tail": (MeasurableValue(value=float(settings.raw_tail)),),
            "updated_at": (TextValue(value=self._clock().isoformat()),),
        }
        entity = Entity(
            id=_entity_id(session_id),
            kind=KIND_CONTEXT,
            provenance=Provenance(actor=Actor.USER, source="agent", at=self._clock()),
            capabilities=_EDITABLE,
            facets=facets,
            rev=existing.rev if existing is not None else 0,
        )
        errors = await self._storage.upsert(
            entity,
            expected_rev=existing.rev if existing is not None else None,
        )
        if errors:
            raise RoleStoreError(f"context rejected: {[e.code.value for e in errors]}")
        return settings


__all__ = ["CONTEXT_AXES", "KIND_CONTEXT", "ContextConfigRepository"]
