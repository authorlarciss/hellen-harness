"""Курсор текущей линии сессии."""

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
from hellen_ledger.psi.contracts.alpha import SessionId, TurnId
from hellen_storage.psi.contracts.alpha import IStorageEngine

from hellen_harness.psi.contracts.alpha import RoleStoreError

KIND_LINE = Kind("line_state")

LINE_AXES = (
    AxisDefinition(name="session", kind=AxisKind.TEXT),
    AxisDefinition(name="tip", kind=AxisKind.TEXT),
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
    return EntityId(f"line_{session_id}")


class LineStateRepository:
    """Один курсор на сессию; изменение — ревизия модели."""

    def __init__(self, storage: IStorageEngine, *, clock: Callable[[], datetime] = _clock) -> None:
        self._storage = storage
        self._clock = clock

    async def ensure_schema(self) -> None:
        current = await self._storage.get_schema()
        names = {axis.name for axis in current.user_axes}
        missing = [axis for axis in LINE_AXES if axis.name not in names]
        if not missing:
            return
        schema = StorageSchema(version=current.version, axes=(*current.user_axes, *missing))
        errors = await self._storage.set_schema(schema)
        if errors:
            raise RoleStoreError(f"line schema rejected: {[e.code.value for e in errors]}")

    async def get(self, session_id: SessionId) -> TurnId | None:
        entity = await self._storage.get(_entity_id(session_id))
        if entity is None:
            return None
        values = entity.facets.get("tip", ())
        if not values or not isinstance(values[0], TextValue):
            return None
        return TurnId(values[0].value)

    async def set(self, session_id: SessionId, tip: TurnId) -> None:
        existing = await self._storage.get(_entity_id(session_id))
        facets: Facets = {
            "session": (TextValue(value=str(session_id)),),
            "tip": (TextValue(value=str(tip)),),
            "updated_at": (TextValue(value=self._clock().isoformat()),),
        }
        entity = Entity(
            id=_entity_id(session_id),
            kind=KIND_LINE,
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
            raise RoleStoreError(f"line state rejected: {[e.code.value for e in errors]}")


__all__ = ["KIND_LINE", "LINE_AXES", "LineStateRepository"]
