"""Usage как объект модели: сколько токенов стоил турн."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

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
from hellen_ledger.psi.contracts.alpha import SessionId, TurnId
from hellen_storage.psi.contracts.alpha import IStorageEngine

from hellen_harness.psi.contracts.alpha import RoleStoreError, TokenUsage

KIND_USAGE = Kind("usage")

USAGE_AXES = (
    AxisDefinition(name="session", kind=AxisKind.TEXT),
    AxisDefinition(name="turn", kind=AxisKind.TEXT),
    AxisDefinition(name="prompt_tokens", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="completion_tokens", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="total_tokens", kind=AxisKind.MEASURABLE),
    AxisDefinition(name="at", kind=AxisKind.TEXT, sortable=True),
)

_READONLY = frozenset({Capability.READONLY})
Facets = dict[
    str,
    tuple[CategoricalValue | DateValue | MeasurableValue | ReferenceValue | TextValue, ...],
]


def _clock() -> datetime:
    return datetime.now(UTC)


class UsageRepository:
    """Записывает usage и суммирует его по сессии."""

    def __init__(self, storage: IStorageEngine, *, clock: Callable[[], datetime] = _clock) -> None:
        self._storage = storage
        self._clock = clock

    async def ensure_schema(self) -> None:
        current = await self._storage.get_schema()
        names = {axis.name for axis in current.user_axes}
        missing = [axis for axis in USAGE_AXES if axis.name not in names]
        if not missing:
            return
        schema = StorageSchema(version=current.version, axes=(*current.user_axes, *missing))
        errors = await self._storage.set_schema(schema)
        if errors:
            raise RoleStoreError(f"usage schema rejected: {[e.code.value for e in errors]}")

    async def record(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        usage: TokenUsage,
        *,
        at: datetime | None = None,
    ) -> None:
        moment = at or self._clock()
        facets: Facets = {
            "session": (TextValue(value=str(session_id)),),
            "turn": (TextValue(value=str(turn_id)),),
            "prompt_tokens": (MeasurableValue(value=float(usage.prompt_tokens)),),
            "completion_tokens": (MeasurableValue(value=float(usage.completion_tokens)),),
            "total_tokens": (MeasurableValue(value=float(usage.total_tokens)),),
            "at": (TextValue(value=moment.isoformat()),),
        }
        entity = Entity(
            id=EntityId(f"usage_{uuid4().hex}"),
            kind=KIND_USAGE,
            provenance=Provenance(actor=Actor.AGENT, source="agent", at=moment),
            capabilities=_READONLY,
            facets=facets,
        )
        errors = await self._storage.upsert(entity)
        if errors:
            raise RoleStoreError(f"usage rejected: {[e.code.value for e in errors]}")

    async def total_for_session(self, session_id: SessionId) -> int:
        result = await self._storage.query(
            Query(
                all=(
                    Filter(axis="kind", op=Operator.CONTAINS, values=("usage",)),
                    Filter(axis="session", op=Operator.ANY_OF, values=(str(session_id),)),
                )
            )
        )
        total = 0
        for entity in await self._storage.fetch_many(result.ids):
            values = entity.facets.get("total_tokens", ())
            if values and isinstance(values[0], MeasurableValue):
                total += int(values[0].value)
        return total


__all__ = ["KIND_USAGE", "USAGE_AXES", "UsageRepository"]
