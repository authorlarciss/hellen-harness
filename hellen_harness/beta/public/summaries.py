"""Range summaries: выжимки диапазона в модели, не турны."""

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
    Filter,
    MeasurableValue,
    Operator,
    Query,
    ReferenceValue,
    StorageSchema,
    TextValue,
)
from hellen_storage.psi.contracts.alpha import IStorageEngine

from hellen_harness.psi.contracts.alpha import (
    ContextMode,
    DynOwner,
    RoleStoreError,
    SessionId,
    Snapshot,
    Summary,
    SummaryId,
    TurnId,
)

KIND_SUMMARY = Kind("summary")

SUMMARY_AXES = (
    AxisDefinition(name="session", kind=AxisKind.TEXT),
    AxisDefinition(name="turns", kind=AxisKind.TEXT, multi=True),
    AxisDefinition(name="tip", kind=AxisKind.TEXT),
    AxisDefinition(name="line_hash", kind=AxisKind.TEXT),
    AxisDefinition(
        name="context_mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("dynamic", "static"),
    ),
    AxisDefinition(name="frame_id", kind=AxisKind.TEXT),
    AxisDefinition(name="ratio", kind=AxisKind.MEASURABLE),
    AxisDefinition(
        name="orphaned",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("true", "false"),
    ),
    AxisDefinition(name="text", kind=AxisKind.TEXT),
    AxisDefinition(name="created_at", kind=AxisKind.TEXT, sortable=True),
    AxisDefinition(name="owner", kind=AxisKind.TEXT, searchable=True),
)

_READONLY = frozenset({Capability.READONLY})
Facets = dict[
    str,
    tuple[CategoricalValue | DateValue | MeasurableValue | ReferenceValue | TextValue, ...],
]


def _clock() -> datetime:
    return datetime.now(UTC)


class SummaryRepository:
    """`kind=summary`; выжимка живёт отдельно от турнов."""

    def __init__(self, storage: IStorageEngine, *, clock: Callable[[], datetime] = _clock) -> None:
        self._storage = storage
        self._clock = clock

    async def ensure_schema(self) -> None:
        current = await self._storage.get_schema()
        names = {axis.name for axis in current.user_axes}
        missing = [axis for axis in SUMMARY_AXES if axis.name not in names]
        if not missing:
            return
        schema = StorageSchema(version=current.version, axes=(*current.user_axes, *missing))
        errors = await self._storage.set_schema(schema)
        if errors:
            raise RoleStoreError(f"summary schema rejected: {[e.code.value for e in errors]}")

    async def create(self, summary: Summary) -> Summary:
        facets: Facets = {
            "session": (TextValue(value=str(summary.source_session)),),
            "turns": tuple(TextValue(value=str(turn)) for turn in summary.turns),
            "line_hash": (TextValue(value=summary.snapshot.line_hash),),
            "context_mode": (CategoricalValue(value=summary.snapshot.context_mode.value),),
            "ratio": (MeasurableValue(value=float(summary.ratio or 1.0)),),
            "orphaned": (CategoricalValue(value="true" if summary.orphaned else "false"),),
            "text": (TextValue(value=summary.text),),
            "created_at": (TextValue(value=summary.created_at.isoformat()),),
            "owner": (TextValue(value=str(summary.owner)),),
        }
        if summary.snapshot.tip is not None:
            facets["tip"] = (TextValue(value=str(summary.snapshot.tip)),)
        if summary.snapshot.frame_id is not None:
            facets["frame_id"] = (TextValue(value=summary.snapshot.frame_id),)
        entity = Entity(
            id=EntityId(str(summary.id)),
            kind=KIND_SUMMARY,
            provenance=Provenance(actor=Actor.AGENT, source="agent", at=summary.created_at),
            capabilities=_READONLY,
            facets=facets,
            rev=0,
        )
        errors = await self._storage.upsert(entity)
        if errors:
            raise RoleStoreError(f"summary rejected: {[e.code.value for e in errors]}")
        return summary

    async def list(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[Summary, ...]:
        resolved_owner = None if owner is None else DynOwner.coerce(owner)
        result = await self._storage.query(
            Query(
                all=(
                    Filter(axis="kind", op=Operator.CONTAINS, values=("summary",)),
                    Filter(axis="session", op=Operator.ANY_OF, values=(str(session_id),)),
                )
            )
        )
        entities = await self._storage.fetch_many(result.ids)
        summaries = [self._from_entity(entity) for entity in entities]
        if resolved_owner is not None:
            summaries = [summary for summary in summaries if summary.owner == resolved_owner]
        return tuple(sorted(summaries, key=lambda summary: summary.created_at))

    async def mark_orphaned(self, summary_id: SummaryId) -> None:
        entity = await self._storage.get(EntityId(str(summary_id)))
        if entity is None:
            raise KeyError(summary_id)
        facets = dict(entity.facets)
        facets["orphaned"] = (CategoricalValue(value="true"),)
        updated = Entity(
            id=entity.id,
            kind=entity.kind,
            provenance=Provenance(actor=Actor.AGENT, source="agent", at=self._clock()),
            capabilities=entity.capabilities,
            facets=facets,
            rev=entity.rev,
        )
        errors = await self._storage.upsert(updated, expected_rev=entity.rev)
        if errors:
            raise RoleStoreError(f"summary orphan rejected: {[e.code.value for e in errors]}")

    def _from_entity(self, entity: Entity) -> Summary:
        turns = entity.facets.get("turns", ())
        created = entity.facets.get("created_at", ())
        if not turns or not created or not isinstance(created[0], TextValue):
            raise RoleStoreError(f"summary {entity.id!r} is incomplete")
        mode_values = entity.facets.get("context_mode", ())
        tip_values = entity.facets.get("tip", ())
        ratio_values = entity.facets.get("ratio", ())
        owner_text = self._text(entity, "owner") or "shared"
        try:
            owner = DynOwner(owner_text)
        except ValueError as error:
            raise RoleStoreError(f"summary {entity.id!r}: invalid owner") from error
        return Summary(
            id=SummaryId(str(entity.id)),
            text=self._text(entity, "text") or "",
            turns=tuple(TurnId(value.value) for value in turns if isinstance(value, TextValue)),
            snapshot=Snapshot(
                line_hash=self._text(entity, "line_hash") or "",
                context_mode=ContextMode(
                    mode_values[0].value
                    if mode_values and isinstance(mode_values[0], CategoricalValue)
                    else "dynamic"
                ),
                tip=TurnId(tip_values[0].value)
                if tip_values and isinstance(tip_values[0], TextValue) and tip_values[0].value
                else None,
                frame_id=self._text(entity, "frame_id"),
            ),
            source_session=SessionId(self._text(entity, "session") or ""),
            created_at=datetime.fromisoformat(created[0].value),
            ratio=float(ratio_values[0].value)
            if ratio_values and isinstance(ratio_values[0], MeasurableValue)
            else None,
            orphaned=self._is_orphaned(entity),
            owner=owner,
        )

    @staticmethod
    def _is_orphaned(entity: Entity) -> bool:
        values = entity.facets.get("orphaned", ())
        if not values:
            return False
        value = values[0]
        if isinstance(value, CategoricalValue | TextValue):
            return value.value == "true"
        return False

    @staticmethod
    def _text(entity: Entity, axis: str) -> str | None:
        values = entity.facets.get(axis, ())
        return values[0].value if values and isinstance(values[0], TextValue) else None


__all__ = ["KIND_SUMMARY", "SUMMARY_AXES", "SummaryRepository"]
