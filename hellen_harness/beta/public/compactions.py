"""Durable CompactionCheckpoint repository (ADR-0011)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from hellen_alphabet.psi.contracts.alpha import Actor, Capability, Kind, Provenance
from hellen_axis.psi.contracts.alpha import (
    AxisDefinition,
    AxisKind,
    CategoricalValue,
    Entity,
    EntityId,
    FacetValue,
    Filter,
    Operator,
    Query,
    StorageSchema,
    TextValue,
)
from hellen_storage.psi.contracts.alpha import IStorageEngine

from hellen_harness.psi.contracts.alpha import (
    CompactionCheckpoint,
    CompactionId,
    CompactionStatus,
    ContextMode,
    DynOwner,
    RoleStoreError,
    SessionId,
    Snapshot,
    TurnId,
)

KIND_COMPACTION_CHECKPOINT = Kind("compaction_checkpoint")
_LEGACY_COMPACTION_KINDS = frozenset(
    {
        str(KIND_COMPACTION_CHECKPOINT),
        "hellen.session.compaction_checkpoint",
        "compaction",
    }
)

COMPACTION_CHECKPOINT_AXES = (
    AxisDefinition(name="compaction_session", kind=AxisKind.TEXT),
    AxisDefinition(name="compaction_owner", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="compaction_covers", kind=AxisKind.TEXT, multi=True),
    AxisDefinition(name="compaction_tip", kind=AxisKind.TEXT),
    AxisDefinition(name="compaction_line_hash", kind=AxisKind.TEXT),
    AxisDefinition(
        name="compaction_context_mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("dynamic", "static"),
    ),
    AxisDefinition(name="compaction_source_hash", kind=AxisKind.TEXT),
    AxisDefinition(
        name="compaction_status",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("active", "sealed", "superseded", "stale", "unknown"),
    ),
    AxisDefinition(
        name="compaction_sealed",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("true", "false"),
    ),
    AxisDefinition(name="compaction_text", kind=AxisKind.TEXT, searchable=True),
    AxisDefinition(name="compaction_supersedes", kind=AxisKind.TEXT),
    AxisDefinition(name="compaction_created_at", kind=AxisKind.TEXT, sortable=True),
    AxisDefinition(name="summary_kind", kind=AxisKind.TEXT),
)
COMPACTION_AXES = COMPACTION_CHECKPOINT_AXES

_READONLY = frozenset({Capability.READONLY})
Facets = dict[str, tuple[FacetValue, ...]]


def _clock() -> datetime:
    return datetime.now(UTC)


class CompactionCheckpointRepository:
    """Read-only sealed prefix compaction checkpoints."""

    def __init__(
        self,
        storage: IStorageEngine,
        *,
        clock: Callable[[], datetime] = _clock,
    ) -> None:
        self._storage = storage
        self._clock = clock

    async def ensure_schema(self) -> None:
        current = await self._storage.get_schema()
        names = {axis.name for axis in current.user_axes}
        missing = [axis for axis in COMPACTION_CHECKPOINT_AXES if axis.name not in names]
        if not missing:
            return
        schema = StorageSchema(version=current.version, axes=(*current.user_axes, *missing))
        errors = await self._storage.set_schema(schema)
        if errors:
            raise RoleStoreError(f"compaction schema rejected: {[e.code.value for e in errors]}")

    async def create(self, checkpoint: CompactionCheckpoint) -> CompactionCheckpoint:
        mode = checkpoint.context_mode or checkpoint.snapshot.context_mode
        facets: Facets = {
            "compaction_session": (TextValue(value=str(checkpoint.session_id)),),
            "compaction_owner": (TextValue(value=str(checkpoint.owner)),),
            "compaction_covers": tuple(TextValue(value=str(turn)) for turn in checkpoint.turn_ids),
            "compaction_line_hash": (TextValue(value=checkpoint.snapshot.line_hash),),
            "compaction_context_mode": (CategoricalValue(value=mode.value),),
            "compaction_source_hash": (TextValue(value=str(checkpoint.source_hash)),),
            "compaction_status": (CategoricalValue(value=checkpoint.status.value),),
            "compaction_sealed": (
                CategoricalValue(value="true" if checkpoint.sealed else "false"),
            ),
            "compaction_text": (TextValue(value=checkpoint.text),),
            "compaction_created_at": (TextValue(value=checkpoint.created_at.isoformat()),),
        }
        if checkpoint.tip is not None:
            facets["compaction_tip"] = (TextValue(value=str(checkpoint.tip)),)
        if checkpoint.supersedes is not None:
            facets["compaction_supersedes"] = (TextValue(value=str(checkpoint.supersedes)),)
        entity = Entity(
            id=EntityId(str(checkpoint.id)),
            kind=KIND_COMPACTION_CHECKPOINT,
            provenance=Provenance(
                actor=Actor.AGENT,
                source="compaction",
                at=checkpoint.created_at,
            ),
            capabilities=_READONLY,
            facets=facets,
            rev=0,
        )
        errors = await self._storage.upsert(entity)
        if errors:
            raise RoleStoreError(f"compaction rejected: {[e.code.value for e in errors]}")
        return checkpoint

    async def list(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[CompactionCheckpoint, ...]:
        resolved_owner = None if owner is None else DynOwner.coerce(owner)
        entity_ids: set[EntityId] = set()
        for kind_value in (
            "compaction_checkpoint",
            "summary",
            "hellen.session.summary",
        ):
            result = await self._storage.query(
                Query(
                    all=(
                        Filter(
                            axis="kind",
                            op=Operator.CONTAINS,
                            values=(kind_value,),
                        ),
                    )
                )
            )
            entity_ids.update(result.ids)
        entities = await self._storage.fetch_many(tuple(entity_ids))
        checkpoints: list[CompactionCheckpoint] = []
        for entity in entities:
            if not self._is_compaction_entity(entity):
                continue
            try:
                checkpoint = self._from_entity(entity)
            except RoleStoreError:
                continue
            if checkpoint.session_id != session_id:
                continue
            if resolved_owner is not None and checkpoint.owner != resolved_owner:
                continue
            checkpoints.append(checkpoint)
        return tuple(sorted(checkpoints, key=lambda item: (item.created_at, str(item.id))))

    async def get(
        self,
        checkpoint_id: CompactionId | SessionId,
        maybe_checkpoint_id: CompactionId | None = None,
        *,
        session_id: SessionId | None = None,
        owner: DynOwner | str | None = None,
    ) -> CompactionCheckpoint | None:
        if maybe_checkpoint_id is not None:
            resolved_checkpoint = CompactionId(str(maybe_checkpoint_id))
            resolved_session: SessionId | None = SessionId(str(checkpoint_id))
        else:
            resolved_checkpoint = CompactionId(str(checkpoint_id))
            resolved_session = session_id
        entity = await self._storage.get(EntityId(str(resolved_checkpoint)))
        if entity is None:
            return None
        if not self._is_compaction_entity(entity):
            return None
        checkpoint = self._from_entity(entity)
        if resolved_session is not None and checkpoint.session_id != resolved_session:
            return None
        if owner is not None and checkpoint.owner != DynOwner.coerce(owner):
            return None
        return checkpoint

    def _from_entity(self, entity: Entity) -> CompactionCheckpoint:
        turns_values = self._values(entity, "compaction_covers", "turns")
        created_values = self._values(entity, "compaction_created_at", "created_at")
        if not turns_values or not created_values:
            raise RoleStoreError(f"compaction {entity.id!r} is incomplete")
        if not isinstance(created_values[0], TextValue):
            raise RoleStoreError(f"compaction {entity.id!r} is incomplete")
        session_text = self._text(entity, "compaction_session", "session")
        text = self._text(entity, "compaction_text", "text")
        line_hash = self._text(
            entity,
            "compaction_line_hash",
            "line_hash",
        )
        if session_text is None or text is None or line_hash is None:
            raise RoleStoreError(f"compaction {entity.id!r} is incomplete")
        owner_text = self._text(entity, "compaction_owner", "owner") or "shared"
        try:
            owner = DynOwner(owner_text)
        except ValueError as error:
            raise RoleStoreError(f"compaction {entity.id!r}: invalid owner") from error
        status_text = (
            self._text(entity, "compaction_status", "status") or CompactionStatus.ACTIVE.value
        )
        try:
            status = CompactionStatus(status_text)
        except ValueError as error:
            raise RoleStoreError(f"compaction {entity.id!r}: invalid status") from error
        mode_text = (
            self._text(entity, "compaction_context_mode", "context_mode")
            or ContextMode.DYNAMIC.value
        )
        try:
            mode = ContextMode(mode_text)
        except ValueError as error:
            raise RoleStoreError(f"compaction {entity.id!r}: invalid context_mode") from error
        turns = tuple(
            TurnId(value.value)
            for value in turns_values
            if isinstance(value, TextValue) and value.value
        )
        if len(turns) != len(turns_values):
            raise RoleStoreError(f"compaction {entity.id!r}: invalid turns")
        tip_values = self._values(entity, "compaction_tip", "tip")
        tip: TurnId | None = None
        if tip_values:
            if not isinstance(tip_values[0], TextValue) or not tip_values[0].value:
                raise RoleStoreError(f"compaction {entity.id!r}: invalid tip")
            tip = TurnId(tip_values[0].value)
        source_hash = self._text(entity, "compaction_source_hash", "source_hash") or line_hash
        supersedes_text = self._text(
            entity,
            "compaction_supersedes",
            "supersedes",
            "compaction_previous",
        )
        sealed_text = self._text(entity, "compaction_sealed", "sealed") or "true"
        if sealed_text not in {"true", "false"}:
            raise RoleStoreError(f"compaction {entity.id!r}: invalid sealed value")
        try:
            created_at = datetime.fromisoformat(created_values[0].value)
        except ValueError as error:
            raise RoleStoreError(f"compaction {entity.id!r}: invalid created_at") from error
        return CompactionCheckpoint(
            id=CompactionId(str(entity.id)),
            session_id=SessionId(session_text),
            owner=owner,
            turn_ids=turns,
            snapshot=Snapshot(
                line_hash=line_hash,
                context_mode=mode,
                tip=tip,
            ),
            tip=tip,
            context_mode=mode,
            text=text,
            source_hash=source_hash,
            status=status,
            supersedes=(CompactionId(supersedes_text) if supersedes_text is not None else None),
            created_at=created_at,
            sealed=sealed_text == "true",
        )

    @staticmethod
    def _is_compaction_entity(entity: Entity) -> bool:
        kind = str(entity.kind)
        if kind in _LEGACY_COMPACTION_KINDS:
            return True
        if kind not in {"summary", "hellen.session.summary"}:
            return False
        for axis in ("summary_kind", "compaction_kind"):
            for value in entity.facets.get(axis, ()):
                if isinstance(value, TextValue | CategoricalValue) and value.value == "compaction":
                    return True
        return False

    @staticmethod
    def _values(entity: Entity, *axes: str) -> tuple[FacetValue, ...]:
        for axis in axes:
            values = entity.facets.get(axis)
            if values:
                return values
        return ()

    @classmethod
    def _text(cls, entity: Entity, *axes: str) -> str | None:
        values = cls._values(entity, *axes)
        if not values:
            return None
        value = values[0]
        if isinstance(value, TextValue | CategoricalValue):
            return value.value
        return None


__all__ = [
    "COMPACTION_AXES",
    "COMPACTION_CHECKPOINT_AXES",
    "KIND_COMPACTION_CHECKPOINT",
    "CompactionCheckpointRepository",
]
