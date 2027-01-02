"""Approval как объект модели: запрос, решение и потребление."""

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
from hellen_storage.psi.contracts.alpha import IStorageEngine

from hellen_harness.psi.contracts.alpha import (
    Approval,
    ApprovalRequiredError,
    ApprovalStatus,
    ContextMode,
    PolicyDeniedError,
    RoleStoreError,
)

KIND_APPROVAL = Kind("approval")

APPROVAL_AXES = (
    AxisDefinition(name="role", kind=AxisKind.TEXT),
    AxisDefinition(
        name="actor",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("user", "agent", "plugin", "policy"),
    ),
    AxisDefinition(name="cwd", kind=AxisKind.TEXT),
    AxisDefinition(
        name="status",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("pending", "approved", "denied", "consumed"),
    ),
    AxisDefinition(name="project", kind=AxisKind.TEXT),
    AxisDefinition(
        name="context_mode",
        kind=AxisKind.CATEGORICAL,
        strict=True,
        values=("dynamic", "static"),
    ),
    AxisDefinition(name="requested_at", kind=AxisKind.TEXT, sortable=True),
    AxisDefinition(name="decided_at", kind=AxisKind.TEXT),
    AxisDefinition(name="decided_by", kind=AxisKind.TEXT),
    AxisDefinition(name="reason", kind=AxisKind.TEXT),
    AxisDefinition(name="tool_name", kind=AxisKind.TEXT),
    AxisDefinition(name="tool_call_id", kind=AxisKind.TEXT),
    AxisDefinition(name="input_hash", kind=AxisKind.TEXT),
)

_EDITABLE = frozenset({Capability.EDITABLE})
Facets = dict[
    str,
    tuple[CategoricalValue | DateValue | MeasurableValue | ReferenceValue | TextValue, ...],
]


def _clock() -> datetime:
    return datetime.now(UTC)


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


def _approval_from_entity(entity: Entity) -> Approval:
    if entity.kind != KIND_APPROVAL:
        raise RoleStoreError(f"{entity.id!r} is not an approval")
    requested = _text(entity, "requested_at")
    if requested is None:
        raise RoleStoreError(f"approval {entity.id!r} lacks requested_at")
    decided = _text(entity, "decided_at")
    return Approval(
        id=str(entity.id),
        role=_text(entity, "role") or "",
        actor=Actor(_categorical(entity, "actor") or Actor.USER.value),
        cwd=_text(entity, "cwd"),
        project=_text(entity, "project"),
        context_mode=ContextMode(_categorical(entity, "context_mode") or "dynamic"),
        status=ApprovalStatus(_categorical(entity, "status") or "pending"),
        requested_at=datetime.fromisoformat(requested),
        decided_at=None if decided is None else datetime.fromisoformat(decided),
        decided_by=_text(entity, "decided_by"),
        reason=_text(entity, "reason"),
        tool_name=_text(entity, "tool_name"),
        tool_call_id=_text(entity, "tool_call_id"),
        input_hash=_text(entity, "input_hash"),
    )


class ApprovalRepository:
    """`kind=approval` поверх того же порта, что роли/политики."""

    def __init__(self, storage: IStorageEngine, *, clock: Callable[[], datetime] = _clock) -> None:
        self._storage = storage
        self._clock = clock

    async def ensure_schema(self) -> None:
        current = await self._storage.get_schema()
        names = {axis.name for axis in current.user_axes}
        missing = [axis for axis in APPROVAL_AXES if axis.name not in names]
        if not missing:
            return
        schema = StorageSchema(version=current.version, axes=(*current.user_axes, *missing))
        errors = await self._storage.set_schema(schema)
        if errors:
            raise RoleStoreError(f"approval schema rejected: {[e.code.value for e in errors]}")

    async def request(
        self,
        *,
        role: str,
        actor: Actor,
        cwd: str | None = None,
        project: str | None,
        context_mode: ContextMode,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        input_hash: str | None = None,
    ) -> Approval:
        if cwd is not None and (not isinstance(cwd, str) or not cwd.strip()):
            raise ValueError("approval cwd must be non-empty or None")
        existing = await self.find_pending(
            role=role,
            actor=actor,
            cwd=cwd,
            project=project,
            context_mode=context_mode,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            input_hash=input_hash,
        )
        if existing is not None:
            return existing
        approval = Approval(
            id=f"approval_{uuid4().hex}",
            role=role,
            actor=actor,
            cwd=cwd,
            project=project,
            context_mode=context_mode,
            status=ApprovalStatus.PENDING,
            requested_at=self._clock(),
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            input_hash=input_hash,
        )
        await self._write(approval, rev=0)
        stored = await self.get(approval.id)
        if stored is None:  # pragma: no cover - защита от бэкенда
            raise RoleStoreError("approval disappeared after write")
        return stored

    async def get(self, approval_id: str) -> Approval | None:
        entity = await self._storage.get(EntityId(approval_id))
        if entity is None or entity.kind != KIND_APPROVAL:
            return None
        return _approval_from_entity(entity)

    async def list_approvals(self) -> tuple[Approval, ...]:
        result = await self._storage.query(
            Query(all=(Filter(axis="kind", op=Operator.CONTAINS, values=("approval",)),))
        )
        entities = await self._storage.fetch_many(result.ids)
        approvals = [_approval_from_entity(entity) for entity in entities]
        return tuple(sorted(approvals, key=lambda approval: approval.requested_at))

    async def find_pending(
        self,
        *,
        role: str,
        actor: Actor,
        cwd: str | None = None,
        project: str | None,
        context_mode: ContextMode,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        input_hash: str | None = None,
    ) -> Approval | None:
        if cwd is not None and (not isinstance(cwd, str) or not cwd.strip()):
            raise ValueError("approval cwd must be non-empty or None")
        filters: list[Filter] = [
            Filter(axis="kind", op=Operator.CONTAINS, values=("approval",)),
            Filter(axis="status", op=Operator.ANY_OF, values=("pending",)),
            Filter(axis="role", op=Operator.ANY_OF, values=(role,)),
            Filter(axis="actor", op=Operator.ANY_OF, values=(actor.value,)),
        ]
        if cwd is not None:
            filters.append(Filter(axis="cwd", op=Operator.ANY_OF, values=(cwd,)))
        result = await self._storage.query(Query(all=tuple(filters)))
        for entity in await self._storage.fetch_many(result.ids):
            approval = _approval_from_entity(entity)
            if (
                approval.cwd == cwd
                and approval.project == project
                and approval.context_mode is context_mode
                and approval.role == role
                and approval.tool_name == tool_name
                and approval.tool_call_id == tool_call_id
                and approval.input_hash == input_hash
            ):
                return approval
        return None

    async def approve(self, approval_id: str, *, by: str = "user") -> Approval:
        approval = await self._require_pending(approval_id)
        decided = Approval(
            id=approval.id,
            role=approval.role,
            actor=approval.actor,
            cwd=approval.cwd,
            project=approval.project,
            context_mode=approval.context_mode,
            status=ApprovalStatus.APPROVED,
            requested_at=approval.requested_at,
            decided_at=self._clock(),
            decided_by=by,
            reason=approval.reason,
            tool_name=approval.tool_name,
            tool_call_id=approval.tool_call_id,
            input_hash=approval.input_hash,
        )
        await self._write(decided, rev=await self._rev(approval_id))
        return decided

    async def deny(self, approval_id: str, *, by: str = "user", reason: str = "") -> Approval:
        approval = await self._require_pending(approval_id)
        decided = Approval(
            id=approval.id,
            role=approval.role,
            actor=approval.actor,
            cwd=approval.cwd,
            project=approval.project,
            context_mode=approval.context_mode,
            status=ApprovalStatus.DENIED,
            requested_at=approval.requested_at,
            decided_at=self._clock(),
            decided_by=by,
            reason=reason or approval.reason,
            tool_name=approval.tool_name,
            tool_call_id=approval.tool_call_id,
            input_hash=approval.input_hash,
        )
        await self._write(decided, rev=await self._rev(approval_id))
        return decided

    async def consume(self, approval_id: str) -> Approval:
        approval = await self.get(approval_id)
        if approval is None:
            raise ApprovalRequiredError(
                f"approval {approval_id!r} not found", approval_id=approval_id
            )
        if approval.status is not ApprovalStatus.APPROVED:
            raise ApprovalRequiredError(
                f"approval {approval_id!r} is {approval.status.value}",
                approval_id=approval_id,
            )
        consumed = Approval(
            id=approval.id,
            role=approval.role,
            actor=approval.actor,
            cwd=approval.cwd,
            project=approval.project,
            context_mode=approval.context_mode,
            status=ApprovalStatus.CONSUMED,
            requested_at=approval.requested_at,
            decided_at=approval.decided_at,
            decided_by=approval.decided_by,
            reason=approval.reason,
            tool_name=approval.tool_name,
            tool_call_id=approval.tool_call_id,
            input_hash=approval.input_hash,
        )
        await self._write(consumed, rev=await self._rev(approval_id))
        return consumed

    async def _require_pending(self, approval_id: str) -> Approval:
        approval = await self.get(approval_id)
        if approval is None:
            raise ApprovalRequiredError(
                f"approval {approval_id!r} not found", approval_id=approval_id
            )
        if approval.status is not ApprovalStatus.PENDING:
            raise PolicyDeniedError(f"approval {approval_id!r} is already {approval.status.value}")
        return approval

    async def _rev(self, approval_id: str) -> int:
        entity = await self._storage.get(EntityId(approval_id))
        return 0 if entity is None else entity.rev

    async def _write(self, approval: Approval, *, rev: int) -> None:
        facets: Facets = {
            "role": (TextValue(value=approval.role),),
            "actor": (CategoricalValue(value=approval.actor.value),),
            "status": (CategoricalValue(value=approval.status.value),),
            "context_mode": (CategoricalValue(value=approval.context_mode.value),),
            "requested_at": (TextValue(value=approval.requested_at.isoformat()),),
        }
        if approval.cwd is not None:
            facets["cwd"] = (TextValue(value=approval.cwd),)
        if approval.project is not None:
            facets["project"] = (TextValue(value=approval.project),)
        if approval.decided_at is not None:
            facets["decided_at"] = (TextValue(value=approval.decided_at.isoformat()),)
        if approval.decided_by is not None:
            facets["decided_by"] = (TextValue(value=approval.decided_by),)
        if approval.reason:
            facets["reason"] = (TextValue(value=approval.reason),)
        if approval.tool_name is not None:
            facets["tool_name"] = (TextValue(value=approval.tool_name),)
        if approval.tool_call_id is not None:
            facets["tool_call_id"] = (TextValue(value=approval.tool_call_id),)
        if approval.input_hash is not None:
            facets["input_hash"] = (TextValue(value=approval.input_hash),)

        entity = Entity(
            id=EntityId(approval.id),
            kind=KIND_APPROVAL,
            provenance=Provenance(
                actor=Actor.USER,
                source="agent",
                at=approval.decided_at or approval.requested_at,
            ),
            capabilities=_EDITABLE,
            facets=facets,
            rev=rev,
        )
        errors = await self._storage.upsert(entity, expected_rev=rev if rev else None)
        if errors:
            raise RoleStoreError(f"approval rejected: {[e.code.value for e in errors]}")


__all__ = ["APPROVAL_AXES", "KIND_APPROVAL", "ApprovalRepository"]
