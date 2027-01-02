"""AgentStore: чекпоинты агентов в archive.type: session (kind hellen.session.agent)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from hellen_agora.psi.contracts.alpha import ArchiveActor, ArchiveScope, CommandContext
from hellen_agora.psi.contracts.beta import ArchiveEngine
from hellen_alphabet.psi.contracts.alpha import Actor, Capability, Kind, Provenance
from hellen_axis.psi.contracts.alpha import (
    CategoricalValue,
    DateValue,
    Entity,
    EntityId,
    FacetValue,
    MeasurableValue,
    ReferenceValue,
    TextValue,
)

from hellen_harness.psi.contracts.alpha import (
    AgentKind,
    AgentRecordData,
    AgentResult,
    AgentStatus,
    ReviewFinding,
    ReviewReport,
    SessionId,
    SessionProfile,
    TokenUsage,
)

AGENT_KIND = Kind("hellen.session.agent")
_EDITABLE = frozenset({Capability.EDITABLE})
_CONTEXT = CommandContext(
    actor=ArchiveActor.USER,
    scopes=frozenset(
        {
            ArchiveScope.READ,
            ArchiveScope.WRITE,
            ArchiveScope.APPEND,
            ArchiveScope.DELETE,
        }
    ),
)


class AgentStoreError(RuntimeError):
    """Ошибка сериализации/записи agent checkpoint."""


def _clock() -> datetime:
    return datetime.now(UTC)


def _ms(value: datetime) -> int:
    return int(value.timestamp() * 1000)


def _dt(value: int) -> datetime:
    return datetime.fromtimestamp(value / 1000, tz=UTC)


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


def _date(entity: Entity, axis: str) -> datetime | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return _dt(value.value) if isinstance(value, DateValue) else None


def _number(entity: Entity, axis: str) -> float | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return float(value.value) if isinstance(value, MeasurableValue) else None


def _reference(entity: Entity, axis: str) -> str | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return str(value.target) if isinstance(value, ReferenceValue) else None


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _profile_data(profile: SessionProfile | None) -> dict[str, Any] | None:
    if profile is None:
        return None
    return {
        "tools": list(profile.tools),
        "capabilities": list(profile.capabilities),
        "context_limit": profile.context_limit,
        "architecture": profile.architecture,
        "workspace_scope": profile.workspace_scope,
        "max_depth": profile.max_depth,
    }


def _usage_data(usage: TokenUsage | None) -> dict[str, int] | None:
    if usage is None:
        return None
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def _result_data(result: AgentResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "agent_id": result.agent_id,
        "session_id": str(result.session_id),
        "status": result.status.value,
        "text": result.text,
        "usage": _usage_data(result.usage),
        "error": result.error,
    }


def _report_data(report: ReviewReport | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "agent_id": report.agent_id,
        "session_id": str(report.session_id),
        "status": report.status.value,
        "text": report.text,
        "findings": [
            {"message": item.message, "severity": item.severity, "location": item.location}
            for item in report.findings
        ],
    }


def _agent_entity_id(agent_id: str) -> EntityId:
    return EntityId(f"agent_{agent_id}")


def _entity_for_agent(
    record: AgentRecordData,
    *,
    created_at: datetime,
    updated_at: datetime,
) -> Entity:
    facets: dict[str, tuple[FacetValue, ...]] = {
        "hellen.session.agent_id": (TextValue(value=record.agent_id),),
        "hellen.session.agent_session": (ReferenceValue(target=EntityId(str(record.session_id))),),
        "hellen.session.agent_parent": (
            ReferenceValue(target=EntityId(str(record.parent_session_id))),
        ),
        "hellen.session.agent_role": (TextValue(value=record.role_id),),
        "hellen.session.agent_mode": (CategoricalValue(value=record.kind.value),),
        "hellen.session.agent_status": (CategoricalValue(value=record.status.value),),
        "hellen.session.agent_inbox": (TextValue(value=_json(list(record.inbox))),),
        "hellen.session.agent_created_at": (DateValue(value=_ms(created_at)),),
        "hellen.session.agent_updated_at": (DateValue(value=_ms(updated_at)),),
    }
    if record.cwd is not None:
        facets["hellen.session.agent_cwd"] = (TextValue(value=record.cwd),)
    if record.project:
        facets["hellen.session.agent_project"] = (TextValue(value=record.project),)
    if record.profile is not None:
        facets["hellen.session.agent_profile"] = (
            TextValue(value=_json(_profile_data(record.profile))),
        )
    if record.result is not None:
        facets["hellen.session.agent_result"] = (
            TextValue(value=_json(_result_data(record.result))),
        )
    if record.report is not None:
        facets["hellen.session.agent_report"] = (
            TextValue(value=_json(_report_data(record.report))),
        )
    if record.timeout_sec is not None:
        facets["hellen.session.agent_timeout_sec"] = (
            MeasurableValue(value=float(record.timeout_sec)),
        )
    return Entity(
        id=_agent_entity_id(record.agent_id),
        kind=AGENT_KIND,
        provenance=Provenance(actor=Actor.USER, source="harness", at=updated_at),
        capabilities=_EDITABLE,
        facets=facets,
    )


def _agent_from_entity(entity: Entity) -> AgentRecordData:
    if entity.kind != AGENT_KIND or entity.deleted_at is not None:
        raise AgentStoreError(f"{entity.id!r} is not an agent checkpoint")
    agent_id = _text(entity, "hellen.session.agent_id") or str(entity.id)
    session = _reference(entity, "hellen.session.agent_session")
    parent = _reference(entity, "hellen.session.agent_parent")
    role = _text(entity, "hellen.session.agent_role")
    mode = _categorical(entity, "hellen.session.agent_mode")
    status = _categorical(entity, "hellen.session.agent_status")
    cwd = _text(entity, "hellen.session.agent_cwd")
    created = _date(entity, "hellen.session.agent_created_at")
    updated = _date(entity, "hellen.session.agent_updated_at")
    if (
        session is None
        or parent is None
        or role is None
        or mode is None
        or status is None
        or created is None
        or updated is None
    ):
        raise AgentStoreError(f"agent {entity.id!r}: missing required axes")

    def raw_json(axis: str) -> Any:
        text = _text(entity, axis)
        if text is None:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            raise AgentStoreError(f"agent {entity.id!r}: invalid JSON in {axis}") from error

    profile_raw = raw_json("hellen.session.agent_profile")
    profile = None if profile_raw is None else SessionProfile(**profile_raw)
    result_raw = raw_json("hellen.session.agent_result")
    result = None
    if result_raw is not None:
        result = AgentResult(
            agent_id=str(result_raw["agent_id"]),
            session_id=SessionId(str(result_raw["session_id"])),
            status=AgentStatus(str(result_raw["status"])),
            text=str(result_raw.get("text", "")),
            usage=(
                None
                if result_raw.get("usage") is None
                else TokenUsage(
                    prompt_tokens=int(result_raw["usage"]["prompt_tokens"]),
                    completion_tokens=int(result_raw["usage"]["completion_tokens"]),
                    total_tokens=int(result_raw["usage"]["total_tokens"]),
                )
            ),
            error=None if result_raw.get("error") is None else str(result_raw["error"]),
        )
    report_raw = raw_json("hellen.session.agent_report")
    report = None
    if report_raw is not None:
        report = ReviewReport(
            agent_id=str(report_raw["agent_id"]),
            session_id=SessionId(str(report_raw["session_id"])),
            status=AgentStatus(str(report_raw["status"])),
            text=str(report_raw.get("text", "")),
            findings=tuple(
                ReviewFinding(
                    message=str(item["message"]),
                    severity=str(item.get("severity", "info")),
                    location=str(item.get("location", "")),
                )
                for item in report_raw.get("findings", [])
            ),
        )
    inbox_raw = raw_json("hellen.session.agent_inbox") or []
    if not isinstance(inbox_raw, list) or any(not isinstance(item, dict) for item in inbox_raw):
        raise AgentStoreError(f"agent {entity.id!r}: inbox must be a list of objects")
    timeout = _number(entity, "hellen.session.agent_timeout_sec")
    return AgentRecordData(
        agent_id=agent_id,
        session_id=SessionId(session),
        parent_session_id=SessionId(parent),
        role_id=role,
        kind=AgentKind(mode),
        profile=profile,
        project=_text(entity, "hellen.session.agent_project"),
        cwd=cwd,
        timeout_sec=timeout,
        status=AgentStatus(status),
        result=result,
        report=report,
        inbox=tuple(item for item in inbox_raw if isinstance(item, dict)),
        created_at=created,
        updated_at=updated,
    )


class AgentStore:
    """Checkpoint-хранилище агентов поверх ArchiveEngine."""

    def __init__(self, engine: ArchiveEngine, *, clock: Callable[[], datetime] = _clock) -> None:
        self._engine = engine
        self._clock = clock

    async def ensure_schema(self) -> tuple[str, ...]:
        return tuple(await self._engine.sync_manifests())

    async def save_agent(self, record: AgentRecordData) -> AgentRecordData:
        await self.ensure_schema()
        existing = await self._engine.get(_agent_entity_id(record.agent_id))
        existing_data = None
        if existing is not None:
            if existing.kind != AGENT_KIND or existing.deleted_at is not None:
                raise AgentStoreError(f"id {record.agent_id!r} is occupied by {existing.kind}")
            existing_data = _agent_from_entity(existing)
        created_at = (
            existing_data.created_at
            if existing_data is not None and existing_data.created_at is not None
            else record.created_at or self._clock()
        )
        updated_at = self._clock()
        entity = _entity_for_agent(record, created_at=created_at, updated_at=updated_at)
        errors = await self._engine.put(
            entity,
            _CONTEXT,
            expected_rev=existing.rev if existing is not None else None,
        )
        if errors:
            codes = ", ".join(str(error.code) for error in errors)
            raise AgentStoreError(f"agent rejected: {codes}")
        return AgentRecordData(
            agent_id=record.agent_id,
            session_id=record.session_id,
            parent_session_id=record.parent_session_id,
            role_id=record.role_id,
            kind=record.kind,
            profile=record.profile,
            project=record.project,
            cwd=record.cwd,
            timeout_sec=record.timeout_sec,
            status=record.status,
            result=record.result,
            report=record.report,
            inbox=record.inbox,
            created_at=created_at,
            updated_at=updated_at,
        )

    async def get_agent(self, agent_id: str) -> AgentRecordData | None:
        await self.ensure_schema()
        entity = await self._engine.get(_agent_entity_id(agent_id))
        if entity is None or entity.kind != AGENT_KIND or entity.deleted_at is not None:
            return None
        return _agent_from_entity(entity)

    async def list_agents(
        self,
        *,
        parent_session_id: SessionId | None = None,
        project: str | None = None,
    ) -> tuple[AgentRecordData, ...]:
        await self.ensure_schema()
        records: list[AgentRecordData] = []
        for entity in await self._engine.list():
            if entity.kind != AGENT_KIND or entity.deleted_at is not None:
                continue
            try:
                record = _agent_from_entity(entity)
            except AgentStoreError:
                continue
            if parent_session_id is not None and record.parent_session_id != parent_session_id:
                continue
            if project is not None and record.project != project:
                continue
            records.append(record)
        records.sort(
            key=lambda item: (
                item.created_at or datetime.min.replace(tzinfo=UTC),
                item.agent_id,
            )
        )
        return tuple(records)

    # Удобные алиасы для runtime/тестов.
    save = save_agent
    upsert = save_agent
    get = get_agent
    list = list_agents
    load_all = list_agents


__all__ = ["AGENT_KIND", "AgentStore", "AgentStoreError"]
