"""ArchiveEngine-backed SessionStore (узкий срез, без замены SessionService)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from hellen_agora.psi.contracts.alpha import (
    ArchiveActor,
    ArchiveScope,
    CommandContext,
)
from hellen_agora.psi.contracts.beta import ArchiveEngine
from hellen_alphabet.psi.contracts.alpha import Actor, Capability, Kind, Provenance
from hellen_axis.psi.contracts.alpha import (
    CategoricalValue,
    DateValue,
    DomainError,
    Entity,
    EntityId,
    FacetValue,
    MeasurableValue,
    ReferenceValue,
    TextValue,
)
from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.psi.contracts.alpha import (
    Budget,
    ContextMode,
    DescriptionSource,
    DynAuthor,
    DynId,
    DynStatus,
    DynTurn,
    FinishReason,
    Session,
    SessionId,
    SessionProfile,
    ToolCall,
    ToolResult,
    ToolResultStatus,
    ToolStep,
    Turn,
    TurnAuthor,
    TurnId,
    TurnStatus,
)

SESSION_KIND = Kind("hellen.agent.session")
TURN_KIND = Kind("hellen.agent.turn")
SUMMARY_KIND = Kind("hellen.agent.summary")
STEP_KIND = Kind("hellen.agent.step")
_SESSION = "hellen.agent.session"
_TURN = "hellen.agent.turn"
_EDITABLE = frozenset({Capability.EDITABLE})
_USER_CONTEXT = CommandContext(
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
_AGENT_CONTEXT = CommandContext(
    actor=ArchiveActor.AGENT,
    scopes=frozenset({ArchiveScope.READ, ArchiveScope.APPEND}),
)
_AGENT_WRITE_CONTEXT = CommandContext(
    actor=ArchiveActor.AGENT,
    scopes=frozenset({ArchiveScope.READ, ArchiveScope.WRITE, ArchiveScope.APPEND}),
)


class ArchiveSessionStoreError(RuntimeError):
    """Ошибка archive-backed session store."""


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


def _number(entity: Entity, axis: str) -> int | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return int(value.value) if isinstance(value, MeasurableValue) else None


def _date(entity: Entity, axis: str) -> datetime | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return _dt(value.value) if isinstance(value, DateValue) else None


def _reference(entity: Entity, axis: str) -> str | None:
    values = entity.facets.get(axis, ())
    if not values:
        return None
    value = values[0]
    return str(value.target) if isinstance(value, ReferenceValue) else None


def _facets(entity: Entity) -> dict[str, tuple[FacetValue, ...]]:
    return entity.facets


class ArchiveSessionStore:
    """Session/Turn поверх ArchiveEngine + hellen-storage.

    Не заменяет SessionService: это отдельный адаптер для
    постепенной миграции harness на canonical `hellen.agent.*` axes.
    """

    def __init__(self, engine: ArchiveEngine, *, clock: Callable[[], datetime] = _clock) -> None:
        self._engine = engine
        self._clock = clock

    async def ensure_schema(self) -> tuple[str, ...]:
        """Sync manifest axes/policies into storage schema."""
        return tuple(await self._engine.sync_manifests())

    async def create_session(self, session: Session) -> Session:
        entity = self._session_entity(session)
        errors = await self._engine.put(entity, _USER_CONTEXT, expected_rev=0)
        _raise_errors(errors, "session")
        stored = await self._engine.get(entity.id)
        if stored is None or stored.kind != SESSION_KIND:
            raise ArchiveSessionStoreError("session disappeared after write")
        return self._session_from_entity(stored)

    async def get_session(self, session_id: SessionId) -> Session | None:
        entity = await self._engine.get(EntityId(str(session_id)))
        if entity is None or entity.kind != SESSION_KIND or entity.deleted_at is not None:
            return None
        return self._session_from_entity(entity)

    async def list_sessions(self) -> tuple[Session, ...]:
        entities = await self._engine.list()
        sessions = [
            (entity.provenance.at, str(entity.id), self._session_from_entity(entity))
            for entity in entities
            if entity.kind == SESSION_KIND and entity.deleted_at is None
        ]
        sessions.sort(key=lambda item: (item[0], item[1]))
        return tuple(item[2] for item in sessions)

    async def append_turn(self, turn: Turn) -> Turn:
        existing = await self.history(turn.session_id)
        entity = self._turn_entity(turn, seq=len(existing) + 1)
        errors = await self._engine.append(entity, _AGENT_CONTEXT)
        _raise_errors(errors, "turn")
        stored = await self._engine.get(entity.id)
        if stored is None or stored.kind != TURN_KIND:
            raise ArchiveSessionStoreError("turn disappeared after write")
        return self._turn_from_entity(stored)

    async def history(self, session_id: SessionId) -> tuple[Turn, ...]:
        entities = await self._engine.list()
        indexed: list[tuple[int, Turn]] = []
        for entity in entities:
            if entity.kind != TURN_KIND:
                continue
            if _reference(entity, "hellen.agent.turn_session") != str(session_id):
                continue
            indexed.append(
                (_number(entity, "hellen.agent.turn_seq") or 0, self._turn_from_entity(entity))
            )
        indexed.sort(key=lambda item: (item[0], item[1].created_at, str(item[1].id)))
        return tuple(turn for _, turn in indexed)

    async def append_dyn(self, dyn: DynTurn) -> DynTurn:
        """Записать DynTurn как summary-kind объект в archive storage."""
        entity = self._dyn_entity(dyn)
        errors = await self._engine.put(entity, _AGENT_WRITE_CONTEXT, expected_rev=0)
        _raise_errors(errors, "dyn")
        stored = await self._engine.get(entity.id)
        if stored is None or stored.kind != SUMMARY_KIND:
            raise ArchiveSessionStoreError("dyn disappeared after write")
        return self._dyn_from_entity(stored)

    async def list_dyn(self, session_id: SessionId) -> tuple[DynTurn, ...]:
        entities = await self._engine.list()
        dyns = [
            self._dyn_from_entity(entity)
            for entity in entities
            if entity.kind == SUMMARY_KIND
            and _categorical(entity, "hellen.agent.summary_kind") == "dyn"
            and _reference(entity, "hellen.agent.summary_session") == str(session_id)
        ]
        dyns.sort(key=lambda item: (item.created_at, str(item.id)))
        return tuple(dyns)

    async def append_steps(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        steps: Sequence[ToolStep],
        *,
        created_at: datetime | None = None,
    ) -> tuple[ToolStep, ...]:
        """Привязать ToolStep-ы к session/turn как kind=hellen.agent.step."""
        items = tuple(steps)
        if not items:
            return ()
        now = created_at or self._clock()
        existing = await self._step_entities(session_id)
        next_index = (
            max(
                (_number(entity, "hellen.agent.step_index") or 0 for entity in existing),
                default=0,
            )
            + 1
        )
        for offset, step in enumerate(items):
            entity = self._step_entity(
                session_id,
                turn_id,
                step,
                index=next_index + offset,
                created_at=now,
            )
            errors = await self._engine.append(entity, _AGENT_CONTEXT)
            _raise_errors(errors, "step")
        return items

    async def list_steps(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[ToolStep, ...]:
        entities = await self._step_entities(session_id)
        if turn_id is not None:
            entities = [
                entity
                for entity in entities
                if _reference(entity, "hellen.agent.step_turn") == str(turn_id)
            ]
        indexed = [
            (
                _number(entity, "hellen.agent.step_index") or 0,
                entity.provenance.at,
                str(entity.id),
                self._step_from_entity(entity),
            )
            for entity in entities
        ]
        indexed.sort(key=lambda item: (item[0], item[1], item[2]))
        return tuple(item[3] for item in indexed)

    async def _step_entities(self, session_id: SessionId) -> list[Entity]:
        return [
            entity
            for entity in await self._engine.list()
            if entity.kind == STEP_KIND
            and _reference(entity, "hellen.agent.step_session") == str(session_id)
        ]

    def _step_entity(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        step: ToolStep,
        *,
        index: int,
        created_at: datetime,
    ) -> Entity:
        call = step.tool_call
        result = step.tool_result
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.agent.step_session": (ReferenceValue(target=EntityId(str(session_id))),),
            "hellen.agent.step_turn": (ReferenceValue(target=EntityId(str(turn_id))),),
            "hellen.agent.step_index": (MeasurableValue(value=float(index)),),
            "hellen.agent.step_iteration": (MeasurableValue(value=float(step.iteration)),),
            "hellen.agent.step_kind": (CategoricalValue(value="tool_call"),),
            "hellen.agent.step_call_id": (TextValue(value=call.id),),
            "hellen.agent.step_tool": (TextValue(value=call.name),),
            "hellen.agent.step_input": (TextValue(value=_json(call.arguments)),),
            "hellen.agent.step_ok": (CategoricalValue(value="true" if result.ok else "false"),),
            "hellen.agent.step_output": (TextValue(value=_json(result.output)),),
            "hellen.agent.step_created_at": (DateValue(value=_ms(created_at)),),
        }
        if result.call_id:
            facets["hellen.agent.step_result_call_id"] = (TextValue(value=result.call_id),)
        if result.name:
            facets["hellen.agent.step_result_name"] = (TextValue(value=result.name),)
        if result.error:
            facets["hellen.agent.step_error"] = (TextValue(value=result.error),)
        if step.model_text.strip():
            facets["hellen.agent.step_model_text"] = (TextValue(value=step.model_text),)
        facets["hellen.agent.step_description_source"] = (
            CategoricalValue(value=step.description_source.value),
        )
        facets["hellen.agent.step_status"] = (CategoricalValue(value=result.status.value),)
        if result.error_code is not None:
            facets["hellen.agent.step_error_code"] = (TextValue(value=result.error_code),)
        if step.description is not None:
            facets["hellen.agent.step_description"] = (TextValue(value=step.description),)
        return Entity(
            id=EntityId(f"step_{uuid4().hex}"),
            kind=STEP_KIND,
            provenance=Provenance(actor=Actor.AGENT, source="harness", at=created_at),
            capabilities=_EDITABLE,
            facets=facets,
        )

    def _step_from_entity(self, entity: Entity) -> ToolStep:
        call_id = _text(entity, "hellen.agent.step_call_id")
        tool = _text(entity, "hellen.agent.step_tool")
        input_text = _text(entity, "hellen.agent.step_input")
        output_text = _text(entity, "hellen.agent.step_output")
        created_at = _date(entity, "hellen.agent.step_created_at")
        if (
            call_id is None
            or tool is None
            or input_text is None
            or output_text is None
            or created_at is None
        ):
            raise ArchiveSessionStoreError(f"step {entity.id!r}: missing required axes")
        try:
            arguments = json.loads(input_text)
            output = json.loads(output_text)
        except json.JSONDecodeError as error:
            raise ArchiveSessionStoreError(f"step {entity.id!r}: invalid JSON payload") from error
        if not isinstance(arguments, dict):
            raise ArchiveSessionStoreError(f"step {entity.id!r}: input must be object")
        ok = (_categorical(entity, "hellen.agent.step_ok") or "false") == "true"
        status_text = _categorical(entity, "hellen.agent.step_status") or "ok"
        try:
            result_status = ToolResultStatus(status_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"step {entity.id!r}: invalid status") from error
        result = ToolResult(
            call_id=_text(entity, "hellen.agent.step_result_call_id") or call_id,
            name=_text(entity, "hellen.agent.step_result_name") or tool,
            ok=ok,
            output=output,
            error=_text(entity, "hellen.agent.step_error"),
            status=result_status,
            error_code=_text(entity, "hellen.agent.step_error_code"),
        )
        description = _text(entity, "hellen.agent.step_description")
        source_text = _categorical(entity, "hellen.agent.step_description_source") or "none"
        try:
            description_source = DescriptionSource(source_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(
                f"step {entity.id!r}: invalid description_source"
            ) from error
        call_description = description if description_source is DescriptionSource.AGENT else None
        return ToolStep(
            iteration=_number(entity, "hellen.agent.step_iteration") or 1,
            tool_call=ToolCall(
                id=call_id,
                name=tool,
                arguments=arguments,
                description=call_description,
            ),
            tool_result=result,
            model_text=_text(entity, "hellen.agent.step_model_text") or "",
            description=description,
            description_source=description_source,
        )

    def _session_entity(self, session: Session) -> Entity:
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.agent.session_role": (TextValue(value=session.role),),
            "hellen.agent.session_cwd": (TextValue(value=session.cwd),),
            "hellen.agent.session_context_mode": (
                CategoricalValue(value=session.context_mode.value),
            ),
            "hellen.agent.session_created_at": (DateValue(value=_ms(session.created_at)),),
            "hellen.agent.session_updated_at": (DateValue(value=_ms(self._clock())),),
        }
        if session.project:
            facets["hellen.agent.session_project"] = (TextValue(value=session.project),)
        if session.parent_session is not None:
            facets["hellen.agent.session_parent"] = (
                ReferenceValue(target=EntityId(str(session.parent_session))),
            )
        if session.role_rev is not None:
            facets["hellen.agent.session_role_rev"] = (
                MeasurableValue(value=float(session.role_rev)),
            )
        if session.profile is not None:
            facets["hellen.agent.session_profile"] = (
                TextValue(value=_json(_profile_data(session.profile))),
            )
        if session.budget is not None:
            for axis, value in (
                ("hellen.agent.session_budget_turns", session.budget.turns),
                ("hellen.agent.session_budget_tokens_in", session.budget.tokens_in),
                ("hellen.agent.session_budget_minutes", session.budget.minutes),
            ):
                if value is not None:
                    facets[axis] = (MeasurableValue(value=float(value)),)
        return Entity(
            id=EntityId(str(session.id)),
            kind=SESSION_KIND,
            provenance=Provenance(actor=Actor.USER, source="harness", at=session.created_at),
            capabilities=_EDITABLE,
            facets=facets,
        )

    def _session_from_entity(self, entity: Entity) -> Session:
        role = _text(entity, "hellen.agent.session_role")
        cwd = _text(entity, "hellen.agent.session_cwd")
        created_at = _date(entity, "hellen.agent.session_created_at")
        if role is None or cwd is None or created_at is None:
            raise ArchiveSessionStoreError(f"session {entity.id!r}: missing required axes")
        mode = (
            _categorical(entity, "hellen.agent.session_context_mode") or ContextMode.DYNAMIC.value
        )
        budget_values = {
            "turns": _number(entity, "hellen.agent.session_budget_turns"),
            "tokens_in": _number(entity, "hellen.agent.session_budget_tokens_in"),
            "minutes": _number(entity, "hellen.agent.session_budget_minutes"),
        }
        budget = (
            Budget(**budget_values)
            if any(value is not None for value in budget_values.values())
            else None
        )
        parent_text = _reference(entity, "hellen.agent.session_parent")
        return Session(
            id=SessionId(str(entity.id)),
            role=role,
            cwd=cwd,
            project=_text(entity, "hellen.agent.session_project"),
            context_mode=ContextMode(mode),
            parent_session=SessionId(parent_text) if parent_text is not None else None,
            role_rev=_number(entity, "hellen.agent.session_role_rev"),
            budget=budget,
            created_at=created_at,
            profile=_profile_from_text(_text(entity, "hellen.agent.session_profile")),
        )

    def _turn_entity(self, turn: Turn, *, seq: int) -> Entity:
        author = turn.author.value
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.agent.turn_session": (ReferenceValue(target=EntityId(str(turn.session_id))),),
            "hellen.agent.turn_author": (CategoricalValue(value=author),),
            "hellen.agent.turn_seq": (MeasurableValue(value=float(seq)),),
            "hellen.agent.turn_branch": (TextValue(value=str(turn.branch)),),
            "hellen.agent.turn_created_at": (DateValue(value=_ms(turn.created_at)),),
        }
        if turn.text.strip():
            facets["hellen.agent.turn_text"] = (TextValue(value=turn.text),)
        if turn.parent_id is not None:
            facets["hellen.agent.turn_parent"] = (
                ReferenceValue(target=EntityId(str(turn.parent_id))),
            )
        if turn.frame_id is not None:
            facets["hellen.agent.turn_frame_id"] = (TextValue(value=turn.frame_id),)
        if turn.attachments:
            facets["hellen.agent.turn_attachments"] = (
                TextValue(
                    value=_json(
                        [
                            {
                                "sha256": ref.sha256,
                                "media_type": ref.media_type,
                                "size": ref.size,
                            }
                            for ref in turn.attachments
                        ]
                    )
                ),
            )
        facets["hellen.agent.turn_status"] = (CategoricalValue(value=turn.status.value),)
        if turn.finish_reason is not None:
            facets["hellen.agent.turn_finish_reason"] = (
                CategoricalValue(value=turn.finish_reason.value),
            )
        if turn.error_code is not None:
            facets["hellen.agent.turn_error_code"] = (TextValue(value=turn.error_code),)
        actor = Actor.USER if turn.author is TurnAuthor.USER else Actor.AGENT
        return Entity(
            id=EntityId(str(turn.id)),
            kind=TURN_KIND,
            provenance=Provenance(actor=actor, source="harness", at=turn.created_at),
            capabilities=_EDITABLE,
            facets=facets,
        )

    def _turn_from_entity(self, entity: Entity) -> Turn:
        session_text = _reference(entity, "hellen.agent.turn_session")
        author = _categorical(entity, "hellen.agent.turn_author")
        created_at = _date(entity, "hellen.agent.turn_created_at")
        status_text = _categorical(entity, "hellen.agent.turn_status") or TurnStatus.COMPLETE.value
        try:
            status = TurnStatus(status_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"turn {entity.id!r}: invalid status") from error
        text = _text(entity, "hellen.agent.turn_text")
        if text is None:
            if status is TurnStatus.COMPLETE:
                raise ArchiveSessionStoreError(f"turn {entity.id!r}: missing required axes")
            text = ""
        if session_text is None or author is None or created_at is None:
            raise ArchiveSessionStoreError(f"turn {entity.id!r}: missing required axes")
        branch_text = _text(entity, "hellen.agent.turn_branch") or "0"
        parent_text = _reference(entity, "hellen.agent.turn_parent")
        finish_text = _categorical(entity, "hellen.agent.turn_finish_reason")
        finish_reason: FinishReason | None = None
        if finish_text is not None:
            try:
                finish_reason = FinishReason(finish_text)
            except ValueError as error:
                raise ArchiveSessionStoreError(
                    f"turn {entity.id!r}: invalid finish_reason"
                ) from error
        return Turn(
            id=TurnId(str(entity.id)),
            session_id=SessionId(session_text),
            author=TurnAuthor(author),
            text=text,
            created_at=created_at,
            parent_id=TurnId(parent_text) if parent_text is not None else None,
            branch=int(branch_text),
            frame_id=_text(entity, "hellen.agent.turn_frame_id"),
            attachments=_attachments_from_text(_text(entity, "hellen.agent.turn_attachments")),
            status=status,
            finish_reason=finish_reason,
            error_code=_text(entity, "hellen.agent.turn_error_code"),
        )

    def _dyn_entity(self, dyn: DynTurn) -> Entity:
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.agent.summary_kind": (CategoricalValue(value="dyn"),),
            "hellen.agent.summary_session": (ReferenceValue(target=EntityId(str(dyn.session_id))),),
            "hellen.agent.summary_covers": (
                ReferenceValue(target=EntityId(str(dyn.static_turn_id))),
            ),
            "hellen.agent.summary_covers_from": (MeasurableValue(value=float(dyn.covers_from)),),
            "hellen.agent.summary_covers_to": (MeasurableValue(value=float(dyn.covers_to)),),
            "hellen.agent.summary_text": (TextValue(value=dyn.text),),
            "hellen.agent.summary_author": (CategoricalValue(value=dyn.author.value),),
            "hellen.agent.summary_created_at": (DateValue(value=_ms(dyn.created_at)),),
            "hellen.agent.summary_start_turn": (
                ReferenceValue(target=EntityId(str(dyn.start_turn))),
            ),
            "hellen.agent.summary_end_turn": (ReferenceValue(target=EntityId(str(dyn.end_turn))),),
            "hellen.agent.summary_status": (CategoricalValue(value=dyn.status.value),),
        }
        if dyn.supersedes is not None:
            facets["hellen.agent.summary_supersedes"] = (
                ReferenceValue(target=EntityId(str(dyn.supersedes))),
            )
        if dyn.dyn_parent is not None:
            facets["hellen.agent.summary_dyn_parent"] = (
                ReferenceValue(target=EntityId(str(dyn.dyn_parent))),
            )
        return Entity(
            id=EntityId(str(dyn.id)),
            kind=SUMMARY_KIND,
            provenance=Provenance(actor=Actor.AGENT, source="harness", at=dyn.created_at),
            capabilities=_EDITABLE,
            facets=facets,
        )

    def _dyn_from_entity(self, entity: Entity) -> DynTurn:
        session_text = _reference(entity, "hellen.agent.summary_session")
        static_text = _reference(entity, "hellen.agent.summary_covers")
        text = _text(entity, "hellen.agent.summary_text")
        author = _categorical(entity, "hellen.agent.summary_author")
        created_at = _date(entity, "hellen.agent.summary_created_at")
        if (
            session_text is None
            or static_text is None
            or text is None
            or author is None
            or created_at is None
        ):
            raise ArchiveSessionStoreError(f"dyn {entity.id!r}: missing required axes")
        start_text = _reference(entity, "hellen.agent.summary_start_turn")
        end_text = _reference(entity, "hellen.agent.summary_end_turn")
        status_text = _categorical(entity, "hellen.agent.summary_status") or DynStatus.ACTIVE.value
        try:
            status = DynStatus(status_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"dyn {entity.id!r}: invalid status") from error
        return DynTurn(
            id=DynId(str(entity.id)),
            session_id=SessionId(session_text),
            static_turn_id=TurnId(static_text),
            covers_from=_number(entity, "hellen.agent.summary_covers_from") or 0,
            covers_to=_number(entity, "hellen.agent.summary_covers_to") or 0,
            text=text,
            author=DynAuthor(author),
            created_at=created_at,
            supersedes=(
                DynId(supersedes)
                if (supersedes := _reference(entity, "hellen.agent.summary_supersedes")) is not None
                else None
            ),
            dyn_parent=(
                DynId(parent)
                if (parent := _reference(entity, "hellen.agent.summary_dyn_parent")) is not None
                else None
            ),
            start_turn_id=TurnId(start_text) if start_text is not None else TurnId(static_text),
            end_turn_id=TurnId(end_text) if end_text is not None else TurnId(static_text),
            status=status,
        )


def _profile_data(profile: SessionProfile) -> dict[str, Any]:
    return {
        "tools": list(profile.tools),
        "capabilities": list(profile.capabilities),
        "context_limit": profile.context_limit,
        "architecture": profile.architecture,
        "workspace_scope": profile.workspace_scope,
        "max_depth": profile.max_depth,
    }


def _profile_from_text(raw: str | None) -> SessionProfile | None:
    if raw is None or not raw.strip():
        return None
    try:
        data: Any = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("profile must be an object")
        return SessionProfile(**data)
    except (TypeError, ValueError) as error:
        raise ArchiveSessionStoreError(f"bad session profile: {error}") from error


def _attachments_from_text(raw: str | None) -> tuple[BlobRef, ...]:
    if raw is None or not raw.strip():
        return ()
    try:
        data: Any = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError("attachments must be a list")
        refs: list[BlobRef] = []
        for item in data:
            if not isinstance(item, dict):
                raise ValueError("attachment must be an object")
            refs.append(
                BlobRef(
                    sha256=str(item["sha256"]),
                    media_type=str(item["media_type"]),
                    size=int(item["size"]),
                )
            )
        return tuple(refs)
    except (KeyError, TypeError, ValueError) as error:
        raise ArchiveSessionStoreError(f"bad turn attachments: {error}") from error


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _raise_errors(errors: list[DomainError], what: str) -> None:
    if errors:
        codes = ", ".join(str(getattr(error, "code", error)) for error in errors)
        raise ArchiveSessionStoreError(f"{what} rejected: {codes}")


__all__ = ["ArchiveSessionStore", "ArchiveSessionStoreError"]
