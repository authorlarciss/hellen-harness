"""ArchiveEngine-backed SessionStore (узкий срез, без замены SessionService)."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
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
    DynOwner,
    DynStatus,
    DynTurn,
    FinishReason,
    Note,
    NoteAuthor,
    NoteId,
    Participant,
    ParticipantKind,
    ParticipantStatus,
    Pin,
    PinAuthor,
    PinId,
    Session,
    SessionId,
    SessionProfile,
    SessionTopic,
    SessionTopicId,
    Step,
    StepKind,
    TokenUsage,
    ToolCall,
    ToolResult,
    ToolResultStatus,
    ToolStep,
    Turn,
    TurnAuthor,
    TurnId,
    TurnKind,
    TurnStatus,
    UserInputStatus,
    UserInputStep,
)
from hellen_harness.psi.contracts.iota import new_note_id

SESSION_KIND = Kind("hellen.session.session")
TOPIC_KIND = Kind("hellen.session.topic")
PARTICIPANT_KIND = Kind("hellen.session.participant")
PIN_KIND = Kind("hellen.session.pin")
NOTE_KIND = Kind("hellen.session.note")
TURN_KIND = Kind("hellen.session.turn")
SUMMARY_KIND = Kind("hellen.session.summary")
STEP_KIND = Kind("hellen.session.step")
EXCHANGE_KIND = Kind("hellen.session.exchange")
_SESSION = "hellen.session.session"
_UNSET: Any = object()
_TURN = "hellen.session.turn"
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


def _session_sort_key(session: Session) -> tuple[int, int, datetime, str]:
    pinned_rank = 0 if session.pinned else 1
    pin_order = (
        session.pin_order if session.pinned and session.pin_order is not None else 1_000_000_000
    )
    return (pinned_rank, pin_order, session.created_at, str(session.id))


def _topic_sort_key(topic: SessionTopic) -> tuple[int, int, int, datetime, str]:
    pinned_rank = 0 if topic.pinned else 1
    pin_order = topic.pin_order if topic.pinned and topic.pin_order is not None else 1_000_000_000
    order = topic.order if topic.order is not None else 1_000_000_000
    updated_at = topic.updated_at if topic.updated_at is not None else topic.created_at
    return (pinned_rank, pin_order, order, updated_at, str(topic.id))


class ArchiveSessionStore:
    """Session/Turn поверх ArchiveEngine + hellen-storage.

    Не заменяет SessionService: это отдельный адаптер для
    постепенной миграции harness на canonical `hellen.session.*` axes.
    """

    def __init__(self, engine: ArchiveEngine, *, clock: Callable[[], datetime] = _clock) -> None:
        self._engine = engine
        self._clock = clock

    async def ensure_schema(self) -> tuple[str, ...]:
        """Sync manifest axes/policies into storage schema."""
        return tuple(await self._engine.sync_manifests())

    async def create_session(self, session: Session) -> Session:
        await self.ensure_schema()
        if session.participants:
            participant_ids = [item.participant_id for item in session.participants]
            if len(participant_ids) != len(set(participant_ids)):
                raise ArchiveSessionStoreError(
                    "session participants contain duplicate participant_id"
                )
        if session.topic_id is not None and await self.get_topic(session.topic_id) is None:
            raise ArchiveSessionStoreError(f"topic {session.topic_id!r} not found")
        entity = self._session_entity(session)
        errors = await self._engine.put(entity, _USER_CONTEXT, expected_rev=0)
        _raise_errors(errors, "session")
        stored = await self._engine.get(entity.id)
        if stored is None or stored.kind != SESSION_KIND:
            raise ArchiveSessionStoreError("session disappeared after write")
        for participant in session.participants:
            await self.append_participant(session.id, participant)
        loaded = await self.get_session(session.id)
        if loaded is None:
            raise ArchiveSessionStoreError("session disappeared after participant write")
        return loaded

    async def get_session(self, session_id: SessionId) -> Session | None:
        entity = await self._engine.get(EntityId(str(session_id)))
        if entity is None or entity.kind != SESSION_KIND or entity.deleted_at is not None:
            return None
        session = self._session_from_entity(entity)
        participants = await self._participants_for_session(session_id)
        if participants:
            session = replace(session, participants=participants)
        return session

    async def _all_visible_sessions(self) -> list[Session]:
        entities = await self._engine.list()
        sessions: list[Session] = []
        for entity in entities:
            if entity.kind != SESSION_KIND or entity.deleted_at is not None:
                continue
            session = self._session_from_entity(entity)
            participants = await self._participants_for_session(session.id)
            if participants:
                session = replace(session, participants=participants)
            sessions.append(session)
        return sessions

    async def list_sessions(
        self,
        *,
        topic_id: SessionTopicId | str | None = None,
        unsorted: bool = False,
        pinned: bool | None = None,
    ) -> tuple[Session, ...]:
        """List sessions (pinned first within each topic, then pin_order/created)."""
        if not isinstance(unsorted, bool):
            raise ValueError("unsorted must be bool")
        if pinned is not None and not isinstance(pinned, bool):
            raise ValueError("pinned filter must be bool or None")
        sessions = await self._all_visible_sessions()
        if unsorted:
            sessions = [item for item in sessions if item.topic_id is None]
        elif topic_id is not None:
            if not isinstance(topic_id, str) or not topic_id.strip():
                raise ValueError("topic_id must be a non-empty string, 'unsorted' or None")
            topic_text = topic_id.strip()
            if topic_text.casefold() == "unsorted":
                sessions = [item for item in sessions if item.topic_id is None]
            else:
                sessions = [item for item in sessions if str(item.topic_id) == topic_text]
        if pinned is not None:
            sessions = [item for item in sessions if item.pinned is pinned]
        return tuple(sorted(sessions, key=_session_sort_key))

    async def list_sessions_by_topic(
        self,
        topic_id: SessionTopicId | str | None = None,
    ) -> tuple[Session, ...]:
        """List sessions in a topic; None/'unsorted' means virtual Unsorted."""
        if topic_id is None:
            return await self.list_sessions(unsorted=True)
        return await self.list_sessions(topic_id=topic_id)

    async def list_unsorted_sessions(self) -> tuple[Session, ...]:
        return await self.list_sessions(unsorted=True)

    async def list_pinned_sessions(
        self,
        topic_id: SessionTopicId | str | None = None,
        *,
        unsorted: bool = False,
    ) -> tuple[Session, ...]:
        return await self.list_sessions(
            topic_id=topic_id,
            unsorted=unsorted,
            pinned=True,
        )

    async def list_sessions_in_topic(
        self,
        topic_id: SessionTopicId | str | None = None,
    ) -> tuple[Session, ...]:
        return await self.list_sessions_by_topic(topic_id)

    async def list_sessions_for_topic(
        self,
        topic_id: SessionTopicId | str | None = None,
    ) -> tuple[Session, ...]:
        return await self.list_sessions_by_topic(topic_id)

    async def _require_session_entity(self, session_id: SessionId | str) -> Entity:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string")
        entity = await self._engine.get(EntityId(str(session_id)))
        if entity is None or entity.kind != SESSION_KIND or entity.deleted_at is not None:
            raise ArchiveSessionStoreError(f"session {session_id!r} not found")
        return entity

    async def _update_session_entity(
        self,
        entity: Entity,
        *,
        topic_id: Any = _UNSET,
        pinned: Any = _UNSET,
        pin_order: Any = _UNSET,
    ) -> Entity:
        facets = dict(entity.facets)
        if topic_id is not _UNSET:
            axis = "hellen.session.session_topic"
            if topic_id is None:
                facets.pop(axis, None)
            else:
                if not isinstance(topic_id, str) or not topic_id.strip():
                    raise ValueError("topic_id must be a non-empty string or None")
                facets[axis] = (ReferenceValue(target=EntityId(topic_id.strip())),)
        if pinned is not _UNSET:
            if not isinstance(pinned, bool):
                raise ValueError("pinned must be bool")
            facets["hellen.session.session_pinned"] = (
                CategoricalValue(value="true" if pinned else "false"),
            )
        if pin_order is not _UNSET:
            axis = "hellen.session.session_pin_order"
            if pin_order is None:
                facets.pop(axis, None)
            else:
                if isinstance(pin_order, bool) or not isinstance(pin_order, int) or pin_order < 0:
                    raise ValueError("pin_order must be a non-negative integer or None")
                facets[axis] = (MeasurableValue(value=float(pin_order)),)
        facets["hellen.session.session_updated_at"] = (DateValue(value=_ms(self._clock())),)
        updated = replace(entity, facets=facets)
        errors = await self._engine.put(updated, _USER_CONTEXT, expected_rev=entity.rev)
        _raise_errors(errors, "session")
        stored = await self._engine.get(entity.id)
        if stored is None or stored.kind != SESSION_KIND:
            raise ArchiveSessionStoreError("session disappeared after update")
        return stored

    async def _load_session(self, session_id: SessionId | str) -> Session:
        session = await self.get_session(SessionId(str(session_id)))
        if session is None:
            raise ArchiveSessionStoreError(f"session {session_id!r} not found")
        return session

    async def move_session(
        self,
        session_id: SessionId | str,
        topic_id: SessionTopicId | str | None,
    ) -> Session:
        """Move session to a topic, or to Unsorted when topic_id is None/'unsorted'."""
        await self.ensure_schema()
        entity = await self._require_session_entity(session_id)
        current = self._session_from_entity(entity)
        normalized_topic: SessionTopicId | None
        if topic_id is None:
            normalized_topic = None
        else:
            if not isinstance(topic_id, str) or not topic_id.strip():
                raise ValueError("topic_id must be a non-empty string or None")
            text = topic_id.strip()
            normalized_topic = None if text.casefold() == "unsorted" else SessionTopicId(text)
        if normalized_topic is not None and await self.get_topic(normalized_topic) is None:
            raise ArchiveSessionStoreError(f"topic {normalized_topic!r} not found")
        if current.topic_id == normalized_topic:
            return await self._load_session(session_id)
        await self._update_session_entity(entity, topic_id=normalized_topic)
        return await self._load_session(session_id)

    async def move_session_to_topic(
        self,
        session_id: SessionId | str,
        topic_id: SessionTopicId | str | None,
    ) -> Session:
        return await self.move_session(session_id, topic_id)

    async def set_session_topic(
        self,
        session_id: SessionId | str,
        topic_id: SessionTopicId | str | None,
    ) -> Session:
        return await self.move_session(session_id, topic_id)

    async def pin_session(
        self,
        session_id: SessionId | str,
        pin_order: int | None = None,
    ) -> Session:
        await self.ensure_schema()
        entity = await self._require_session_entity(session_id)
        current = self._session_from_entity(entity)
        if pin_order is not None and (
            isinstance(pin_order, bool) or not isinstance(pin_order, int) or pin_order < 0
        ):
            raise ValueError("pin_order must be a non-negative integer or None")
        if current.pinned and pin_order is None:
            return await self._load_session(session_id)
        if pin_order is not None:
            resolved_order = pin_order
        elif current.pin_order is not None:
            resolved_order = current.pin_order
        else:
            peer_sessions = [
                item
                for item in await self._all_visible_sessions()
                if item.topic_id == current.topic_id and item.pinned and item.pin_order is not None
            ]
            resolved_order = (
                max(
                    (item.pin_order for item in peer_sessions if item.pin_order is not None),
                    default=0,
                )
                + 1
            )
        await self._update_session_entity(
            entity,
            pinned=True,
            pin_order=resolved_order,
        )
        return await self._load_session(session_id)

    async def unpin_session(self, session_id: SessionId | str) -> Session:
        await self.ensure_schema()
        entity = await self._require_session_entity(session_id)
        current = self._session_from_entity(entity)
        if not current.pinned and current.pin_order is None:
            return await self._load_session(session_id)
        await self._update_session_entity(entity, pinned=False, pin_order=None)
        return await self._load_session(session_id)

    async def set_session_pinned(
        self,
        session_id: SessionId | str,
        pinned: bool,
        pin_order: int | None = None,
    ) -> Session:
        if not isinstance(pinned, bool):
            raise ValueError("pinned must be bool")
        if pinned:
            return await self.pin_session(session_id, pin_order)
        return await self.unpin_session(session_id)

    async def create_topic(
        self,
        topic: SessionTopic | str | None = None,
        title: str | None = None,
        *,
        topic_id: SessionTopicId | str | None = None,
        description: str | None = None,
        icon: str | None = None,
        color: str | None = None,
        pinned: bool = False,
        pin_order: int | None = None,
        order: int | None = None,
        created_at: datetime | None = None,
    ) -> SessionTopic:
        await self.ensure_schema()
        if isinstance(topic, SessionTopic):
            if (
                topic_id is not None
                or title is not None
                or description is not None
                or icon is not None
                or color is not None
                or pinned
                or pin_order is not None
                or order is not None
                or created_at is not None
            ):
                raise ValueError("create_topic takes SessionTopic or keyword fields, not both")
            resolved = topic
        elif topic is None or isinstance(topic, str):
            if isinstance(topic, str):
                if title is None:
                    title = topic
                else:
                    if topic_id is not None:
                        raise ValueError("topic id specified twice")
                    topic_id = topic
            if title is None:
                raise ValueError("topic title is required")
            resolved_id = (
                SessionTopicId(str(topic_id))
                if topic_id is not None
                else SessionTopicId(f"topic-{uuid4().hex[:12]}")
            )
            resolved = SessionTopic(
                id=resolved_id,
                title=title,
                description=description,
                icon=icon,
                color=color,
                pinned=pinned,
                pin_order=pin_order,
                order=order,
                created_at=created_at or self._clock(),
            )
        else:
            raise ValueError("topic must be SessionTopic, title string, or None")
        entity = self._topic_entity(resolved)
        existing = await self._engine.get(entity.id)
        if existing is not None:
            raise ArchiveSessionStoreError(f"topic {resolved.id!r} already exists")
        errors = await self._engine.put(entity, _USER_CONTEXT, expected_rev=0)
        _raise_errors(errors, "topic")
        stored = await self._engine.get(entity.id)
        if stored is None or stored.kind != TOPIC_KIND:
            raise ArchiveSessionStoreError("topic disappeared after write")
        return self._topic_from_entity(stored)

    async def list_topics(self) -> tuple[SessionTopic, ...]:
        topics = [self._topic_from_entity(entity) for entity in await self._topic_entities()]
        return tuple(sorted(topics, key=_topic_sort_key))

    async def get_topic(self, topic_id: SessionTopicId | str) -> SessionTopic | None:
        if not isinstance(topic_id, str) or not topic_id.strip():
            return None
        entity = await self._engine.get(EntityId(str(topic_id)))
        if entity is None or entity.kind != TOPIC_KIND or entity.deleted_at is not None:
            return None
        return self._topic_from_entity(entity)

    async def _require_topic_entity(self, topic_id: SessionTopicId | str) -> Entity:
        if not isinstance(topic_id, str) or not topic_id.strip():
            raise ValueError("topic_id must be a non-empty string")
        entity = await self._engine.get(EntityId(str(topic_id)))
        if entity is None or entity.kind != TOPIC_KIND or entity.deleted_at is not None:
            raise ArchiveSessionStoreError(f"topic {topic_id!r} not found")
        return entity

    async def update_topic(
        self,
        topic_id: SessionTopicId | str | SessionTopic,
        *,
        title: Any = _UNSET,
        description: Any = _UNSET,
        icon: Any = _UNSET,
        color: Any = _UNSET,
        pinned: Any = _UNSET,
        pin_order: Any = _UNSET,
        order: Any = _UNSET,
        updated_at: datetime | None = None,
    ) -> SessionTopic:
        await self.ensure_schema()
        provided_kwargs = any(
            value is not _UNSET
            for value in (title, description, icon, color, pinned, pin_order, order)
        )
        if isinstance(topic_id, SessionTopic):
            if provided_kwargs:
                raise ValueError("update_topic takes SessionTopic or keyword fields, not both")
            target_id = str(topic_id.id)
            replacement_source = topic_id
        else:
            if not isinstance(topic_id, str) or not topic_id.strip():
                raise ValueError("topic_id must be a non-empty string")
            target_id = topic_id.strip()
            replacement_source = None
        entity = await self._require_topic_entity(target_id)
        current = self._topic_from_entity(entity)
        if replacement_source is not None:
            candidate = replacement_source
            new_title = candidate.title
            new_description = candidate.description
            new_icon = candidate.icon
            new_color = candidate.color
            new_pinned = candidate.pinned
            new_pin_order = candidate.pin_order
            new_order = candidate.order
        else:
            if not provided_kwargs and updated_at is None:
                return current
            new_title = current.title if title is _UNSET else title
            new_description = current.description if description is _UNSET else description
            new_icon = current.icon if icon is _UNSET else icon
            new_color = current.color if color is _UNSET else color
            new_pinned = current.pinned if pinned is _UNSET else pinned
            new_pin_order = current.pin_order if pin_order is _UNSET else pin_order
            new_order = current.order if order is _UNSET else order
        now = updated_at or self._clock()
        updated = SessionTopic(
            id=current.id,
            title=new_title,
            description=new_description,
            icon=new_icon,
            color=new_color,
            pinned=new_pinned,
            pin_order=new_pin_order,
            order=new_order,
            created_at=current.created_at,
            updated_at=now,
        )
        if not isinstance(updated, SessionTopic):
            raise ArchiveSessionStoreError("invalid topic update")
        if replacement_source is None and updated == current and updated_at is None:
            return current
        return await self._save_topic_update(entity, updated)

    async def delete_topic(self, topic_id: SessionTopicId | str) -> SessionTopic:
        """Tombstone topic; sessions move to Unsorted (topic=None), pins preserved."""
        await self.ensure_schema()
        entity = await self._require_topic_entity(topic_id)
        topic = self._topic_from_entity(entity)
        entities = await self._engine.list()
        affected = [
            item
            for item in entities
            if item.kind == SESSION_KIND
            and item.deleted_at is None
            and _reference(item, "hellen.session.session_topic") == str(entity.id)
        ]
        for session_entity in affected:
            await self._update_session_entity(session_entity, topic_id=None)
        delete_errors = await self._engine.delete(entity.id, _USER_CONTEXT)
        _raise_errors(delete_errors, "topic")
        return topic

    async def pin_topic(
        self,
        topic_id: SessionTopicId | str,
        pin_order: int | None = None,
    ) -> SessionTopic:
        await self.ensure_schema()
        entity = await self._require_topic_entity(topic_id)
        current = self._topic_from_entity(entity)
        if pin_order is not None and (
            isinstance(pin_order, bool) or not isinstance(pin_order, int) or pin_order < 0
        ):
            raise ValueError("pin_order must be a non-negative integer or None")
        if current.pinned and pin_order is None:
            return current
        if pin_order is not None:
            resolved_order = pin_order
        elif current.pin_order is not None:
            resolved_order = current.pin_order
        else:
            peer_topics = [self._topic_from_entity(item) for item in await self._topic_entities()]
            peer_orders = [
                item.pin_order for item in peer_topics if item.pinned and item.pin_order is not None
            ]
            resolved_order = max(peer_orders, default=0) + 1
        updated = SessionTopic(
            id=current.id,
            title=current.title,
            description=current.description,
            icon=current.icon,
            color=current.color,
            pinned=True,
            pin_order=resolved_order,
            order=current.order,
            created_at=current.created_at,
            updated_at=self._clock(),
        )
        return await self._save_topic_update(entity, updated)

    async def unpin_topic(self, topic_id: SessionTopicId | str) -> SessionTopic:
        await self.ensure_schema()
        entity = await self._require_topic_entity(topic_id)
        current = self._topic_from_entity(entity)
        if not current.pinned and current.pin_order is None:
            return current
        updated = SessionTopic(
            id=current.id,
            title=current.title,
            description=current.description,
            icon=current.icon,
            color=current.color,
            pinned=False,
            pin_order=None,
            order=current.order,
            created_at=current.created_at,
            updated_at=self._clock(),
        )
        return await self._save_topic_update(entity, updated)

    async def set_topic_pinned(
        self,
        topic_id: SessionTopicId | str,
        pinned: bool,
        pin_order: int | None = None,
    ) -> SessionTopic:
        if not isinstance(pinned, bool):
            raise ValueError("pinned must be bool")
        if pinned:
            return await self.pin_topic(topic_id, pin_order)
        return await self.unpin_topic(topic_id)

    async def _topic_entities(self) -> list[Entity]:
        return [
            entity
            for entity in await self._engine.list()
            if entity.kind == TOPIC_KIND and entity.deleted_at is None
        ]

    def _topic_entity(self, topic: SessionTopic) -> Entity:
        updated_at = topic.updated_at if topic.updated_at is not None else topic.created_at
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.session.topic_title": (TextValue(value=topic.title),),
            "hellen.session.topic_pinned": (
                CategoricalValue(value="true" if topic.pinned else "false"),
            ),
            "hellen.session.topic_created_at": (DateValue(value=_ms(topic.created_at)),),
            "hellen.session.topic_updated_at": (DateValue(value=_ms(updated_at)),),
        }
        if topic.description is not None:
            facets["hellen.session.topic_description"] = (TextValue(value=topic.description),)
        if topic.icon is not None:
            facets["hellen.session.topic_icon"] = (TextValue(value=topic.icon),)
        if topic.color is not None:
            facets["hellen.session.topic_color"] = (TextValue(value=topic.color),)
        if topic.pin_order is not None:
            facets["hellen.session.topic_pin_order"] = (
                MeasurableValue(value=float(topic.pin_order)),
            )
        if topic.order is not None:
            facets["hellen.session.topic_order"] = (MeasurableValue(value=float(topic.order)),)
        return Entity(
            id=EntityId(str(topic.id)),
            kind=TOPIC_KIND,
            provenance=Provenance(actor=Actor.USER, source="harness", at=topic.created_at),
            capabilities=_EDITABLE,
            facets=facets,
            archive_id=self._engine.archive_id,
        )

    def _topic_from_entity(self, entity: Entity) -> SessionTopic:
        title = _text(entity, "hellen.session.topic_title")
        created_at = _date(entity, "hellen.session.topic_created_at")
        if title is None or created_at is None:
            raise ArchiveSessionStoreError(f"topic {entity.id!r}: missing required axes")
        pinned = (_categorical(entity, "hellen.session.topic_pinned") or "false") == "true"
        updated_at = _date(entity, "hellen.session.topic_updated_at") or created_at
        return SessionTopic(
            id=SessionTopicId(str(entity.id)),
            title=title,
            description=_text(entity, "hellen.session.topic_description"),
            icon=_text(entity, "hellen.session.topic_icon"),
            color=_text(entity, "hellen.session.topic_color"),
            pinned=pinned,
            pin_order=_number(entity, "hellen.session.topic_pin_order"),
            order=_number(entity, "hellen.session.topic_order"),
            created_at=created_at,
            updated_at=updated_at,
        )

    async def _save_topic_update(
        self,
        entity: Entity,
        updated: SessionTopic,
    ) -> SessionTopic:
        new_entity = self._topic_entity(updated)
        replacement = replace(entity, facets=new_entity.facets)
        errors = await self._engine.put(
            replacement,
            _USER_CONTEXT,
            expected_rev=entity.rev,
        )
        _raise_errors(errors, "topic")
        stored = await self._engine.get(entity.id)
        if stored is None or stored.kind != TOPIC_KIND:
            raise ArchiveSessionStoreError("topic disappeared after update")
        return self._topic_from_entity(stored)

    async def _participants_for_session(
        self,
        session_id: SessionId,
    ) -> tuple[Participant, ...]:
        entities = await self._participant_entities(session_id)
        if not entities:
            return ()
        ordered = sorted(
            entities,
            key=lambda entity: (
                _number(entity, "hellen.session.participant_order") or 0,
                entity.provenance.at,
                str(entity.id),
            ),
        )
        return tuple(self._participant_from_entity(entity) for entity in ordered)

    async def append_participant(
        self,
        session_id: SessionId | Participant | None = None,
        participant: Participant | None = None,
        *,
        created_at: datetime | None = None,
    ) -> Participant:
        """Append participant bound to existing session; ids unique per session."""
        if isinstance(session_id, Participant):
            if participant is not None:
                raise ValueError("ambiguous append_participant arguments")
            participant = session_id
            owner_session = participant.session_id
        elif participant is None:
            raise ValueError("append_participant requires Participant")
        elif session_id is None:
            owner_session = participant.session_id
        elif isinstance(session_id, str):
            owner_session = SessionId(session_id)
        else:
            raise ValueError("append_participant session_id must be a string or None")
        if participant.session_id != owner_session:
            raise ArchiveSessionStoreError("participant session_id does not match owner session")
        session = await self.get_session(owner_session)
        if session is None:
            raise ArchiveSessionStoreError(f"participant owner session {owner_session!r} not found")
        sanitized_metadata = _safe_participant_metadata(participant.metadata)
        if sanitized_metadata != participant.metadata:
            participant = replace(participant, metadata=sanitized_metadata)
        existing = await self._participant_entities(owner_session)
        if any(
            _text(entity, "hellen.session.participant_id") == participant.participant_id
            for entity in existing
        ):
            raise ArchiveSessionStoreError(
                f"participant {participant.participant_id!r} already exists in session"
            )
        next_order = (
            max(
                (_number(entity, "hellen.session.participant_order") or 0 for entity in existing),
                default=0,
            )
            + 1
        )
        now = created_at or self._clock()
        entity = self._participant_entity(
            participant,
            order=next_order,
            created_at=now,
            updated_at=now,
        )
        errors = await self._engine.append(entity, _USER_CONTEXT)
        _raise_errors(errors, "participant")
        stored = await self._engine.get(entity.id)
        if stored is None or stored.kind != PARTICIPANT_KIND:
            raise ArchiveSessionStoreError("participant disappeared after write")
        return self._participant_from_entity(stored)

    async def append_participants(
        self,
        participants: Sequence[Participant],
    ) -> tuple[Participant, ...]:
        appended: list[Participant] = []
        for participant in participants:
            appended.append(await self.append_participant(participant))
        return tuple(appended)

    async def get_participant(
        self,
        session_id: SessionId,
        participant_id: str,
    ) -> Participant | None:
        entities = await self._participant_entities(session_id)
        for entity in entities:
            if _text(entity, "hellen.session.participant_id") == participant_id:
                return self._participant_from_entity(entity)
        if not entities and participant_id == "user":
            session = await self.get_session(session_id)
            if session is not None:
                return Participant.default_user(session_id)
        return None

    async def list_participants(
        self,
        session_id: SessionId,
        *,
        include_implicit_legacy: bool = True,
    ) -> tuple[Participant, ...]:
        """List explicit participants; empty legacy session gets implicit user.

        Explicit participant records always take precedence over legacy fallback.
        Set include_implicit_legacy=False to inspect only persisted records.
        """
        explicit = await self._participants_for_session(session_id)
        if explicit:
            return explicit
        if not include_implicit_legacy:
            return ()
        session = await self.get_session(session_id)
        if session is None:
            return ()
        return (Participant.default_user(session_id),)

    async def update_participant(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str | None = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        updated_at: datetime | None = None,
    ) -> Participant:
        """Update status and/or metadata with session owner checks."""
        resolved_status: ParticipantStatus | None = None
        if status is not None:
            try:
                resolved_status = (
                    status if isinstance(status, ParticipantStatus) else ParticipantStatus(status)
                )
            except ValueError as error:
                raise ValueError(f"invalid participant status: {status!r}") from error
        sanitized_metadata: dict[str, Any] | None = None
        if metadata is not None:
            sanitized_metadata = _safe_participant_metadata(metadata)
        session = await self.get_session(session_id)
        if session is None:
            raise ArchiveSessionStoreError(f"session {session_id!r} not found")
        entities = await self._participant_entities(session_id)
        target = next(
            (
                entity
                for entity in entities
                if _text(entity, "hellen.session.participant_id") == participant_id
            ),
            None,
        )
        if target is None:
            raise ArchiveSessionStoreError(f"participant {participant_id!r} not found in session")
        existing = self._participant_from_entity(target)
        if resolved_status is None and sanitized_metadata is None:
            return existing
        order = int(_number(target, "hellen.session.participant_order") or 0)
        created_at = _date(target, "hellen.session.participant_created_at") or target.provenance.at
        now = updated_at or self._clock()
        updated = replace(
            existing,
            status=resolved_status if resolved_status is not None else existing.status,
            metadata=(sanitized_metadata if sanitized_metadata is not None else existing.metadata),
        )
        entity = self._participant_entity(
            updated,
            order=order,
            created_at=created_at,
            updated_at=now,
        )
        errors = await self._engine.put(entity, _USER_CONTEXT, expected_rev=target.rev)
        _raise_errors(errors, "participant")
        stored = await self._engine.get(entity.id)
        if stored is None or stored.kind != PARTICIPANT_KIND:
            raise ArchiveSessionStoreError("participant disappeared after update")
        return self._participant_from_entity(stored)

    async def update_participant_status(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str,
        *,
        updated_at: datetime | None = None,
    ) -> Participant:
        return await self.update_participant(
            session_id,
            participant_id,
            status=status,
            updated_at=updated_at,
        )

    async def set_participant_status(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str,
        *,
        updated_at: datetime | None = None,
    ) -> Participant:
        return await self.update_participant_status(
            session_id,
            participant_id,
            status,
            updated_at=updated_at,
        )

    async def update_status(
        self,
        session_id: SessionId,
        participant_id: str,
        status: ParticipantStatus | str,
        *,
        updated_at: datetime | None = None,
    ) -> Participant:
        return await self.update_participant_status(
            session_id,
            participant_id,
            status,
            updated_at=updated_at,
        )

    async def _participant_entities(self, session_id: SessionId) -> list[Entity]:
        return [
            entity
            for entity in await self._engine.list()
            if entity.kind == PARTICIPANT_KIND
            and entity.deleted_at is None
            and _reference(entity, "hellen.session.participant_session") == str(session_id)
        ]

    def _participant_entity(
        self,
        participant: Participant,
        *,
        order: int,
        created_at: datetime,
        updated_at: datetime,
    ) -> Entity:
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.session.participant_id": (TextValue(value=participant.participant_id),),
            "hellen.session.participant_session": (
                ReferenceValue(target=EntityId(str(participant.session_id))),
            ),
            "hellen.session.participant_kind": (CategoricalValue(value=participant.kind.value),),
            "hellen.session.participant_display_name": (TextValue(value=participant.display_name),),
            "hellen.session.participant_status": (
                CategoricalValue(value=participant.status.value),
            ),
            "hellen.session.participant_metadata": (TextValue(value=_json(participant.metadata)),),
            "hellen.session.participant_order": (MeasurableValue(value=float(order)),),
            "hellen.session.participant_created_at": (DateValue(value=_ms(created_at)),),
            "hellen.session.participant_updated_at": (DateValue(value=_ms(updated_at)),),
        }
        if participant.role_id is not None:
            facets["hellen.session.participant_role_id"] = (TextValue(value=participant.role_id),)
        if participant.profile_key is not None:
            facets["hellen.session.participant_profile_key"] = (
                TextValue(value=participant.profile_key),
            )
        return Entity(
            id=EntityId(f"participant:{participant.session_id}:{participant.participant_id}"),
            kind=PARTICIPANT_KIND,
            provenance=Provenance(actor=Actor.USER, source="harness", at=created_at),
            capabilities=_EDITABLE,
            facets=facets,
            archive_id=self._engine.archive_id,
        )

    def _participant_from_entity(self, entity: Entity) -> Participant:
        participant_id = _text(entity, "hellen.session.participant_id")
        session_text = _reference(entity, "hellen.session.participant_session")
        kind_text = _categorical(entity, "hellen.session.participant_kind")
        display_name = _text(entity, "hellen.session.participant_display_name")
        if (
            participant_id is None
            or session_text is None
            or kind_text is None
            or display_name is None
        ):
            raise ArchiveSessionStoreError(f"participant {entity.id!r}: missing required axes")
        try:
            kind = ParticipantKind(kind_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"participant {entity.id!r}: invalid kind") from error
        status_text = (
            _categorical(entity, "hellen.session.participant_status")
            or ParticipantStatus.ACTIVE.value
        )
        try:
            status = ParticipantStatus(status_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"participant {entity.id!r}: invalid status") from error
        metadata_raw = _text(entity, "hellen.session.participant_metadata") or "{}"
        try:
            metadata = json.loads(metadata_raw)
        except json.JSONDecodeError as error:
            raise ArchiveSessionStoreError(
                f"participant {entity.id!r}: invalid metadata JSON"
            ) from error
        if not isinstance(metadata, dict):
            raise ArchiveSessionStoreError(f"participant {entity.id!r}: metadata must be an object")
        return Participant(
            participant_id=participant_id,
            session_id=SessionId(session_text),
            kind=kind,
            display_name=display_name,
            role_id=_text(entity, "hellen.session.participant_role_id"),
            profile_key=_text(entity, "hellen.session.participant_profile_key"),
            status=status,
            metadata=metadata,
        )

    async def append_pin(
        self,
        session_id: SessionId | Pin | None = None,
        pin: Pin | None = None,
        *,
        created_at: datetime | None = None,
    ) -> Pin:
        if isinstance(session_id, Pin):
            if pin is not None:
                raise ValueError("ambiguous append_pin arguments")
            pin = session_id
            owner_session = pin.session_id
        elif pin is None:
            raise ValueError("append_pin requires Pin")
        elif session_id is None:
            owner_session = pin.session_id
        elif isinstance(session_id, str):
            owner_session = SessionId(session_id)
        else:
            raise ValueError("append_pin session_id must be a string or None")
        if pin.session_id != owner_session:
            raise ArchiveSessionStoreError("pin session_id does not match owner session")
        session = await self.get_session(owner_session)
        if session is None:
            raise ArchiveSessionStoreError(f"pin owner session {owner_session!r} not found")
        entity_id = EntityId(str(pin.id))
        existing_entity = await self._engine.get(entity_id)
        if existing_entity is not None:
            raise ArchiveSessionStoreError(f"pin {pin.id!r} already exists")
        if pin.supersedes is not None:
            target = await self.get_pin(owner_session, pin.supersedes)
            if target is None:
                raise ArchiveSessionStoreError(
                    f"pin supersedes target {pin.supersedes!r} not found"
                )
            if target.owner != pin.owner:
                raise ArchiveSessionStoreError("pin cannot supersede a pin owned by another owner")
        existing_pins = await self._pin_entities(owner_session)
        next_order = (
            max(
                (_number(entity, "hellen.session.pin_order") or 0 for entity in existing_pins),
                default=0,
            )
            + 1
        )
        now = created_at or pin.created_at
        entity = self._pin_entity(
            pin,
            order=next_order,
            created_at=pin.created_at,
            updated_at=now,
        )
        errors = await self._engine.append(entity, _USER_CONTEXT)
        _raise_errors(errors, "pin")
        stored = await self._engine.get(entity_id)
        if stored is None or stored.kind != PIN_KIND:
            raise ArchiveSessionStoreError("pin disappeared after write")
        return self._pin_from_entity(stored)

    async def get_pin(self, session_id: SessionId, pin_id: PinId) -> Pin | None:
        entity = await self._engine.get(EntityId(str(pin_id)))
        if (
            entity is None
            or entity.kind != PIN_KIND
            or entity.deleted_at is not None
            or _reference(entity, "hellen.session.pin_session") != str(session_id)
        ):
            return None
        return self._pin_from_entity(entity)

    async def list_pins(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = False,
    ) -> tuple[Pin, ...]:
        resolved_owner = None if owner is None else DynOwner.coerce(owner)
        entities = await self._pin_entities(session_id)
        ordered = sorted(
            entities,
            key=lambda entity: (
                _number(entity, "hellen.session.pin_order") or 0,
                _date(entity, "hellen.session.pin_created_at") or entity.provenance.at,
                str(entity.id),
            ),
        )
        pins = tuple(self._pin_from_entity(entity) for entity in ordered)
        if resolved_owner is not None:
            pins = tuple(pin for pin in pins if pin.owner == resolved_owner)
        if active_only:
            superseded = {str(pin.supersedes) for pin in pins if pin.supersedes is not None}
            pins = tuple(pin for pin in pins if str(pin.id) not in superseded)
        return pins

    async def _pin_entities(self, session_id: SessionId) -> list[Entity]:
        return [
            entity
            for entity in await self._engine.list()
            if entity.kind == PIN_KIND
            and entity.deleted_at is None
            and _reference(entity, "hellen.session.pin_session") == str(session_id)
        ]

    def _pin_entity(
        self,
        pin: Pin,
        *,
        order: int,
        created_at: datetime,
        updated_at: datetime,
    ) -> Entity:
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.session.pin_session": (ReferenceValue(target=EntityId(str(pin.session_id))),),
            "hellen.session.pin_text": (TextValue(value=pin.text),),
            "hellen.session.pin_owner": (TextValue(value=str(pin.owner)),),
            "hellen.session.pin_author": (CategoricalValue(value=pin.author.value),),
            "hellen.session.pin_order": (MeasurableValue(value=float(order)),),
            "hellen.session.pin_created_at": (DateValue(value=_ms(created_at)),),
            "hellen.session.pin_updated_at": (DateValue(value=_ms(updated_at)),),
        }
        if pin.supersedes is not None:
            facets["hellen.session.pin_supersedes"] = (
                ReferenceValue(target=EntityId(str(pin.supersedes))),
            )
        return Entity(
            id=EntityId(str(pin.id)),
            kind=PIN_KIND,
            provenance=Provenance(actor=Actor.USER, source="harness", at=created_at),
            capabilities=_EDITABLE,
            facets=facets,
            archive_id=self._engine.archive_id,
        )

    def _pin_from_entity(self, entity: Entity) -> Pin:
        session_text = _reference(entity, "hellen.session.pin_session")
        text = _text(entity, "hellen.session.pin_text")
        created_at = _date(entity, "hellen.session.pin_created_at") or entity.provenance.at
        if session_text is None or text is None:
            raise ArchiveSessionStoreError(f"pin {entity.id!r}: missing required axes")
        owner_text = _text(entity, "hellen.session.pin_owner") or "shared"
        try:
            owner = DynOwner(owner_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"pin {entity.id!r}: invalid owner") from error
        author_text = _categorical(entity, "hellen.session.pin_author") or "user"
        try:
            author = PinAuthor(author_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"pin {entity.id!r}: invalid author") from error
        supersedes_text = _reference(entity, "hellen.session.pin_supersedes")
        return Pin(
            id=PinId(str(entity.id)),
            session_id=SessionId(session_text),
            text=text,
            created_at=created_at,
            author=author,
            supersedes=PinId(supersedes_text) if supersedes_text is not None else None,
            owner=owner,
        )

    async def append_note(
        self,
        session_id: SessionId | Note | None = None,
        note: Note | None = None,
        *,
        created_at: datetime | None = None,
        updated_at: datetime | None = None,
    ) -> Note:
        if isinstance(session_id, Note):
            if note is not None:
                raise ValueError("ambiguous append_note arguments")
            note = session_id
            owner_session = note.session_id
        elif note is None:
            raise ValueError("append_note requires Note")
        elif session_id is None:
            owner_session = note.session_id
        elif isinstance(session_id, str):
            owner_session = SessionId(session_id)
        else:
            raise ValueError("append_note session_id must be a string or None")
        if note.session_id != owner_session:
            raise ArchiveSessionStoreError("note session_id does not match owner session")
        session = await self.get_session(owner_session)
        if session is None:
            raise ArchiveSessionStoreError(f"note owner session {owner_session!r} not found")
        entity_id = EntityId(str(note.id))
        existing_entity = await self._engine.get(entity_id)
        if existing_entity is not None:
            raise ArchiveSessionStoreError(f"note {note.id!r} already exists")
        if note.supersedes is not None:
            target = await self.get_note(owner_session, note.supersedes)
            if target is None:
                raise ArchiveSessionStoreError(
                    f"note supersedes target {note.supersedes!r} not found"
                )
            if target.owner != note.owner:
                raise ArchiveSessionStoreError(
                    "note cannot supersede a note owned by another owner"
                )
        existing_notes = await self._note_entities(owner_session)
        next_order = (
            max(
                (_number(entity, "hellen.session.note_order") or 0 for entity in existing_notes),
                default=0,
            )
            + 1
        )
        now = created_at or note.created_at
        entity = self._note_entity(
            note,
            order=next_order,
            created_at=note.created_at,
            updated_at=updated_at or note.updated_at or now,
        )
        errors = await self._engine.append(entity, _USER_CONTEXT)
        _raise_errors(errors, "note")
        stored = await self._engine.get(entity_id)
        if stored is None or stored.kind != NOTE_KIND:
            raise ArchiveSessionStoreError("note disappeared after write")
        return self._note_from_entity(stored)

    async def get_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        *,
        owner: DynOwner | str | None = None,
    ) -> Note | None:
        entity = await self._engine.get(EntityId(str(note_id)))
        if (
            entity is None
            or entity.kind != NOTE_KIND
            or entity.deleted_at is not None
            or _reference(entity, "hellen.session.note_session") != str(session_id)
        ):
            return None
        note = self._note_from_entity(entity)
        if owner is not None:
            resolved_owner = DynOwner.coerce(owner)
            if not note.owner.is_shared and note.owner != resolved_owner:
                return None
        return note

    async def list_notes(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
        active_only: bool = False,
    ) -> tuple[Note, ...]:
        resolved_owner = None if owner is None else DynOwner.coerce(owner)
        entities = await self._note_entities(session_id)
        ordered = sorted(
            entities,
            key=lambda entity: (
                _number(entity, "hellen.session.note_order") or 0,
                _date(entity, "hellen.session.note_created_at") or entity.provenance.at,
                str(entity.id),
            ),
        )
        notes = tuple(self._note_from_entity(entity) for entity in ordered)
        if resolved_owner is not None:
            notes = tuple(note for note in notes if note.owner == resolved_owner)
        if active_only:
            superseded = {str(note.supersedes) for note in notes if note.supersedes is not None}
            notes = tuple(note for note in notes if str(note.id) not in superseded)
        return notes

    async def update_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str | None = None,
        *,
        owner: DynOwner | str | None = None,
        updated_at: datetime | None = None,
    ) -> Note:
        if text is not None and (not isinstance(text, str) or not text.strip()):
            raise ValueError("note text must be non-empty")
        entity_id = EntityId(str(note_id))
        entity = await self._engine.get(entity_id)
        if (
            entity is None
            or entity.kind != NOTE_KIND
            or entity.deleted_at is not None
            or _reference(entity, "hellen.session.note_session") != str(session_id)
        ):
            raise ArchiveSessionStoreError(f"note {note_id!r} not found")
        existing = self._note_from_entity(entity)
        if owner is not None and existing.owner != DynOwner.coerce(owner):
            raise ArchiveSessionStoreError(f"note {note_id!r} belongs to another owner")
        if text is None and updated_at is None:
            return existing
        now = updated_at or self._clock()
        updated = replace(
            existing,
            text=existing.text if text is None else text,
            updated_at=now,
        )
        order = int(_number(entity, "hellen.session.note_order") or 0)
        replacement = self._note_entity(
            updated,
            order=order,
            created_at=existing.created_at,
            updated_at=now,
        )
        errors = await self._engine.put(replacement, _USER_CONTEXT, expected_rev=entity.rev)
        _raise_errors(errors, "note")
        stored = await self._engine.get(entity_id)
        if stored is None or stored.kind != NOTE_KIND:
            raise ArchiveSessionStoreError("note disappeared after update")
        return self._note_from_entity(stored)

    async def revise_note(
        self,
        session_id: SessionId,
        note_id: NoteId,
        text: str,
        *,
        new_id: NoteId | None = None,
        author: NoteAuthor | str | None = None,
        owner: DynOwner | str | None = None,
        created_at: datetime | None = None,
    ) -> Note:
        target = await self.get_note(session_id, note_id, owner=owner)
        if target is None:
            raise ArchiveSessionStoreError(f"note {note_id!r} not found")
        if owner is not None and target.owner != DynOwner.coerce(owner):
            raise ArchiveSessionStoreError(f"note {note_id!r} belongs to another owner")
        now = created_at or self._clock()
        resolved_author = (
            target.author
            if author is None
            else (author if isinstance(author, NoteAuthor) else NoteAuthor(author))
        )
        replacement = Note(
            id=NoteId(str(new_id)) if new_id is not None else new_note_id(),
            session_id=session_id,
            text=text,
            created_at=now,
            updated_at=now,
            author=resolved_author,
            supersedes=target.id,
            owner=target.owner,
        )
        return await self.append_note(session_id, replacement)

    supersede_note = revise_note

    async def _note_entities(self, session_id: SessionId) -> list[Entity]:
        return [
            entity
            for entity in await self._engine.list()
            if entity.kind == NOTE_KIND
            and entity.deleted_at is None
            and _reference(entity, "hellen.session.note_session") == str(session_id)
        ]

    def _note_entity(
        self,
        note: Note,
        *,
        order: int,
        created_at: datetime,
        updated_at: datetime,
    ) -> Entity:
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.session.note_session": (ReferenceValue(target=EntityId(str(note.session_id))),),
            "hellen.session.note_text": (TextValue(value=note.text),),
            "hellen.session.note_owner": (TextValue(value=str(note.owner)),),
            "hellen.session.note_author": (CategoricalValue(value=note.author.value),),
            "hellen.session.note_order": (MeasurableValue(value=float(order)),),
            "hellen.session.note_created_at": (DateValue(value=_ms(created_at)),),
            "hellen.session.note_updated_at": (DateValue(value=_ms(updated_at)),),
        }
        if note.supersedes is not None:
            facets["hellen.session.note_supersedes"] = (
                ReferenceValue(target=EntityId(str(note.supersedes))),
            )
        actor = Actor.AGENT if note.author is NoteAuthor.AGENT else Actor.USER
        return Entity(
            id=EntityId(str(note.id)),
            kind=NOTE_KIND,
            provenance=Provenance(actor=actor, source="harness", at=created_at),
            capabilities=_EDITABLE,
            facets=facets,
            archive_id=self._engine.archive_id,
        )

    def _note_from_entity(self, entity: Entity) -> Note:
        session_text = _reference(entity, "hellen.session.note_session")
        text = _text(entity, "hellen.session.note_text")
        created_at = _date(entity, "hellen.session.note_created_at") or entity.provenance.at
        if session_text is None or text is None:
            raise ArchiveSessionStoreError(f"note {entity.id!r}: missing required axes")
        owner_text = _text(entity, "hellen.session.note_owner") or "shared"
        try:
            owner = DynOwner(owner_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"note {entity.id!r}: invalid owner") from error
        author_text = _categorical(entity, "hellen.session.note_author") or "user"
        try:
            author = NoteAuthor(author_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"note {entity.id!r}: invalid author") from error
        updated_at = _date(entity, "hellen.session.note_updated_at") or created_at
        supersedes_text = _reference(entity, "hellen.session.note_supersedes")
        return Note(
            id=NoteId(str(entity.id)),
            session_id=SessionId(session_text),
            text=text,
            created_at=created_at,
            updated_at=updated_at,
            author=author,
            supersedes=NoteId(supersedes_text) if supersedes_text is not None else None,
            owner=owner,
        )

    async def append_turn(self, turn: Turn) -> Turn:
        existing = await self.history(turn.session_id)
        if turn.exchange_id is not None:
            await self._ensure_exchange_owner(
                turn.session_id,
                turn.exchange_id,
                created_at=turn.created_at,
            )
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
            if _reference(entity, "hellen.session.turn_session") != str(session_id):
                continue
            indexed.append(
                (_number(entity, "hellen.session.turn_seq") or 0, self._turn_from_entity(entity))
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

    async def list_dyn(
        self,
        session_id: SessionId,
        *,
        owner: DynOwner | str | None = None,
    ) -> tuple[DynTurn, ...]:
        resolved_owner = None if owner is None else DynOwner.coerce(owner)
        entities = await self._engine.list()
        dyns: list[DynTurn] = []
        for entity in entities:
            if entity.kind != SUMMARY_KIND:
                continue
            if _categorical(entity, "hellen.session.summary_kind") != "dyn":
                continue
            if _reference(entity, "hellen.session.summary_session") != str(session_id):
                continue
            dyn = self._dyn_from_entity(entity)
            if resolved_owner is None or dyn.owner == resolved_owner:
                dyns.append(dyn)
        dyns.sort(key=lambda item: (item.created_at, str(item.id)))
        return tuple(dyns)

    async def append_steps(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        steps: Sequence[Step],
        *,
        created_at: datetime | None = None,
        exchange_id: str | None = None,
    ) -> tuple[Step, ...]:
        """Привязать шаги (tool/user_input) к session/turn как kind=hellen.session.step."""
        items = tuple(steps)
        if not items:
            return ()
        await self._validate_step_owner(
            session_id,
            turn_id,
            items,
            exchange_id=exchange_id,
        )
        now = created_at or self._clock()
        for step in items:
            if isinstance(step, UserInputStep):
                effective_exchange = exchange_id if exchange_id is not None else step.exchange_id
                if effective_exchange is not None:
                    await self._ensure_exchange_owner(
                        session_id,
                        effective_exchange,
                        created_at=now,
                    )
        existing = await self._step_entities(session_id)
        next_index = (
            max(
                (_number(entity, "hellen.session.step_index") or 0 for entity in existing),
                default=0,
            )
            + 1
        )
        saved: list[Step] = []
        for offset, step in enumerate(items):
            entity = self._step_entity(
                session_id,
                turn_id,
                step,
                index=next_index + offset,
                created_at=now,
                exchange_id=exchange_id,
            )
            context = _USER_CONTEXT if isinstance(step, UserInputStep) else _AGENT_CONTEXT
            errors = await self._engine.append(entity, context)
            _raise_errors(errors, "step")
            if isinstance(step, UserInputStep):
                stored = await self._engine.get(entity.id)
                if stored is None:
                    raise ArchiveSessionStoreError("user input step disappeared after write")
                saved.append(self._user_input_from_entity(stored))
            else:
                saved.append(step)
        return tuple(saved)

    async def append_user_input(
        self,
        session_id: SessionId | UserInputStep,
        turn_id: TurnId | UserInputStep | None = None,
        step: UserInputStep | None = None,
        *,
        exchange_id: str | None = None,
        created_at: datetime | None = None,
    ) -> UserInputStep:
        """Append immutable user_input step; session/turn ownership is enforced."""
        resolved_step = step
        resolved_session: SessionId | None
        resolved_turn: TurnId | None
        if isinstance(session_id, UserInputStep):
            if step is not None or turn_id is not None:
                raise ValueError("ambiguous append_user_input arguments")
            resolved_step = session_id
            resolved_session = session_id.session_id
            resolved_turn = session_id.turn_id
        else:
            resolved_session = session_id
            if isinstance(turn_id, UserInputStep):
                if resolved_step is not None:
                    raise ValueError("ambiguous append_user_input arguments")
                resolved_step = turn_id
                resolved_turn = turn_id.turn_id
            else:
                resolved_turn = turn_id
        if resolved_step is None:
            raise ValueError("append_user_input requires UserInputStep")
        if resolved_session is None:
            raise ValueError("append_user_input requires session_id")
        if resolved_turn is None:
            resolved_turn = resolved_step.turn_id
        if resolved_turn is None:
            raise ValueError("append_user_input requires turn_id")
        appended = await self.append_steps(
            resolved_session,
            resolved_turn,
            (resolved_step,),
            created_at=created_at,
            exchange_id=exchange_id,
        )
        result = appended[0]
        if not isinstance(result, UserInputStep):
            raise ArchiveSessionStoreError("user input step was not persisted")
        return result

    async def _ensure_exchange_owner(
        self,
        session_id: SessionId,
        exchange_id: str,
        *,
        created_at: datetime,
    ) -> None:
        exchange = await self._engine.get(EntityId(exchange_id))
        if exchange is not None:
            owner = _reference(exchange, "hellen.session.exchange_session")
            if exchange.kind != EXCHANGE_KIND or owner != str(session_id):
                raise ArchiveSessionStoreError(
                    f"exchange {exchange_id!r} is not owned by session {session_id!r}"
                )
            return
        entity = Entity(
            id=EntityId(exchange_id),
            kind=EXCHANGE_KIND,
            provenance=Provenance(actor=Actor.USER, source="harness", at=created_at),
            capabilities=_EDITABLE,
            facets={
                "hellen.session.exchange_session": (
                    ReferenceValue(target=EntityId(str(session_id))),
                ),
                "hellen.session.exchange_branch": (TextValue(value="0"),),
                "hellen.session.exchange_created_at": (DateValue(value=_ms(created_at)),),
            },
        )
        errors = await self._engine.append(entity, _USER_CONTEXT)
        _raise_errors(errors, "exchange")

    async def append_input_step(
        self,
        session_id: SessionId | UserInputStep,
        turn_id: TurnId | UserInputStep | None = None,
        step: UserInputStep | None = None,
        *,
        exchange_id: str | None = None,
        created_at: datetime | None = None,
    ) -> UserInputStep:
        return await self.append_user_input(
            session_id,
            turn_id,
            step,
            exchange_id=exchange_id,
            created_at=created_at,
        )

    async def list_inputs(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[UserInputStep, ...]:
        return await self.list_user_inputs(session_id, turn_id=turn_id)

    async def list_steps(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
        kind: StepKind | None = None,
    ) -> tuple[Step, ...]:
        entities = await self._step_entities(session_id)
        if turn_id is not None:
            entities = [
                entity
                for entity in entities
                if _reference(entity, "hellen.session.step_turn") == str(turn_id)
            ]
        if kind is not None:
            entities = [
                entity
                for entity in entities
                if (_categorical(entity, "hellen.session.step_kind") or StepKind.TOOL_CALL.value)
                == kind.value
            ]
        indexed = [
            (
                _number(entity, "hellen.session.step_index") or 0,
                entity.provenance.at,
                str(entity.id),
                self._step_from_entity(entity),
            )
            for entity in entities
        ]
        indexed.sort(key=lambda item: (item[0], item[1], item[2]))
        return tuple(item[3] for item in indexed)

    async def list_user_inputs(
        self,
        session_id: SessionId,
        *,
        turn_id: TurnId | None = None,
    ) -> tuple[UserInputStep, ...]:
        steps = await self.list_steps(session_id, turn_id=turn_id)
        return tuple(step for step in steps if isinstance(step, UserInputStep))

    async def _validate_step_owner(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        steps: tuple[Step, ...],
        *,
        exchange_id: str | None,
    ) -> None:
        user_inputs = [step for step in steps if isinstance(step, UserInputStep)]
        if not user_inputs:
            return
        session = await self.get_session(session_id)
        if session is None:
            raise ArchiveSessionStoreError(f"user input owner session {session_id!r} not found")
        history = await self.history(session_id)
        if all(turn.id != turn_id for turn in history):
            raise ArchiveSessionStoreError(
                f"user input owner turn {turn_id!r} not found in session {session_id!r}"
            )
        existing = await self.list_user_inputs(session_id, turn_id=turn_id)
        seen_messages = {item.message_id for item in existing}
        seen_inbox = {item.inbox_id for item in existing if item.inbox_id is not None}
        for step in user_inputs:
            if step.session_id is not None and step.session_id != session_id:
                raise ArchiveSessionStoreError(
                    "user input step session_id does not match owner session"
                )
            if step.turn_id is not None and step.turn_id != turn_id:
                raise ArchiveSessionStoreError("user input step turn_id does not match owner turn")
            if (
                exchange_id is not None
                and step.exchange_id is not None
                and exchange_id != step.exchange_id
            ):
                raise ValueError("user input exchange_id conflicts with argument")
            if step.message_id in seen_messages:
                raise ArchiveSessionStoreError(
                    f"duplicate user input message_id {step.message_id!r} in turn"
                )
            if step.inbox_id is not None and step.inbox_id in seen_inbox:
                raise ArchiveSessionStoreError(
                    f"duplicate user input inbox_id {step.inbox_id!r} in turn"
                )
            seen_messages.add(step.message_id)
            if step.inbox_id is not None:
                seen_inbox.add(step.inbox_id)

    async def _step_entities(self, session_id: SessionId) -> list[Entity]:
        return [
            entity
            for entity in await self._engine.list()
            if entity.kind == STEP_KIND
            and _reference(entity, "hellen.session.step_session") == str(session_id)
        ]

    def _step_entity(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        step: Step,
        *,
        index: int,
        created_at: datetime,
        exchange_id: str | None = None,
    ) -> Entity:
        if isinstance(step, UserInputStep):
            return self._user_input_entity(
                session_id,
                turn_id,
                step,
                index=index,
                created_at=created_at,
                exchange_id=exchange_id,
            )
        call = step.tool_call
        result = step.tool_result
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.session.step_session": (ReferenceValue(target=EntityId(str(session_id))),),
            "hellen.session.step_turn": (ReferenceValue(target=EntityId(str(turn_id))),),
            "hellen.session.step_index": (MeasurableValue(value=float(index)),),
            "hellen.session.step_iteration": (MeasurableValue(value=float(step.iteration)),),
            "hellen.session.step_kind": (CategoricalValue(value=step.kind.value),),
            "hellen.session.step_call_id": (TextValue(value=call.id),),
            "hellen.session.step_tool": (TextValue(value=call.name),),
            "hellen.session.step_input": (TextValue(value=_json(call.arguments)),),
            "hellen.session.step_input_format": (TextValue(value="json"),),
            "hellen.session.step_ok": (CategoricalValue(value="true" if result.ok else "false"),),
            "hellen.session.step_output": (TextValue(value=_json(result.output)),),
            "hellen.session.step_created_at": (DateValue(value=_ms(created_at)),),
        }
        if result.call_id:
            facets["hellen.session.step_result_call_id"] = (TextValue(value=result.call_id),)
        if result.name:
            facets["hellen.session.step_result_name"] = (TextValue(value=result.name),)
        if result.error:
            facets["hellen.session.step_error"] = (TextValue(value=result.error),)
        if step.model_text.strip():
            facets["hellen.session.step_model_text"] = (TextValue(value=step.model_text),)
        facets["hellen.session.step_description_source"] = (
            CategoricalValue(value=step.description_source.value),
        )
        facets["hellen.session.step_status"] = (CategoricalValue(value=result.status.value),)
        if result.error_code is not None:
            facets["hellen.session.step_error_code"] = (TextValue(value=result.error_code),)
        if step.description is not None:
            facets["hellen.session.step_description"] = (TextValue(value=step.description),)
        return Entity(
            id=EntityId(f"step_{uuid4().hex}"),
            kind=STEP_KIND,
            provenance=Provenance(actor=Actor.AGENT, source="harness", at=created_at),
            capabilities=_EDITABLE,
            facets=facets,
            archive_id=self._engine.archive_id,
        )

    def _user_input_entity(
        self,
        session_id: SessionId,
        turn_id: TurnId,
        step: UserInputStep,
        *,
        index: int,
        created_at: datetime,
        exchange_id: str | None,
    ) -> Entity:
        effective_exchange = exchange_id if exchange_id is not None else step.exchange_id
        if step.input is not None:
            input_text = _json(step.input)
            input_format = "json"
        elif step.text is not None and step.text.strip():
            input_text = step.text
            input_format = "text"
        else:
            input_text = "{}"
            input_format = "json"
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.session.step_session": (ReferenceValue(target=EntityId(str(session_id))),),
            "hellen.session.step_turn": (ReferenceValue(target=EntityId(str(turn_id))),),
            "hellen.session.step_index": (MeasurableValue(value=float(index)),),
            "hellen.session.step_iteration": (MeasurableValue(value=float(step.iteration)),),
            "hellen.session.step_kind": (CategoricalValue(value=step.kind.value),),
            "hellen.session.step_actor": (CategoricalValue(value=step.actor.value),),
            "hellen.session.step_message_id": (TextValue(value=step.message_id),),
            "hellen.session.step_input": (TextValue(value=input_text),),
            "hellen.session.step_input_format": (TextValue(value=input_format),),
            "hellen.session.step_input_status": (CategoricalValue(value=step.status.value),),
            "hellen.session.step_created_at": (DateValue(value=_ms(created_at)),),
        }
        if effective_exchange is not None:
            facets["hellen.session.step_exchange"] = (
                ReferenceValue(target=EntityId(effective_exchange)),
            )
        if step.inbox_id is not None:
            facets["hellen.session.step_inbox_id"] = (TextValue(value=step.inbox_id),)
        if step.attachments:
            facets["hellen.session.step_attachments"] = (
                TextValue(
                    value=_json(
                        [
                            {
                                "sha256": ref.sha256,
                                "media_type": ref.media_type,
                                "size": ref.size,
                            }
                            for ref in step.attachments
                        ]
                    )
                ),
            )
        return Entity(
            id=EntityId(f"step_{uuid4().hex}"),
            kind=STEP_KIND,
            provenance=Provenance(actor=Actor.USER, source="harness", at=created_at),
            capabilities=_EDITABLE,
            facets=facets,
            archive_id=self._engine.archive_id,
        )

    def _step_from_entity(self, entity: Entity) -> Step:
        kind_text = _categorical(entity, "hellen.session.step_kind") or StepKind.TOOL_CALL.value
        try:
            kind = StepKind(kind_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"step {entity.id!r}: invalid step_kind") from error
        if kind is StepKind.USER_INPUT:
            return self._user_input_from_entity(entity)
        call_id = _text(entity, "hellen.session.step_call_id")
        tool = _text(entity, "hellen.session.step_tool")
        input_text = _text(entity, "hellen.session.step_input")
        output_text = _text(entity, "hellen.session.step_output")
        created_at = _date(entity, "hellen.session.step_created_at")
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
        ok = (_categorical(entity, "hellen.session.step_ok") or "false") == "true"
        status_text = _categorical(entity, "hellen.session.step_status") or "ok"
        try:
            result_status = ToolResultStatus(status_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"step {entity.id!r}: invalid status") from error
        result = ToolResult(
            call_id=_text(entity, "hellen.session.step_result_call_id") or call_id,
            name=_text(entity, "hellen.session.step_result_name") or tool,
            ok=ok,
            output=output,
            error=_text(entity, "hellen.session.step_error"),
            status=result_status,
            error_code=_text(entity, "hellen.session.step_error_code"),
        )
        description = _text(entity, "hellen.session.step_description")
        source_text = _categorical(entity, "hellen.session.step_description_source") or "none"
        try:
            description_source = DescriptionSource(source_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(
                f"step {entity.id!r}: invalid description_source"
            ) from error
        call_description = description if description_source is DescriptionSource.AGENT else None
        return ToolStep(
            iteration=_number(entity, "hellen.session.step_iteration") or 1,
            tool_call=ToolCall(
                id=call_id,
                name=tool,
                arguments=arguments,
                description=call_description,
            ),
            tool_result=result,
            model_text=_text(entity, "hellen.session.step_model_text") or "",
            description=description,
            description_source=description_source,
            kind=kind,
        )

    def _user_input_from_entity(self, entity: Entity) -> UserInputStep:
        message_id = _text(entity, "hellen.session.step_message_id")
        input_text = _text(entity, "hellen.session.step_input")
        created_at = _date(entity, "hellen.session.step_created_at")
        if message_id is None or input_text is None or created_at is None:
            raise ArchiveSessionStoreError(f"step {entity.id!r}: missing required axes")
        actor_text = _categorical(entity, "hellen.session.step_actor") or "user"
        try:
            actor = Actor(actor_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"step {entity.id!r}: invalid actor") from error
        status_text = (
            _categorical(entity, "hellen.session.step_input_status")
            or UserInputStatus.DELIVERED.value
        )
        try:
            status = UserInputStatus(status_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"step {entity.id!r}: invalid input status") from error
        input_format = _text(entity, "hellen.session.step_input_format") or "text"
        attachments = _attachments_from_text(_text(entity, "hellen.session.step_attachments"))
        text: str | None = None
        parsed_input: Any = None
        if input_format == "json":
            try:
                candidate = json.loads(input_text)
            except json.JSONDecodeError as error:
                raise ArchiveSessionStoreError(
                    f"step {entity.id!r}: invalid JSON payload"
                ) from error
            if not (candidate == {} and attachments):
                parsed_input = candidate
        elif input_format == "text":
            if input_text:
                text = input_text
        else:
            raise ArchiveSessionStoreError(
                f"step {entity.id!r}: invalid input format {input_format!r}"
            )
        session_text = _reference(entity, "hellen.session.step_session")
        turn_text = _reference(entity, "hellen.session.step_turn")
        exchange_text = _reference(entity, "hellen.session.step_exchange")
        return UserInputStep(
            message_id=message_id,
            text=text,
            inbox_id=_text(entity, "hellen.session.step_inbox_id"),
            attachments=attachments,
            input=parsed_input,
            actor=actor,
            status=status,
            iteration=_number(entity, "hellen.session.step_iteration") or 1,
            kind=StepKind.USER_INPUT,
            session_id=SessionId(session_text) if session_text is not None else None,
            turn_id=TurnId(turn_text) if turn_text is not None else None,
            exchange_id=exchange_text,
        )

    def _session_entity(self, session: Session) -> Entity:
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.session.session_role": (TextValue(value=session.role),),
            "hellen.session.session_context_mode": (
                CategoricalValue(value=session.context_mode.value),
            ),
            "hellen.session.session_created_at": (DateValue(value=_ms(session.created_at)),),
            "hellen.session.session_updated_at": (DateValue(value=_ms(self._clock())),),
            "hellen.session.session_pinned": (
                CategoricalValue(value="true" if session.pinned else "false"),
            ),
        }
        if session.cwd is not None:
            facets["hellen.session.session_cwd"] = (TextValue(value=session.cwd),)
        if session.topic_id is not None:
            facets["hellen.session.session_topic"] = (
                ReferenceValue(target=EntityId(str(session.topic_id))),
            )
        if session.pin_order is not None:
            facets["hellen.session.session_pin_order"] = (
                MeasurableValue(value=float(session.pin_order)),
            )
        if session.project:
            facets["hellen.session.session_project"] = (TextValue(value=session.project),)
        if session.parent_session is not None:
            facets["hellen.session.session_parent"] = (
                ReferenceValue(target=EntityId(str(session.parent_session))),
            )
        if session.role_rev is not None:
            facets["hellen.session.session_role_rev"] = (
                MeasurableValue(value=float(session.role_rev)),
            )
        if session.profile is not None:
            facets["hellen.session.session_profile"] = (
                TextValue(value=_json(_profile_data(session.profile))),
            )
        if session.budget is not None:
            for axis, value in (
                ("hellen.session.session_budget_turns", session.budget.turns),
                ("hellen.session.session_budget_tokens_in", session.budget.tokens_in),
                ("hellen.session.session_budget_minutes", session.budget.minutes),
            ):
                if value is not None:
                    facets[axis] = (MeasurableValue(value=float(value)),)
        return Entity(
            id=EntityId(str(session.id)),
            kind=SESSION_KIND,
            provenance=Provenance(actor=Actor.USER, source="harness", at=session.created_at),
            capabilities=_EDITABLE,
            facets=facets,
            archive_id=self._engine.archive_id,
        )

    def _session_from_entity(self, entity: Entity) -> Session:
        role = _text(entity, "hellen.session.session_role")
        cwd = _text(entity, "hellen.session.session_cwd")
        if cwd is not None and not cwd.strip():
            cwd = None
        created_at = _date(entity, "hellen.session.session_created_at")
        if role is None or created_at is None:
            raise ArchiveSessionStoreError(f"session {entity.id!r}: missing required axes")
        mode = (
            _categorical(entity, "hellen.session.session_context_mode") or ContextMode.DYNAMIC.value
        )
        budget_values = {
            "turns": _number(entity, "hellen.session.session_budget_turns"),
            "tokens_in": _number(entity, "hellen.session.session_budget_tokens_in"),
            "minutes": _number(entity, "hellen.session.session_budget_minutes"),
        }
        budget = (
            Budget(**budget_values)
            if any(value is not None for value in budget_values.values())
            else None
        )
        parent_text = _reference(entity, "hellen.session.session_parent")
        topic_text = _reference(entity, "hellen.session.session_topic")
        pinned = (_categorical(entity, "hellen.session.session_pinned") or "false") == "true"
        return Session(
            id=SessionId(str(entity.id)),
            role=role,
            cwd=cwd,
            project=_text(entity, "hellen.session.session_project"),
            context_mode=ContextMode(mode),
            parent_session=SessionId(parent_text) if parent_text is not None else None,
            role_rev=_number(entity, "hellen.session.session_role_rev"),
            budget=budget,
            created_at=created_at,
            profile=_profile_from_text(_text(entity, "hellen.session.session_profile")),
            topic_id=SessionTopicId(topic_text) if topic_text is not None else None,
            pinned=pinned,
            pin_order=_number(entity, "hellen.session.session_pin_order"),
        )

    def _turn_entity(self, turn: Turn, *, seq: int) -> Entity:
        author = turn.author.value
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.session.turn_session": (ReferenceValue(target=EntityId(str(turn.session_id))),),
            "hellen.session.turn_author": (CategoricalValue(value=author),),
            "hellen.session.turn_seq": (MeasurableValue(value=float(seq)),),
            "hellen.session.turn_branch": (TextValue(value=str(turn.branch)),),
            "hellen.session.turn_created_at": (DateValue(value=_ms(turn.created_at)),),
        }
        if turn.text.strip():
            facets["hellen.session.turn_text"] = (TextValue(value=turn.text),)
        if turn.parent_id is not None:
            facets["hellen.session.turn_parent"] = (
                ReferenceValue(target=EntityId(str(turn.parent_id))),
            )
        if turn.frame_id is not None:
            facets["hellen.session.turn_frame_id"] = (TextValue(value=turn.frame_id),)
        if turn.attachments:
            facets["hellen.session.turn_attachments"] = (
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
        facets["hellen.session.turn_status"] = (CategoricalValue(value=turn.status.value),)
        assert turn.kind is not None
        facets["hellen.session.turn_kind"] = (CategoricalValue(value=turn.kind.value),)
        facets["hellen.session.turn_owner"] = (TextValue(value=str(turn.owner)),)
        if turn.sender_participant_id is not None:
            facets["hellen.session.turn_sender_participant_id"] = (
                TextValue(value=turn.sender_participant_id),
            )
        if turn.target_participant_id is not None:
            facets["hellen.session.turn_target_participant_id"] = (
                TextValue(value=turn.target_participant_id),
            )
        if turn.exchange_id is not None:
            facets["hellen.session.turn_exchange"] = (
                ReferenceValue(target=EntityId(turn.exchange_id)),
            )
        if turn.finish_reason is not None:
            facets["hellen.session.turn_finish_reason"] = (
                CategoricalValue(value=turn.finish_reason.value),
            )
        if turn.error_code is not None:
            facets["hellen.session.turn_error_code"] = (TextValue(value=turn.error_code),)
        actor = Actor.USER if turn.author is TurnAuthor.USER else Actor.AGENT
        return Entity(
            id=EntityId(str(turn.id)),
            kind=TURN_KIND,
            provenance=Provenance(actor=actor, source="harness", at=turn.created_at),
            capabilities=_EDITABLE,
            facets=facets,
            archive_id=self._engine.archive_id,
        )

    def _turn_from_entity(self, entity: Entity) -> Turn:
        session_text = _reference(entity, "hellen.session.turn_session")
        author = _categorical(entity, "hellen.session.turn_author")
        created_at = _date(entity, "hellen.session.turn_created_at")
        status_text = (
            _categorical(entity, "hellen.session.turn_status") or TurnStatus.COMPLETE.value
        )
        try:
            status = TurnStatus(status_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"turn {entity.id!r}: invalid status") from error
        text = _text(entity, "hellen.session.turn_text")
        if text is None:
            if status is TurnStatus.COMPLETE:
                raise ArchiveSessionStoreError(f"turn {entity.id!r}: missing required axes")
            text = ""
        if session_text is None or author is None or created_at is None:
            raise ArchiveSessionStoreError(f"turn {entity.id!r}: missing required axes")
        branch_text = _text(entity, "hellen.session.turn_branch") or "0"
        parent_text = _reference(entity, "hellen.session.turn_parent")
        default_kind = "user_message" if author == TurnAuthor.USER.value else "agent_run"
        kind_text = _categorical(entity, "hellen.session.turn_kind") or default_kind
        try:
            kind = TurnKind(kind_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"turn {entity.id!r}: invalid kind") from error
        owner_text = _text(entity, "hellen.session.turn_owner") or "shared"
        try:
            owner = DynOwner(owner_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"turn {entity.id!r}: invalid owner") from error
        default_sender = "user" if author == TurnAuthor.USER.value else "agent"
        sender_participant_id = (
            _text(entity, "hellen.session.turn_sender_participant_id") or default_sender
        )
        target_participant_id = _text(entity, "hellen.session.turn_target_participant_id")
        exchange_id = _reference(entity, "hellen.session.turn_exchange")
        finish_text = _categorical(entity, "hellen.session.turn_finish_reason")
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
            frame_id=_text(entity, "hellen.session.turn_frame_id"),
            attachments=_attachments_from_text(_text(entity, "hellen.session.turn_attachments")),
            status=status,
            finish_reason=finish_reason,
            error_code=_text(entity, "hellen.session.turn_error_code"),
            kind=kind,
            owner=owner,
            sender_participant_id=sender_participant_id,
            target_participant_id=target_participant_id,
            exchange_id=exchange_id,
        )

    def _dyn_entity(self, dyn: DynTurn) -> Entity:
        facets: dict[str, tuple[FacetValue, ...]] = {
            "hellen.session.summary_kind": (CategoricalValue(value="dyn"),),
            "hellen.session.summary_owner": (TextValue(value=str(dyn.owner)),),
            "hellen.session.summary_session": (
                ReferenceValue(target=EntityId(str(dyn.session_id))),
            ),
            "hellen.session.summary_covers": (
                ReferenceValue(target=EntityId(str(dyn.static_turn_id))),
            ),
            "hellen.session.summary_covers_from": (MeasurableValue(value=float(dyn.covers_from)),),
            "hellen.session.summary_covers_to": (MeasurableValue(value=float(dyn.covers_to)),),
            "hellen.session.summary_text": (TextValue(value=dyn.text),),
            "hellen.session.summary_author": (CategoricalValue(value=dyn.author.value),),
            "hellen.session.summary_created_at": (DateValue(value=_ms(dyn.created_at)),),
            "hellen.session.summary_start_turn": (
                ReferenceValue(target=EntityId(str(dyn.start_turn))),
            ),
            "hellen.session.summary_end_turn": (
                ReferenceValue(target=EntityId(str(dyn.end_turn))),
            ),
            "hellen.session.summary_status": (CategoricalValue(value=dyn.status.value),),
        }
        if dyn.supersedes is not None:
            facets["hellen.session.summary_supersedes"] = (
                ReferenceValue(target=EntityId(str(dyn.supersedes))),
            )
        if dyn.dyn_parent is not None:
            facets["hellen.session.summary_dyn_parent"] = (
                ReferenceValue(target=EntityId(str(dyn.dyn_parent))),
            )
        if dyn.source is not None:
            facets["hellen.session.summary_source"] = (TextValue(value=dyn.source),)
        if dyn.usage is not None:
            facets["hellen.session.summary_usage_prompt_tokens"] = (
                MeasurableValue(value=float(dyn.usage.prompt_tokens)),
            )
            facets["hellen.session.summary_usage_completion_tokens"] = (
                MeasurableValue(value=float(dyn.usage.completion_tokens)),
            )
            facets["hellen.session.summary_usage_total_tokens"] = (
                MeasurableValue(value=float(dyn.usage.total_tokens)),
            )
        return Entity(
            id=EntityId(str(dyn.id)),
            kind=SUMMARY_KIND,
            provenance=Provenance(actor=Actor.AGENT, source="harness", at=dyn.created_at),
            capabilities=_EDITABLE,
            facets=facets,
            archive_id=self._engine.archive_id,
        )

    def _dyn_from_entity(self, entity: Entity) -> DynTurn:
        session_text = _reference(entity, "hellen.session.summary_session")
        static_text = _reference(entity, "hellen.session.summary_covers")
        text = _text(entity, "hellen.session.summary_text")
        author = _categorical(entity, "hellen.session.summary_author")
        created_at = _date(entity, "hellen.session.summary_created_at")
        if (
            session_text is None
            or static_text is None
            or text is None
            or author is None
            or created_at is None
        ):
            raise ArchiveSessionStoreError(f"dyn {entity.id!r}: missing required axes")
        start_text = _reference(entity, "hellen.session.summary_start_turn")
        end_text = _reference(entity, "hellen.session.summary_end_turn")
        status_text = (
            _categorical(entity, "hellen.session.summary_status") or DynStatus.ACTIVE.value
        )
        try:
            status = DynStatus(status_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"dyn {entity.id!r}: invalid status") from error
        owner_text = _text(entity, "hellen.session.summary_owner") or "shared"
        try:
            owner = DynOwner(owner_text)
        except ValueError as error:
            raise ArchiveSessionStoreError(f"dyn {entity.id!r}: invalid owner") from error
        source = _text(entity, "hellen.session.summary_source")
        usage: TokenUsage | None = None
        prompt_tokens = _number(entity, "hellen.session.summary_usage_prompt_tokens")
        completion_tokens = _number(entity, "hellen.session.summary_usage_completion_tokens")
        total_tokens = _number(entity, "hellen.session.summary_usage_total_tokens")
        if prompt_tokens is not None or completion_tokens is not None or total_tokens is not None:
            prompt_value = prompt_tokens or 0
            completion_value = completion_tokens or 0
            total_value = (
                total_tokens if total_tokens is not None else (prompt_value + completion_value)
            )
            usage = TokenUsage(
                prompt_tokens=prompt_value,
                completion_tokens=completion_value,
                total_tokens=total_value,
            )
        return DynTurn(
            id=DynId(str(entity.id)),
            session_id=SessionId(session_text),
            static_turn_id=TurnId(static_text),
            covers_from=_number(entity, "hellen.session.summary_covers_from") or 0,
            covers_to=_number(entity, "hellen.session.summary_covers_to") or 0,
            text=text,
            author=DynAuthor(author),
            created_at=created_at,
            supersedes=(
                DynId(supersedes)
                if (supersedes := _reference(entity, "hellen.session.summary_supersedes"))
                is not None
                else None
            ),
            dyn_parent=(
                DynId(parent)
                if (parent := _reference(entity, "hellen.session.summary_dyn_parent")) is not None
                else None
            ),
            start_turn_id=TurnId(start_text) if start_text is not None else TurnId(static_text),
            end_turn_id=TurnId(end_text) if end_text is not None else TurnId(static_text),
            status=status,
            owner=owner,
            source=source,
            usage=usage,
        )


_SENSITIVE_PARTICIPANT_PARTS = (
    "secret",
    "token",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "authorization",
    "credential",
    "private_key",
)


def _safe_participant_metadata_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 8:
        return "<truncated>"
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("participant metadata keys must be non-empty strings")
            lowered = key.lower()
            if lowered == "key" or any(part in lowered for part in _SENSITIVE_PARTICIPANT_PARTS):
                result[key] = "<redacted>"
            else:
                result[key] = _safe_participant_metadata_value(item, depth=depth + 1)
        return result
    if isinstance(value, list | tuple):
        return [_safe_participant_metadata_value(item, depth=depth + 1) for item in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise ValueError("participant metadata must be JSON-safe")


def _safe_participant_metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("participant metadata must be an object")
    sanitized = _safe_participant_metadata_value(value)
    assert isinstance(sanitized, dict)
    try:
        json.dumps(sanitized, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("participant metadata must be JSON-serializable") from error
    return sanitized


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
