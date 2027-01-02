"""tau/psi: session topics/pinning backend tests (CRUD, moves, pins, isolation, reopen)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.alpha import (
    ArchiveActor,
    ArchiveScope,
    CommandContext,
)
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_axis.psi.contracts.alpha import (
    Actor,
    CategoricalValue,
    DateValue,
    Entity,
    EntityId,
    Kind,
    MeasurableValue,
    Provenance,
    TextValue,
)
from hellen_storage.psi.contracts.alpha import IStorageEngine
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import (
    ArchiveSessionStore,
    ArchiveSessionStoreError,
)
from hellen_harness.psi.contracts.alpha import (
    ContextMode,
    Participant,
    ParticipantKind,
    Session,
    SessionId,
    SessionTopic,
    SessionTopicId,
    TopicId,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
WRITER = CommandContext(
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


def _storage(backend: str, tmp_path: Path) -> IStorageEngine:
    if backend == "memory":
        return StorageResolver().make_memory_storage()
    return StorageResolver().make_json_storage(tmp_path / "storage")


def _engine(
    storage: IStorageEngine,
    *,
    archive_id: str = "legacy",
) -> ArchiveEngine:
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    return ArchiveEngine(registry, StorageAdapter(storage), archive_id=archive_id)


def _store(
    storage: IStorageEngine,
    *,
    archive_id: str = "legacy",
    clock_time: datetime = NOW,
) -> tuple[ArchiveSessionStore, ArchiveEngine]:
    engine = _engine(storage, archive_id=archive_id)
    return ArchiveSessionStore(engine, clock=lambda: clock_time), engine


def _topic(
    topic_id: str,
    title: str,
    *,
    created_at: datetime = NOW,
    **kwargs: Any,
) -> SessionTopic:
    return SessionTopic(
        id=SessionTopicId(topic_id),
        title=title,
        created_at=created_at,
        **kwargs,
    )


def _session(
    session_id: str,
    *,
    created_at: datetime = NOW,
    topic_id: SessionTopicId | None = None,
    pinned: bool = False,
    pin_order: int | None = None,
    participants: tuple[Participant, ...] = (),
) -> Session:
    return Session(
        id=SessionId(session_id),
        role="role-dev",
        cwd="/work",
        project="book",
        context_mode=ContextMode.DYNAMIC,
        created_at=created_at,
        topic_id=topic_id,
        pinned=pinned,
        pin_order=pin_order,
        participants=participants,
    )


def test_session_topic_dto_and_validation() -> None:
    topic = SessionTopic(
        id=SessionTopicId("t-1"),
        title="  Work  ",
        description="  Important  ",
        icon="briefcase",
        color="#ff0000",
        pinned=True,
        pin_order=0,
        order=2,
        created_at=NOW,
    )
    assert topic.id == TopicId("t-1")
    assert topic.title == "Work"
    assert topic.description == "Important"
    assert topic.updated_at == NOW

    invalid_cases: list[dict[str, Any]] = [
        {"id": "", "title": "x"},
        {"id": "  ", "title": "x"},
        {"id": " t ", "title": "x"},
        {"id": "t", "title": ""},
        {"id": "t", "title": "   "},
        {"id": "t", "title": 1},
        {"id": "t", "title": "x", "description": 1},
        {"id": "t", "title": "x", "icon": 1},
        {"id": "t", "title": "x", "color": 1},
        {"id": "t", "title": "x", "pinned": 1},
        {"id": "t", "title": "x", "pin_order": -1},
        {"id": "t", "title": "x", "pin_order": True},
        {"id": "t", "title": "x", "pin_order": "1"},
        {"id": "t", "title": "x", "order": -1},
        {"id": "t", "title": "x", "order": False},
        {"id": "t", "title": "x", "created_at": "now"},
        {"id": "t", "title": "x", "created_at": datetime(2026, 1, 1)},
        {"id": "t", "title": "x", "updated_at": datetime(2026, 1, 2)},
    ]
    for kwargs in invalid_cases:
        with pytest.raises(ValueError):
            SessionTopic(**kwargs)

    # Session DTO validates new optional fields.
    invalid_session_cases: list[dict[str, Any]] = [
        {"topic_id": ""},
        {"topic_id": "  "},
        {"topic_id": " t "},
        {"pinned": 1},
        {"pin_order": -1},
        {"pin_order": True},
        {"pin_order": "1"},
    ]
    for kwargs in invalid_session_cases:
        with pytest.raises(ValueError):
            Session(
                id=SessionId("s"),
                role="role",
                cwd="/work",
                created_at=NOW,
                **kwargs,
            )


async def test_topics_crud_and_ordering() -> None:
    store, engine = _store(_storage("memory", Path("/tmp/noop")))
    await store.ensure_schema()
    topic_a = await store.create_topic(
        _topic(
            "t-a",
            "Alpha",
            description="First",
            icon="a",
            color="#111",
            pinned=True,
            pin_order=1,
            order=2,
            created_at=NOW,
        )
    )
    topic_b = await store.create_topic(
        _topic("t-b", "Beta", order=1, created_at=NOW + timedelta(seconds=1))
    )
    topic_c = await store.create_topic(
        title="Gamma", topic_id="t-c", created_at=NOW + timedelta(seconds=2)
    )
    assert topic_a.title == "Alpha"
    assert topic_b.title == "Beta"
    assert topic_c.id == TopicId("t-c")
    assert (await store.get_topic(TopicId("t-a"))) == topic_a
    assert await store.get_topic("missing") is None

    # Pinned topics first by pin_order, then unpinned by order/updated.
    topics = await store.list_topics()
    assert [item.id for item in topics] == ["t-a", "t-b", "t-c"]
    await store.pin_topic("t-c", pin_order=0)
    topics = await store.list_topics()
    assert [item.id for item in topics] == ["t-c", "t-a", "t-b"]
    await store.unpin_topic("t-a")
    topics = await store.list_topics()
    assert [item.id for item in topics] == ["t-c", "t-b", "t-a"]
    assert [item.id for item in await store.list_topics()] == ["t-c", "t-b", "t-a"]

    # Update fields and optional clearing.
    updated = await store.update_topic(
        "t-b",
        title="Beta Renamed",
        description="Desc",
        icon="b",
        color="#222",
        order=5,
        pinned=True,
        pin_order=2,
    )
    assert updated.title == "Beta Renamed"
    assert updated.description == "Desc"
    assert updated.icon == "b"
    assert updated.color == "#222"
    assert updated.order == 5
    assert updated.pinned is True
    assert updated.pin_order == 2
    assert updated.updated_at is not None and updated.updated_at >= NOW
    reloaded = await store.get_topic(TopicId("t-b"))
    assert reloaded == updated
    cleared = await store.update_topic(
        "t-b",
        description=None,
        icon=None,
        color=None,
        pin_order=None,
    )
    assert cleared.description is None
    assert cleared.icon is None
    assert cleared.color is None
    assert cleared.pin_order is None
    assert (await store.get_topic("t-b")) == cleared

    # Full-DTO update form.
    dto_updated = await store.update_topic(
        _topic(
            "t-a",
            "Alpha DTO",
            description="DTO",
            order=3,
            created_at=NOW,
        )
    )
    assert dto_updated.title == "Alpha DTO"
    assert dto_updated.order == 3
    assert dto_updated.created_at == NOW
    assert (await store.get_topic("t-a")) == dto_updated

    # Duplicate / missing / validation failures.
    with pytest.raises(ArchiveSessionStoreError):
        await store.create_topic(_topic("t-a", "Duplicate"))
    with pytest.raises(ArchiveSessionStoreError):
        await store.update_topic("missing", title="x")
    with pytest.raises(ValueError):
        await store.create_topic()
    with pytest.raises(ValueError):
        await store.update_topic("t-a", title="")
    with pytest.raises(ValueError):
        await store.update_topic("t-a", pinned="yes")
    with pytest.raises(ValueError):
        await store.pin_topic("t-a", pin_order=-1)
    with pytest.raises(ValueError):
        await store.update_topic("t-a", pin_order=True)
    with pytest.raises(ArchiveSessionStoreError):
        await store.pin_topic("missing")
    with pytest.raises(ArchiveSessionStoreError):
        await store.unpin_topic("missing")
    # Topic entity kind/axes persisted.
    topic_entity = await engine.get(EntityId("t-a"))
    assert topic_entity is not None
    assert str(topic_entity.kind) == "hellen.session.topic"
    assert topic_entity.facets["hellen.session.topic_title"] == (TextValue(value="Alpha DTO"),)
    assert topic_entity.facets["hellen.session.topic_pinned"] == (CategoricalValue(value="false"),)
    assert topic_entity.facets["hellen.session.topic_order"] == (MeasurableValue(value=3.0),)


async def test_move_session_topics_unsorted_and_preserve_fields() -> None:
    store, _engine = _store(_storage("memory", Path("/tmp/noop")))
    await store.ensure_schema()
    topic_a = await store.create_topic(_topic("t-a", "A"))
    topic_b = await store.create_topic(_topic("t-b", "B"))
    participant = Participant(
        participant_id="user",
        session_id=SessionId("s-1"),
        kind=ParticipantKind.USER,
        display_name="User",
    )
    s1 = await store.create_session(
        _session("s-1", topic_id=topic_a.id, participants=(participant,))
    )
    s2 = await store.create_session(_session("s-2"))
    s3 = await store.create_session(_session("s-3", pinned=True, pin_order=3))
    assert s1.topic_id == topic_a.id
    assert s1.pinned is False
    assert s2.topic_id is None
    assert s3.topic_id is None and s3.pinned is True and s3.pin_order == 3

    # By topic/unsorted.
    assert [item.id for item in await store.list_sessions_by_topic(topic_a.id)] == ["s-1"]
    assert [item.id for item in await store.list_sessions_by_topic(topic_b.id)] == []
    assert [item.id for item in await store.list_unsorted_sessions()] == ["s-3", "s-2"]
    assert [item.id for item in await store.list_sessions(unsorted=True)] == ["s-3", "s-2"]
    assert [item.id for item in await store.list_sessions(topic_id="unsorted")] == [
        "s-3",
        "s-2",
    ]
    assert [item.id for item in await store.list_sessions(topic_id=topic_a.id)] == ["s-1"]
    # Pinned session first even when created later.
    assert [item.id for item in await store.list_sessions()] == ["s-3", "s-1", "s-2"]

    # Move s1 to topic B: fields, participants, and pin preserved.
    moved = await store.move_session("s-1", topic_b.id)
    assert moved.topic_id == topic_b.id
    assert moved.role == "role-dev"
    assert moved.cwd == "/work"
    assert moved.project == "book"
    assert moved.created_at == NOW
    assert moved.participants == (participant,)
    assert moved.pinned is False
    assert [item.id for item in await store.list_sessions_by_topic(topic_b.id)] == ["s-1"]
    assert await store.list_sessions_by_topic(topic_a.id) == ()

    # Move back to A via alias, then unsorted via None/string.
    moved = await store.move_session_to_topic("s-1", topic_a.id)
    assert moved.topic_id == topic_a.id
    moved = await store.set_session_topic("s-1", None)
    assert moved.topic_id is None
    assert [item.id for item in await store.list_unsorted_sessions()] == [
        "s-3",
        "s-1",
        "s-2",
    ]
    moved = await store.move_session("s-1", topic_a.id)
    moved = await store.move_session("s-1", "unsorted")
    assert moved.topic_id is None

    # Missing topic/session and invalid ids rejected.
    with pytest.raises(ArchiveSessionStoreError):
        await store.move_session("missing", topic_a.id)
    with pytest.raises(ArchiveSessionStoreError):
        await store.move_session("s-1", "missing-topic")
    with pytest.raises(ValueError):
        await store.move_session("s-1", "   ")
    with pytest.raises(ValueError):
        await store.list_sessions(pinned="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await store.list_sessions(topic_id="   ")


async def test_pin_unpin_sessions_and_topics_order_and_move_preserve_pin() -> None:
    store, _engine = _store(_storage("memory", Path("/tmp/noop")))
    await store.ensure_schema()
    topic_a = await store.create_topic(_topic("t-a", "A", created_at=NOW))
    topic_b = await store.create_topic(_topic("t-b", "B", created_at=NOW + timedelta(1)))
    await store.create_session(_session("s-1", topic_id=topic_a.id, created_at=NOW + timedelta(2)))
    await store.create_session(_session("s-2", topic_id=topic_a.id, created_at=NOW + timedelta(3)))
    await store.create_session(_session("s-3", topic_id=topic_a.id, created_at=NOW + timedelta(4)))
    await store.create_session(_session("s-u", created_at=NOW + timedelta(5)))

    pinned1 = await store.pin_session("s-1")
    assert pinned1.pinned is True and pinned1.pin_order == 1
    pinned3 = await store.pin_session("s-3")
    assert pinned3.pin_order == 2
    pinned2 = await store.pin_session("s-2", pin_order=0)
    assert pinned2.pin_order == 0
    ordered = await store.list_sessions_by_topic(topic_a.id)
    assert [item.id for item in ordered] == ["s-2", "s-1", "s-3"]
    assert [item.id for item in await store.list_pinned_sessions(topic_a.id)] == [
        "s-2",
        "s-1",
        "s-3",
    ]
    assert [item.id for item in await store.list_sessions(topic_id=topic_a.id, pinned=True)] == [
        "s-2",
        "s-1",
        "s-3",
    ]
    assert [item.id for item in await store.list_pinned_sessions()] == [
        "s-2",
        "s-1",
        "s-3",
    ]

    # Pin in Unsorted.
    pinned_u = await store.pin_session("s-u")
    assert pinned_u.pinned is True and pinned_u.pin_order == 1
    assert [item.id for item in await store.list_unsorted_sessions()] == ["s-u"]

    # Unpin removes pin order; no-op pin/unpin returns same.
    unpinned = await store.unpin_session("s-1")
    assert unpinned.pinned is False and unpinned.pin_order is None
    assert [item.id for item in await store.list_sessions_by_topic(topic_a.id)] == [
        "s-2",
        "s-3",
        "s-1",
    ]
    assert (await store.pin_session("s-1", pin_order=5)).pin_order == 5
    assert (await store.pin_session("s-1", pin_order=5)).pin_order == 5
    unpinned2 = await store.unpin_session("s-1")
    assert unpinned2.pinned is False
    assert (await store.unpin_session("s-1")) == unpinned2
    assert await store.set_session_pinned("s-2", True) is not None
    assert (await store.set_session_pinned("s-2", False)).pinned is False
    with pytest.raises(ValueError):
        await store.set_session_pinned("s-1", "yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await store.pin_session("s-1", pin_order=-1)
    with pytest.raises(ArchiveSessionStoreError):
        await store.pin_session("missing")
    with pytest.raises(ArchiveSessionStoreError):
        await store.unpin_session("missing")

    # Pinned session moved to another topic keeps pinned flag/order.
    await store.pin_session("s-3", pin_order=7)
    moved = await store.move_session("s-3", topic_b.id)
    assert moved.topic_id == topic_b.id
    assert moved.pinned is True and moved.pin_order == 7
    assert [item.id for item in await store.list_sessions_by_topic(topic_b.id)] == ["s-3"]
    assert [item.id for item in await store.list_pinned_sessions(topic_b.id)] == ["s-3"]

    # Topic pin/unpin explicit and auto ordering.
    await store.pin_topic("t-b")
    await store.pin_topic("t-a")
    topics = await store.list_topics()
    assert [item.id for item in topics] == ["t-b", "t-a"]
    assert [item.pin_order for item in topics] == [1, 2]
    explicit = await store.pin_topic("t-a", pin_order=0)
    assert explicit.pin_order == 0
    assert [item.id for item in await store.list_topics()] == ["t-a", "t-b"]
    assert (await store.pin_topic("t-a", pin_order=0)).pin_order == 0
    assert (await store.set_topic_pinned("t-b", False)).pinned is False
    assert [item.id for item in await store.list_topics()] == ["t-a", "t-b"]
    unpinned_topic = await store.unpin_topic("t-a")
    assert unpinned_topic.pinned is False and unpinned_topic.pin_order is None
    assert (await store.unpin_topic("t-a")) == unpinned_topic
    with pytest.raises(ValueError):
        await store.set_topic_pinned("t-a", 1)  # type: ignore[arg-type]


async def test_delete_topic_moves_sessions_to_unsorted_and_tombstones() -> None:
    store, engine = _store(_storage("memory", Path("/tmp/noop")))
    await store.ensure_schema()
    topic = await store.create_topic(_topic("t-del", "Delete Me", pinned=True, pin_order=1))
    other = await store.create_topic(_topic("t-keep", "Keep"))
    pinned_session = await store.create_session(
        _session("s-pinned", topic_id=topic.id, pinned=True, pin_order=2)
    )
    plain_session = await store.create_session(_session("s-plain", topic_id=topic.id))
    await store.create_session(_session("s-other", topic_id=other.id))
    assert [item.id for item in await store.list_sessions_by_topic(topic.id)] == [
        "s-pinned",
        "s-plain",
    ]
    deleted = await store.delete_topic(topic.id)
    assert deleted.id == topic.id
    assert await store.get_topic(topic.id) is None
    # Session tombstones: topic entity no longer visible but exists deleted.
    visible_topics = await store.list_topics()
    assert [item.id for item in visible_topics] == ["t-keep"]
    all_entities = await engine.list(include_deleted=True)
    tombstone = next(entity for entity in all_entities if str(entity.id) == "t-del")
    assert tombstone.deleted_at is not None

    # Sessions preserved with topic=None and pins preserved; in Unsorted.
    unsorted = await store.list_sessions_by_topic(None)
    assert [item.id for item in unsorted] == ["s-pinned", "s-plain"]
    moved_pinned = await store.get_session(SessionId("s-pinned"))
    assert moved_pinned is not None
    assert moved_pinned.topic_id is None
    assert moved_pinned.pinned is True
    assert moved_pinned.pin_order == 2
    assert moved_pinned.role == pinned_session.role
    moved_plain = await store.get_session(SessionId("s-plain"))
    assert moved_plain is not None
    assert moved_plain.topic_id is None
    assert moved_plain.pinned is False
    assert moved_plain.pin_order == plain_session.pin_order
    kept = await store.get_session(SessionId("s-other"))
    assert kept is not None and kept.topic_id == other.id
    assert [item.id for item in await store.list_sessions_by_topic(other.id)] == ["s-other"]
    with pytest.raises(ArchiveSessionStoreError):
        await store.delete_topic(topic.id)
    with pytest.raises(ArchiveSessionStoreError):
        await store.delete_topic("missing")


async def test_existing_legacy_sessions_are_unsorted_and_preserved() -> None:
    store, engine = _store(_storage("memory", Path("/tmp/noop")))
    await store.ensure_schema()
    legacy = Entity(
        id=EntityId("s-legacy"),
        kind=Kind("hellen.session.session"),
        provenance=Provenance(actor=Actor.USER, source="harness", at=NOW),
        facets={
            "hellen.session.session_role": (TextValue(value="legacy-role"),),
            "hellen.session.session_cwd": (TextValue(value="/legacy"),),
            "hellen.session.session_context_mode": (CategoricalValue(value="dynamic"),),
            "hellen.session.session_created_at": (DateValue(value=int(NOW.timestamp() * 1000)),),
            "hellen.session.session_updated_at": (DateValue(value=int(NOW.timestamp() * 1000)),),
        },
    )
    assert await engine.put(legacy, WRITER, expected_rev=0) == []
    loaded = await store.get_session(SessionId("s-legacy"))
    assert loaded is not None
    assert loaded.role == "legacy-role"
    assert loaded.cwd == "/legacy"
    assert loaded.topic_id is None
    assert loaded.pinned is False
    assert loaded.pin_order is None
    assert [item.id for item in await store.list_unsorted_sessions()] == ["s-legacy"]
    # Moving and pinning works and preserves role/cwd.
    topic = await store.create_topic(_topic("t-1", "Topic"))
    moved = await store.move_session("s-legacy", topic.id)
    assert moved.topic_id == topic.id and moved.role == "legacy-role" and moved.cwd == "/legacy"
    pinned = await store.pin_session("s-legacy")
    assert pinned.pinned is True and pinned.pin_order == 1


@pytest.mark.parametrize("backend", ["memory", "json"])
async def test_topics_pins_archive_isolation_and_reopen(backend: str, tmp_path: Path) -> None:
    storage = _storage(backend, tmp_path)
    store, engine = _store(storage, archive_id="legacy", clock_time=NOW)
    await store.ensure_schema()
    topic = await store.create_topic(_topic("t-1", "Legacy Topic", pinned=True, pin_order=1))
    session = await store.create_session(_session("s-1", topic_id=topic.id))
    await store.pin_session("s-1", pin_order=3)

    # Isolation: another session archive sees no topics/sessions from legacy.
    other_store, _other_engine = _store(storage, archive_id="other", clock_time=NOW)
    await other_store.ensure_schema()
    assert await other_store.list_topics() == ()
    assert await other_store.list_sessions() == ()
    assert await other_store.get_topic("t-1") is None
    assert await other_store.get_session(SessionId("s-1")) is None
    other_topic = await other_store.create_topic(_topic("t-other", "Other"))
    other_session = await other_store.create_session(_session("s-other", topic_id=other_topic.id))
    assert [item.id for item in await store.list_topics()] == ["t-1"]
    assert [item.id for item in await store.list_sessions()] == ["s-1"]
    assert [item.id for item in await other_store.list_topics()] == ["t-other"]
    assert [item.id for item in await other_store.list_sessions()] == ["s-other"]
    assert other_session.topic_id == other_topic.id
    assert (await store.list_sessions_by_topic(topic.id))[0].id == session.id

    if backend == "json":
        reopened_store, _reopened_engine = _store(
            storage,
            archive_id="legacy",
            clock_time=NOW + timedelta(hours=1),
        )
        await reopened_store.ensure_schema()
        topics = await reopened_store.list_topics()
        assert [item.id for item in topics] == ["t-1"]
        assert topics[0].pinned is True and topics[0].pin_order == 1
        sessions = await reopened_store.list_sessions_by_topic(topic.id)
        assert [item.id for item in sessions] == ["s-1"]
        assert sessions[0].pinned is True and sessions[0].pin_order == 3
        # Delete topic after reopen -> sessions remain in Unsorted.
        await reopened_store.delete_topic("t-1")
        assert await reopened_store.get_topic("t-1") is None
        unsorted = await reopened_store.list_unsorted_sessions()
        assert [item.id for item in unsorted] == ["s-1"]
        assert unsorted[0].pinned is True and unsorted[0].pin_order == 3
        other_reopened, _ = _store(
            storage,
            archive_id="other",
            clock_time=NOW + timedelta(hours=1),
        )
        await other_reopened.ensure_schema()
        assert [item.id for item in await other_reopened.list_topics()] == ["t-other"]
        assert [item.id for item in await other_reopened.list_sessions()] == ["s-other"]
