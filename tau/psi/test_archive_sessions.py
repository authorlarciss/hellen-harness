"""tau/psi: ArchiveEngine-backed SessionStore (memory/json)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.alpha import ArchiveTypeManifest
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_storage.psi.contracts.alpha import IStorageEngine
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.psi.contracts.alpha import (
    Budget,
    ContextMode,
    Session,
    SessionId,
    Turn,
    TurnAuthor,
    TurnId,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _store(storage: IStorageEngine) -> ArchiveSessionStore:
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    engine = ArchiveEngine(registry, StorageAdapter(storage))
    return ArchiveSessionStore(engine, clock=lambda: NOW)


def _storage(backend: str, tmp_path: Path) -> IStorageEngine:
    resolver = StorageResolver()
    if backend == "memory":
        return resolver.make_memory_storage()
    return resolver.make_json_storage(tmp_path / "storage")


async def _exercise(store: ArchiveSessionStore) -> None:
    await store.ensure_schema()
    parent = Session(
        id=SessionId("s-parent"),
        role="role-parent",
        cwd="/work",
        project="book",
        context_mode=ContextMode.DYNAMIC,
        budget=Budget(turns=5, tokens_in=1000, minutes=30),
        role_rev=2,
        created_at=NOW,
    )
    child = Session(
        id=SessionId("s-child"),
        role="role-child",
        cwd="/work",
        project="book",
        context_mode=ContextMode.DYNAMIC,
        parent_session=parent.id,
        created_at=NOW + timedelta(seconds=1),
    )
    await store.create_session(parent)
    await store.create_session(child)

    loaded = await store.get_session(child.id)
    assert loaded is not None
    assert loaded.parent_session == parent.id
    assert loaded.role == "role-child"
    assert loaded.project == "book"

    parent_loaded = await store.get_session(parent.id)
    assert parent_loaded is not None
    assert parent_loaded.budget == Budget(turns=5, tokens_in=1000, minutes=30)
    assert parent_loaded.role_rev == 2

    listed = await store.list_sessions()
    assert [item.id for item in listed] == [parent.id, child.id]

    user_turn = Turn(
        id=TurnId("t-1"),
        session_id=child.id,
        author=TurnAuthor.USER,
        text="hello",
        created_at=NOW + timedelta(seconds=2),
    )
    agent_turn = Turn(
        id=TurnId("t-2"),
        session_id=child.id,
        author=TurnAuthor.AGENT,
        text="hi",
        created_at=NOW + timedelta(seconds=3),
        parent_id=user_turn.id,
        branch=1,
        frame_id="sha256:frame",
    )
    await store.append_turn(user_turn)
    await store.append_turn(agent_turn)

    history = await store.history(child.id)
    assert [turn.id for turn in history] == [user_turn.id, agent_turn.id]
    assert history[1].parent_id == user_turn.id
    assert history[1].branch == 1
    assert history[1].frame_id == "sha256:frame"


@pytest.mark.parametrize("backend", ["memory", "json"])
async def test_archive_session_store_roundtrip(backend: str, tmp_path: Path) -> None:
    store = _store(_storage(backend, tmp_path))
    await _exercise(store)


async def test_json_store_persists_after_reopen(tmp_path: Path) -> None:
    first = _store(_storage("json", tmp_path))
    await _exercise(first)
    reopened = _store(_storage("json", tmp_path))
    await reopened.ensure_schema()
    sessions = await reopened.list_sessions()
    assert [item.id for item in sessions] == ["s-parent", "s-child"]
    history = await reopened.history(SessionId("s-child"))
    assert [turn.id for turn in history] == ["t-1", "t-2"]
    assert history[1].frame_id == "sha256:frame"


def test_manifest_has_session_and_turn_axes() -> None:
    item = manifest()
    assert isinstance(item, ArchiveTypeManifest)
    assert "hellen.session.session_parent" in item.canonical_axis_ids
    assert "hellen.session.session_role_rev" in item.canonical_axis_ids
    assert "hellen.session.turn_frame_id" in item.canonical_axis_ids
    assert "hellen.session.tool_effect" in item.canonical_kind_ids
