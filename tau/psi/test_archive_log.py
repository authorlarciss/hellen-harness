"""tau/psi: ArchiveSessionLog adapter over ArchiveSessionStore."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_storage.psi.contracts.alpha import IStorageEngine
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_log import ArchiveSessionLog
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.psi.contracts.alpha import (
    ClientId,
    ContextMode,
    LeaseMismatchError,
    Session,
    SessionBusyError,
    SessionId,
    TurnAuthor,
    UnknownSessionError,
)
from hellen_harness.psi.contracts.beta import turns_from

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _log(storage: IStorageEngine) -> ArchiveSessionLog:
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    engine = ArchiveEngine(registry, StorageAdapter(storage))
    return ArchiveSessionLog(ArchiveSessionStore(engine, clock=lambda: NOW))


def _storage(backend: str, tmp_path: Path) -> IStorageEngine:
    resolver = StorageResolver()
    if backend == "memory":
        return resolver.make_memory_storage()
    return resolver.make_json_storage(tmp_path / "storage")


async def test_archive_log_session_turn_read_and_lease(tmp_path: Path) -> None:
    log = _log(_storage("memory", tmp_path))
    await log.ensure_schema()
    session = Session(
        id=SessionId("s-1"),
        role="role-dev",
        cwd="/work",
        project="book",
        context_mode=ContextMode.DYNAMIC,
        role_rev=3,
        created_at=NOW,
    )
    created = await log.create_session(session)
    assert created.id == session.id
    assert await log.session(session.id) == session
    assert [item.id for item in await log.sessions()] == [session.id]
    with pytest.raises(UnknownSessionError):
        await log.session(SessionId("missing"))

    client = ClientId("client-1")
    lease = await log.acquire(
        session.id,
        client_id=client,
        host="test",
        pid=1,
        ttl_seconds=60,
        now=NOW,
    )
    assert lease.client_id == client
    with pytest.raises(SessionBusyError):
        await log.acquire(
            session.id,
            client_id=ClientId("client-2"),
            host="test",
            pid=2,
            ttl_seconds=60,
            now=NOW + timedelta(seconds=1),
        )
    heartbeated = await log.heartbeat(
        session.id,
        client_id=client,
        now=NOW + timedelta(seconds=2),
    )
    assert heartbeated.heartbeat_at == NOW + timedelta(seconds=2)

    user_turn = await log.append_turn(
        session.id,
        author=TurnAuthor.USER,
        text="hello",
        now=NOW + timedelta(seconds=3),
        client_id=client,
    )
    agent_turn = await log.append_turn(
        session.id,
        author=TurnAuthor.AGENT,
        text="hi",
        now=NOW + timedelta(seconds=4),
        client_id=client,
        parent_id=user_turn.id,
        frame_id="sha256:frame",
    )
    assert agent_turn.parent_id == user_turn.id
    assert agent_turn.frame_id == "sha256:frame"

    records = await log.read(session.id)
    assert [record.kind for record in records] == [
        "session_created",
        "turn_user",
        "turn_agent",
    ]
    assert [record.seq for record in records] == [1, 2, 3]
    decoded = turns_from(records, session.id)
    assert [turn.id for turn in decoded] == [user_turn.id, agent_turn.id]
    assert decoded[1].frame_id == "sha256:frame"

    dyn = await log.write_dyn(
        session.id,
        at_turn=user_turn.id,
        text="summary",
        client_id=client,
        now=NOW + timedelta(seconds=5),
    )
    assert (await log.dyn(session.id)) == (dyn,)
    assert dyn.static_turn_id == user_turn.id

    await log.release(session.id, client_id=client, now=NOW + timedelta(seconds=6))
    with pytest.raises(LeaseMismatchError):
        await log.append_turn(
            session.id,
            author=TurnAuthor.USER,
            text="no lease",
            now=NOW + timedelta(seconds=7),
            client_id=client,
        )
    with pytest.raises(LeaseMismatchError):
        await log.heartbeat(session.id, client_id=client, now=NOW + timedelta(seconds=7))


@pytest.mark.parametrize("backend", ["memory", "json"])
async def test_archive_log_backends(backend: str, tmp_path: Path) -> None:
    log = _log(_storage(backend, tmp_path))
    await log.ensure_schema()
    session = Session(
        id=SessionId("s-1"),
        role="role-dev",
        cwd="/work",
        created_at=NOW,
    )
    await log.create_session(session)
    client = ClientId("client-1")
    await log.acquire(
        session.id,
        client_id=client,
        host="test",
        pid=1,
        ttl_seconds=60,
        now=NOW,
    )
    await log.append_turn(
        session.id,
        author=TurnAuthor.USER,
        text="hello",
        now=NOW,
        client_id=client,
    )
    records = await log.read(session.id)
    assert [record.kind for record in records] == ["session_created", "turn_user"]
    await log.release(session.id, client_id=client, now=NOW)


async def test_json_log_survives_reopen(tmp_path: Path) -> None:
    first = _log(_storage("json", tmp_path))
    await first.ensure_schema()
    session = Session(id=SessionId("s-json"), role="role-dev", cwd="/work", created_at=NOW)
    await first.create_session(session)
    client = ClientId("client-1")
    await first.acquire(
        session.id,
        client_id=client,
        host="test",
        pid=1,
        ttl_seconds=60,
        now=NOW,
    )
    turn = await first.append_turn(
        session.id,
        author=TurnAuthor.USER,
        text="persisted",
        now=NOW,
        client_id=client,
    )
    await first.write_dyn(
        session.id,
        at_turn=turn.id,
        text="persisted dyn",
        client_id=client,
        now=NOW,
    )
    await first.release(session.id, client_id=client, now=NOW)

    second = _log(_storage("json", tmp_path))
    await second.ensure_schema()
    assert (await second.session(session.id)).id == session.id
    records = await second.read(session.id)
    assert [record.kind for record in records] == ["session_created", "turn_user"]
    assert turns_from(records, session.id)[0].text == "persisted"
    assert [item.text for item in await second.dyn(session.id)] == ["persisted dyn"]
