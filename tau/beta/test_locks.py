"""tau/beta: lease keeper, heartbeat, busy и release."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_ledger.psi.contracts.alpha import (
    ClientId,
    Session,
    SessionBusyError,
    SessionId,
)
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_log import ArchiveSessionLog
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.beta.public.locks import SessionLeaseKeeper
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ResponderReply,
    RoleSpec,
    StreamChunk,
)


class MutableClock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class BlockingResponder:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            await self.release.wait()
            return ResponderReply(text="ok")
        return ResponderReply(text="after")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(text="ok")


class StreamingResponder:
    async def respond(self, request: ChatRequest) -> ResponderReply:
        return ResponderReply(text="ok")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(text="ok")


async def test_heartbeat_keeps_lease_alive(tmp_path: Path) -> None:
    clock = MutableClock(datetime(2026, 1, 1, tzinfo=UTC))
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    engine = ArchiveEngine(
        registry,
        StorageAdapter(StorageResolver().make_memory_storage()),
    )
    store = ArchiveSessionStore(engine, clock=clock)
    await store.ensure_schema()
    log = ArchiveSessionLog(store, clock=clock)
    session = Session(
        id=SessionId("s-beat"),
        role="role-dev",
        cwd="/work",
        created_at=clock(),
    )
    await log.create_session(session)
    keeper = SessionLeaseKeeper(
        log,
        session.id,
        client_id=ClientId("c1"),
        host="test",
        pid=1,
        lease_ttl=2,
        heartbeat_interval_s=0.01,
        clock=clock,
    )
    async with keeper:
        clock.now += timedelta(seconds=1.5)
        await asyncio.sleep(0.05)
        with pytest.raises(SessionBusyError):
            await log.acquire(
                session.id,
                client_id=ClientId("c2"),
                host="test",
                pid=2,
                ttl_seconds=2,
                now=clock(),
            )


async def test_two_writers_one_busy(tmp_path: Path) -> None:
    responder = BlockingResponder()
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model", responder=responder)
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")

    first = asyncio.create_task(runtime.send(session.id, "one"))
    await responder.started.wait()
    try:
        with pytest.raises(SessionBusyError):
            await runtime.send(session.id, "two")
    finally:
        responder.release.set()
    await first


async def test_release_after_error(tmp_path: Path) -> None:
    # Первый вызов — ошибка после захвата lease; второй должен пройти.
    class ErrorOnce:
        def __init__(self) -> None:
            self.calls = 0

        async def respond(self, request: ChatRequest) -> ResponderReply:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")
            return ResponderReply(text="ok")

    error_once = ErrorOnce()
    runtime = await build_runtime(tmp_path / "ledger2", tmp_path / "model2", responder=error_once)
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    with pytest.raises(RuntimeError):
        await runtime.send(session.id, "first")
    result = await runtime.send(session.id, "second")
    assert result.agent_turn.text == "ok"


async def test_release_after_stream(tmp_path: Path) -> None:
    runtime = await build_runtime(
        tmp_path / "ledger3", tmp_path / "model3", responder=StreamingResponder()
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    events = [event async for event in runtime.stream(session.id, "stream")]
    assert events[-1].turn is not None
    result = await runtime.send(session.id, "after")
    assert result.agent_turn.text == "ok"
