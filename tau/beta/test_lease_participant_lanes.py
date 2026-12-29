"""tau/beta: participant_id lease lanes in harness log, keeper and SessionService."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_log import ArchiveSessionLog
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.beta.public.locks import SessionLeaseKeeper
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ClientId,
    Lease,
    LeaseMismatchError,
    Participant,
    ParticipantKind,
    ResponderReply,
    RoleSpec,
    Session,
    SessionBusyError,
    SessionId,
    StreamChunk,
    TurnAuthor,
)
from hellen_harness.psi.contracts.delta import ISessionLeaseBackend

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class MutableClock:
    def __init__(self, now: datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class CaptureResponder:
    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return ResponderReply(text=f"echo: {request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(text=f"echo: {request.user_turn.text}")


def _lease(
    client: str = "client",
    *,
    now: datetime = NOW,
    participant_id: str | None = None,
    ttl_seconds: int = 60,
) -> Lease:
    return Lease(
        client_id=ClientId(client),
        host="test",
        pid=1,
        acquired_at=now,
        heartbeat_at=now,
        ttl_seconds=ttl_seconds,
        participant_id=participant_id,
    )


async def _new_log(
    clock: MutableClock,
    *,
    lease_backend: ISessionLeaseBackend | None = None,
) -> tuple[ArchiveSessionLog, Session]:
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    engine = ArchiveEngine(
        registry,
        StorageAdapter(StorageResolver().make_memory_storage()),
    )
    store = ArchiveSessionStore(engine, clock=clock)
    log = ArchiveSessionLog(store, clock=clock, lease_backend=lease_backend)
    await log.ensure_schema()
    session = Session(
        id=SessionId("s-leases"),
        role="role-dev",
        cwd="/work",
        created_at=clock(),
    )
    await log.create_session(session)
    return log, session


def test_lease_dto_participant_id_default_and_validation() -> None:
    default = _lease()
    assert default.participant_id is None
    lane = _lease(participant_id="alice")
    assert lane.participant_id == "alice"
    for bad in ("", " ", " alice", "alice ", "a b", 123):
        with pytest.raises(ValueError):
            _lease(participant_id=bad)  # type: ignore[arg-type]


async def test_fallback_log_default_lane_and_participant_lanes() -> None:
    clock = MutableClock()
    log, session = await _new_log(clock)
    sid = session.id
    default_client = ClientId("client-default")
    alice_client = ClientId("client-alice")
    bob_client = ClientId("client-bob")

    default = await log.acquire(
        sid,
        client_id=default_client,
        host="test",
        pid=1,
        ttl_seconds=60,
        now=clock(),
    )
    assert default.participant_id is None
    assert (sid, None) in log._leases  # noqa: SLF001
    assert await log.lease_status(sid) == default
    assert await log.status(sid) == default
    assert await log.lease_status(sid, participant_id="alice") is None

    # Default lane conflicts with another default client and with any participant lane.
    with pytest.raises(SessionBusyError):
        await log.acquire(
            sid,
            client_id=ClientId("other"),
            host="test",
            pid=2,
            ttl_seconds=60,
            now=clock() + timedelta(seconds=1),
        )
    with pytest.raises(SessionBusyError):
        await log.acquire(
            sid,
            client_id=alice_client,
            host="test",
            pid=2,
            ttl_seconds=60,
            now=clock() + timedelta(seconds=1),
            participant_id="alice",
        )
    with pytest.raises(LeaseMismatchError):
        await log.heartbeat(
            sid,
            client_id=default_client,
            now=clock() + timedelta(seconds=1),
            participant_id="alice",
        )
    with pytest.raises(LeaseMismatchError):
        await log.release(
            sid,
            client_id=default_client,
            now=clock() + timedelta(seconds=1),
            participant_id="alice",
        )
    heartbeated = await log.heartbeat(
        sid,
        client_id=default_client,
        now=clock() + timedelta(seconds=2),
    )
    assert heartbeated.heartbeat_at == NOW + timedelta(seconds=2)
    assert heartbeated.participant_id is None
    await log.release(
        sid,
        client_id=default_client,
        now=clock() + timedelta(seconds=3),
    )
    assert await log.lease_status(sid) is None

    alice = await log.acquire(
        sid,
        client_id=alice_client,
        host="test",
        pid=3,
        ttl_seconds=60,
        now=clock() + timedelta(seconds=4),
        participant_id="alice",
    )
    bob = await log.acquire(
        sid,
        client_id=bob_client,
        host="test",
        pid=4,
        ttl_seconds=60,
        now=clock() + timedelta(seconds=4),
        participant_id="bob",
    )
    assert alice.participant_id == "alice"
    assert bob.participant_id == "bob"
    assert (sid, "alice") in log._leases  # noqa: SLF001
    assert (sid, "bob") in log._leases  # noqa: SLF001
    assert await log.lease_status(sid, participant_id="alice") == alice
    assert await log.lease_status(sid, participant_id="bob") == bob
    assert await log.lease_status(sid) is None

    # Default conflicts with active lanes; same lane busy; other lane parallel works.
    with pytest.raises(SessionBusyError):
        await log.acquire(
            sid,
            client_id=ClientId("client-default-2"),
            host="test",
            pid=5,
            ttl_seconds=60,
            now=clock() + timedelta(seconds=5),
        )
    with pytest.raises(SessionBusyError):
        await log.acquire(
            sid,
            client_id=ClientId("alice-other"),
            host="test",
            pid=5,
            ttl_seconds=60,
            now=clock() + timedelta(seconds=5),
            participant_id="alice",
        )
    carol = await log.acquire(
        sid,
        client_id=ClientId("client-carol"),
        host="test",
        pid=5,
        ttl_seconds=60,
        now=clock() + timedelta(seconds=5),
        participant_id="carol",
    )
    assert carol.participant_id == "carol"

    # Lane-scoped heartbeat/release isolation and participant-aware holder check.
    later = clock() + timedelta(seconds=10)
    renewed = await log.heartbeat(
        sid,
        client_id=alice_client,
        now=later,
        participant_id="alice",
    )
    assert renewed.heartbeat_at == later
    assert renewed.participant_id == "alice"
    assert await log.lease_status(sid, participant_id="alice") == renewed
    assert await log.lease_status(sid, participant_id="bob") == bob
    with pytest.raises(LeaseMismatchError):
        await log.heartbeat(
            sid,
            client_id=alice_client,
            now=later,
            participant_id="bob",
        )
    with pytest.raises(LeaseMismatchError):
        await log.heartbeat(sid, client_id=alice_client, now=later)
    with pytest.raises(LeaseMismatchError):
        await log.release(
            sid,
            client_id=alice_client,
            now=later,
            participant_id="bob",
        )

    # Operations with no explicit participant can use the participant holder lease.
    user_turn = await log.append_turn(
        sid,
        author=TurnAuthor.USER,
        text="alice turn",
        now=later,
        client_id=alice_client,
    )
    assert user_turn.text == "alice turn"
    with pytest.raises(LeaseMismatchError):
        await log.append_turn(
            sid,
            author=TurnAuthor.USER,
            text="no lease",
            now=later,
            client_id=ClientId("stranger"),
        )

    await log.release(
        sid,
        client_id=alice_client,
        now=later,
        participant_id="alice",
    )
    assert await log.lease_status(sid, participant_id="alice") is None
    assert await log.lease_status(sid, participant_id="bob") == bob
    assert await log.lease_status(sid, participant_id="carol") == carol
    await log.release(
        sid,
        client_id=bob_client,
        now=later,
        participant_id="bob",
    )
    await log.release(
        sid,
        client_id=ClientId("client-carol"),
        now=later,
        participant_id="carol",
    )
    after = await log.acquire(
        sid,
        client_id=default_client,
        host="test",
        pid=1,
        ttl_seconds=60,
        now=later,
    )
    assert after.participant_id is None
    await log.release(sid, client_id=default_client, now=later)


async def test_fallback_log_lane_expiry_and_validation() -> None:
    clock = MutableClock()
    log, session = await _new_log(clock)
    sid = session.id
    first = await log.acquire(
        sid,
        client_id=ClientId("a1"),
        host="test",
        pid=1,
        ttl_seconds=5,
        now=clock(),
        participant_id="alice",
    )
    assert first.participant_id == "alice"
    clock.now += timedelta(seconds=6)
    assert await log.lease_status(sid, participant_id="alice") is None
    second = await log.acquire(
        sid,
        client_id=ClientId("a2"),
        host="test",
        pid=2,
        ttl_seconds=5,
        now=clock(),
        participant_id="alice",
    )
    assert second.client_id == ClientId("a2")
    assert second.participant_id == "alice"

    for bad in ("", " ", " alice", "alice ", "a b", 123):
        with pytest.raises(ValueError):
            await log.acquire(
                sid,
                client_id=ClientId("bad"),
                host="test",
                pid=1,
                ttl_seconds=5,
                now=clock(),
                participant_id=bad,  # type: ignore[arg-type]
            )
    for operation in ("heartbeat", "release", "status"):
        with pytest.raises(ValueError):
            if operation == "heartbeat":
                await log.heartbeat(
                    sid,
                    client_id=ClientId("a2"),
                    now=clock(),
                    participant_id="bad id",
                )
            elif operation == "release":
                await log.release(
                    sid,
                    client_id=ClientId("a2"),
                    now=clock(),
                    participant_id="bad id",
                )
            else:
                await log.lease_status(sid, participant_id="bad id")


class RecordingLeaseBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.leases: dict[tuple[SessionId, str | None], Lease] = {}

    async def acquire(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        host: str,
        pid: int,
        ttl_seconds: int,
        now: datetime,
        participant_id: str | None = None,
    ) -> Lease:
        self.calls.append(("acquire", participant_id))
        lease = Lease(
            client_id=client_id,
            host=host,
            pid=pid,
            acquired_at=now,
            heartbeat_at=now,
            ttl_seconds=ttl_seconds,
            participant_id=participant_id,
        )
        self.leases[(session_id, participant_id)] = lease
        return lease

    async def heartbeat(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
        participant_id: str | None = None,
    ) -> Lease:
        self.calls.append(("heartbeat", participant_id))
        current = self.leases[(session_id, participant_id)]
        if current.client_id != client_id:
            raise LeaseMismatchError("operation requires the lease holder")
        updated = Lease(
            client_id=current.client_id,
            host=current.host,
            pid=current.pid,
            acquired_at=current.acquired_at,
            heartbeat_at=now,
            ttl_seconds=current.ttl_seconds,
            participant_id=participant_id,
        )
        self.leases[(session_id, participant_id)] = updated
        return updated

    async def release(
        self,
        session_id: SessionId,
        *,
        client_id: ClientId,
        now: datetime,
        participant_id: str | None = None,
    ) -> None:
        del now
        self.calls.append(("release", participant_id))
        current = self.leases.get((session_id, participant_id))
        if current is None or current.client_id != client_id:
            raise LeaseMismatchError("operation requires the lease holder")
        self.leases.pop((session_id, participant_id), None)

    async def status(
        self,
        session_id: SessionId,
        *,
        participant_id: str | None = None,
    ) -> Lease | None:
        self.calls.append(("status", participant_id))
        return self.leases.get((session_id, participant_id))


async def test_archive_log_backend_receives_participant_id() -> None:
    clock = MutableClock()
    backend = RecordingLeaseBackend()
    log, session = await _new_log(clock, lease_backend=backend)
    sid = session.id
    client = ClientId("backend-client")

    default = await log.acquire(
        sid,
        client_id=client,
        host="test",
        pid=1,
        ttl_seconds=60,
        now=clock(),
    )
    assert default.participant_id is None
    alice = await log.acquire(
        sid,
        client_id=client,
        host="test",
        pid=1,
        ttl_seconds=60,
        now=clock(),
        participant_id="alice",
    )
    assert alice.participant_id == "alice"
    heartbeated = await log.heartbeat(
        sid,
        client_id=client,
        now=clock() + timedelta(seconds=1),
        participant_id="alice",
    )
    assert heartbeated.participant_id == "alice"
    assert await log.lease_status(sid, participant_id="alice") == heartbeated
    await log.release(
        sid,
        client_id=client,
        now=clock() + timedelta(seconds=2),
        participant_id="alice",
    )
    await log.release(
        sid,
        client_id=client,
        now=clock() + timedelta(seconds=2),
    )
    assert backend.calls == [
        ("acquire", None),
        ("acquire", "alice"),
        ("heartbeat", "alice"),
        ("status", "alice"),
        ("release", "alice"),
        ("release", None),
    ]


async def test_session_lease_keeper_participant_id_lanes_and_heartbeat() -> None:
    clock = MutableClock()
    log, session = await _new_log(clock)
    sid = session.id
    alice_keeper = SessionLeaseKeeper(
        log,
        sid,
        client_id=ClientId("keeper-alice"),
        host="test",
        pid=1,
        lease_ttl=10,
        heartbeat_interval_s=0.01,
        clock=clock,
        participant_id="alice",
    )
    bob_keeper = SessionLeaseKeeper(
        log,
        sid,
        client_id=ClientId("keeper-bob"),
        host="test",
        pid=2,
        lease_ttl=10,
        heartbeat_interval_s=0.01,
        clock=clock,
        participant_id="bob",
    )
    assert alice_keeper.participant_id == "alice"
    assert bob_keeper.participant_id == "bob"
    with pytest.raises(ValueError):
        SessionLeaseKeeper(
            log,
            sid,
            client_id=ClientId("bad"),
            host="test",
            pid=3,
            participant_id="bad id",
        )

    async with alice_keeper:
        alice_lease = alice_keeper.lease
        assert alice_lease is not None
        assert alice_lease.participant_id == "alice"
        assert await log.lease_status(sid, participant_id="alice") == alice_lease
        assert await log.lease_status(sid) is None
        async with bob_keeper:
            bob_lease = bob_keeper.lease
            assert bob_lease is not None
            assert bob_lease.participant_id == "bob"
            assert await log.lease_status(sid, participant_id="bob") == bob_lease
            assert await log.lease_status(sid, participant_id="alice") == alice_lease
            clock.now += timedelta(seconds=1)
            deadline = asyncio.get_running_loop().time() + 2.0
            while asyncio.get_running_loop().time() < deadline:
                current = await log.lease_status(sid, participant_id="alice")
                if current is not None and current.heartbeat_at == clock.now:
                    break
                await asyncio.sleep(0.01)
            current_alice = await log.lease_status(sid, participant_id="alice")
            current_bob = await log.lease_status(sid, participant_id="bob")
            assert current_alice is not None
            assert current_bob is not None
            assert current_alice.heartbeat_at == clock.now
            assert current_bob.heartbeat_at == clock.now
            assert current_alice.participant_id == "alice"
            assert current_bob.participant_id == "bob"
        assert await log.lease_status(sid, participant_id="bob") is None
        assert await log.lease_status(sid, participant_id="alice") is not None
    assert await log.lease_status(sid, participant_id="alice") is None


async def test_session_service_sends_use_selected_participant_lane(tmp_path: Path) -> None:
    backend = RecordingLeaseBackend()
    responder = CaptureResponder()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=responder,
        lease_backend=backend,
    )
    await runtime.put_role(RoleSpec(id="role-assistant", model="echo", tools=("echo",)))
    await runtime.put_role(RoleSpec(id="role-alice", model="echo", tools=("echo",)))
    session = await runtime.create_session("role-assistant", cwd="/work")
    await runtime.append_participant(
        session.id,
        Participant(
            participant_id="alice",
            session_id=session.id,
            kind=ParticipantKind.AGENT,
            display_name="Alice",
            role_id="role-alice",
        ),
    )
    backend.calls.clear()

    await runtime.send(session.id, "to alice", participant_id="alice")
    assert ("acquire", "alice") in backend.calls
    assert ("release", "alice") in backend.calls
    assert ("acquire", None) not in backend.calls

    backend.calls.clear()
    events = [
        event
        async for event in runtime.stream(
            session.id,
            "stream to alice",
            participant_id="alice",
        )
    ]
    assert events
    assert ("acquire", "alice") in backend.calls
    assert ("release", "alice") in backend.calls
    assert ("acquire", None) not in backend.calls

    backend.calls.clear()
    await runtime.send(session.id, "default lane")
    assert ("acquire", None) in backend.calls
    assert ("release", None) in backend.calls
