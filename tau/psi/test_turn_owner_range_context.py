"""tau/psi: owner-aware range dyn/coverage with interleaved private turns."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_log import ArchiveSessionLog
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.psi.contracts.alpha import (
    ClientId,
    ContextMode,
    DynAuthor,
    DynId,
    DynOwner,
    DynStatus,
    DynTurn,
    Session,
    SessionId,
    Turn,
    TurnAuthor,
    TurnId,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _store(tmp_path: Path) -> ArchiveSessionStore:
    storage = StorageResolver().make_json_storage(tmp_path / "ledger")
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
    )
    return ArchiveSessionStore(engine, clock=lambda: NOW)


def _session() -> Session:
    return Session(
        id=SessionId("s-owner-range"),
        role="role-dev",
        cwd="/work",
        created_at=NOW,
    )


def _user(turn_id: str, text: str, *, owner: DynOwner | str = "shared") -> Turn:
    return Turn(
        id=TurnId(turn_id),
        session_id=SessionId("s-owner-range"),
        author=TurnAuthor.USER,
        text=text,
        created_at=NOW,
        owner=DynOwner.coerce(owner),
    )


def _agent(
    turn_id: str,
    text: str,
    *,
    owner: DynOwner | str,
    sender: str,
) -> Turn:
    return Turn(
        id=TurnId(turn_id),
        session_id=SessionId("s-owner-range"),
        author=TurnAuthor.AGENT,
        text=text,
        created_at=NOW,
        frame_id="sha256:frame",
        owner=DynOwner.coerce(owner),
        sender_participant_id=sender,
    )


def _manual_range(
    dyn_id: str,
    *,
    start: str,
    end: str,
    covers_from: int,
    covers_to: int,
    text: str,
    owner: DynOwner | str = "shared",
) -> DynTurn:
    return DynTurn(
        id=DynId(dyn_id),
        session_id=SessionId("s-owner-range"),
        static_turn_id=TurnId(start),
        covers_from=covers_from,
        covers_to=covers_to,
        text=text,
        author=DynAuthor.AGENT,
        created_at=NOW,
        start_turn_id=TurnId(start),
        end_turn_id=TurnId(end),
        status=DynStatus.ACTIVE,
        owner=DynOwner.coerce(owner),
    )


async def _seed(
    tmp_path: Path,
) -> tuple[
    ArchiveSessionStore,
    ArchiveSessionLog,
    Session,
    ClientId,
    tuple[Turn, ...],
]:
    store = _store(tmp_path)
    await store.ensure_schema()
    session = _session()
    await store.create_session(session)
    log = ArchiveSessionLog(store, clock=lambda: NOW)
    client = ClientId("client-1")
    await log.acquire(
        session.id,
        client_id=client,
        host="host",
        pid=1,
        ttl_seconds=60,
        now=NOW,
    )
    turns = (
        _user("t0", "S0"),
        _agent("t1", "A1", owner="participant:alice", sender="alice"),
        _user("t2", "S2"),
        _agent("t3", "B3", owner="participant:bob", sender="bob"),
        _user("t4", "S4"),
        _agent("t5", "A5", owner="participant:alice", sender="alice"),
    )
    for turn in turns:
        await store.append_turn(turn)
    return store, log, session, client, turns


async def test_owner_visible_range_positions_overlap_and_reopen(tmp_path: Path) -> None:
    store, log, session, client, turns = await _seed(tmp_path)
    t0, t1, t2, t3, t4, t5 = turns

    shared = await log.write_dyn(
        session.id,
        start_turn=t0.id,
        end_turn=t4.id,
        text="SHARED-RANGE",
        client_id=client,
        now=NOW,
    )
    # Shared owner-visible history is [t0, t2, t4] — private turns are excluded.
    assert shared.start_turn_id == t0.id
    assert shared.end_turn_id == t4.id
    assert (shared.covers_from, shared.covers_to) == (0, 2)
    assert shared.owner == "shared"

    alice = await log.write_dyn(
        session.id,
        start_turn=t1.id,
        end_turn=t5.id,
        text="ALICE-RANGE",
        client_id=client,
        now=NOW,
        owner="participant:alice",
    )
    # Alice-visible history is [t0, t1, t2, t4, t5] (bob t3 hidden).
    assert (alice.covers_from, alice.covers_to) == (1, 4)

    bob = await log.write_dyn(
        session.id,
        start_turn=t2.id,
        end_turn=t4.id,
        text="BOB-RANGE",
        client_id=client,
        now=NOW,
        owner="participant:bob",
    )
    # Bob-visible history is [t0, t2, t3, t4].
    assert (bob.covers_from, bob.covers_to) == (1, 3)

    # Owner-specific overlap: different owners may overlap (already written);
    # same owner overlaps are rejected even across interleaved private turns.
    with pytest.raises(ValueError, match="overlap"):
        await log.write_dyn(
            session.id,
            start_turn=t2.id,
            end_turn=t4.id,
            text="shared overlap",
            client_id=client,
            now=NOW,
            owner="shared",
        )
    with pytest.raises(ValueError, match="overlap"):
        await log.write_dyn(
            session.id,
            start_turn=t1.id,
            end_turn=t2.id,
            text="alice overlap",
            client_id=client,
            now=NOW,
            owner="participant:alice",
        )

    # Endpoints must belong to owner-visible history.
    with pytest.raises(ValueError, match="out of range"):
        await log.write_dyn(
            session.id,
            start_turn=t1.id,
            end_turn=t4.id,
            text="shared private endpoint",
            client_id=client,
            now=NOW,
            owner="shared",
        )
    with pytest.raises(ValueError, match="out of range"):
        await log.write_dyn(
            session.id,
            start_turn=t1.id,
            end_turn=t3.id,
            text="alice bob endpoint",
            client_id=client,
            now=NOW,
            owner="participant:alice",
        )

    # Same-owner replacement through supersedes allowed; old range is superseded.
    alice_replacement = await log.write_dyn(
        session.id,
        start_turn=t1.id,
        end_turn=t5.id,
        text="ALICE-REPLACEMENT",
        client_id=client,
        now=NOW,
        owner="participant:alice",
        supersedes=alice.id,
    )
    assert (alice_replacement.covers_from, alice_replacement.covers_to) == (1, 4)
    assert alice_replacement.supersedes == alice.id

    # JSON reopen keeps owner-scoped covers and range ids.
    reopened_store = _store(tmp_path)
    reopened_log = ArchiveSessionLog(reopened_store, clock=lambda: NOW)
    reopened_dyns = {item.id: item for item in await reopened_log.dyn(session.id)}
    assert reopened_dyns[shared.id].covers_from == 0
    assert reopened_dyns[shared.id].covers_to == 2
    assert reopened_dyns[bob.id].covers_to == 3
    assert reopened_dyns[alice_replacement.id].supersedes == alice.id

    await log.release(session.id, client_id=client, now=NOW)


async def test_owner_aware_context_ranges_interleaved_private_static_and_legacy(
    tmp_path: Path,
) -> None:
    store, log, session, client, turns = await _seed(tmp_path)
    t0, t1, t2, t3, t4, t5 = turns
    shared = await log.write_dyn(
        session.id,
        start_turn=t0.id,
        end_turn=t4.id,
        text="SHARED-RANGE",
        client_id=client,
        now=NOW,
    )
    alice = await log.write_dyn(
        session.id,
        start_turn=t1.id,
        end_turn=t5.id,
        text="ALICE-RANGE",
        client_id=client,
        now=NOW,
        owner="participant:alice",
    )
    bob = await log.write_dyn(
        session.id,
        start_turn=t2.id,
        end_turn=t4.id,
        text="BOB-RANGE",
        client_id=client,
        now=NOW,
        owner="participant:bob",
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    current = _user("current", "current message")
    dyns = (shared, alice, bob)

    # Shared context sees only shared turns; shared range applies despite
    # private turns interleaved between t0/t4.
    shared_prompt = assemble_prompt(
        session,
        role,
        turns,
        current,
        dyn=dyns,
        mode=ContextMode.DYNAMIC,
        raw_tail=0,
    )
    assert shared_prompt.count("[range summary]: SHARED-RANGE") == 1
    assert "S0" not in shared_prompt
    assert "S2" not in shared_prompt
    assert "S4" not in shared_prompt
    assert "A1" not in shared_prompt
    assert "B3" not in shared_prompt
    assert "A5" not in shared_prompt
    assert "ALICE-RANGE" not in shared_prompt
    assert "BOB-RANGE" not in shared_prompt

    # Alice context: shared + alice visible history; alice range covers visible
    # [t1..t5] atoms including shared t2/t4 between private alice turns.
    alice_prompt = assemble_prompt(
        session,
        role,
        turns,
        current,
        dyn=dyns,
        mode=ContextMode.DYNAMIC,
        raw_tail=0,
        owner="participant:alice",
    )
    assert alice_prompt.count("[range summary]: ALICE-RANGE") == 1
    assert "S0" in alice_prompt
    assert "A1" not in alice_prompt
    assert "S2" not in alice_prompt
    assert "S4" not in alice_prompt
    assert "A5" not in alice_prompt
    assert "B3" not in alice_prompt
    assert "SHARED-RANGE" not in alice_prompt
    assert "BOB-RANGE" not in alice_prompt

    # Bob context: shared + bob visible history; bob range covers t2..t4.
    bob_prompt = assemble_prompt(
        session,
        role,
        turns,
        current,
        dyn=dyns,
        mode=ContextMode.DYNAMIC,
        raw_tail=0,
        owner="participant:bob",
    )
    assert bob_prompt.count("[range summary]: BOB-RANGE") == 1
    assert "S0" in bob_prompt
    assert "S2" not in bob_prompt
    assert "B3" not in bob_prompt
    assert "S4" not in bob_prompt
    assert "A1" not in bob_prompt
    assert "A5" not in bob_prompt
    assert "SHARED-RANGE" not in bob_prompt
    assert "ALICE-RANGE" not in bob_prompt

    # Legacy full-history covers_from/to still validates via actual TurnIds.
    legacy_full = _manual_range(
        "legacy-full",
        start="t0",
        end="t4",
        covers_from=0,
        covers_to=4,
        text="LEGACY-FULL",
        owner="shared",
    )
    legacy_prompt = assemble_prompt(
        session,
        role,
        turns,
        current,
        dyn=(legacy_full,),
        mode=ContextMode.DYNAMIC,
        raw_tail=0,
    )
    assert legacy_prompt.count("[range summary]: LEGACY-FULL") == 1
    assert "S0" not in legacy_prompt
    assert "S2" not in legacy_prompt
    assert "S4" not in legacy_prompt
    assert "A1" not in legacy_prompt
    assert "B3" not in legacy_prompt

    # Stale covers matching neither full nor owner-visible range -> raw fallback.
    stale = _manual_range(
        "stale",
        start="t0",
        end="t4",
        covers_from=1,
        covers_to=2,
        text="STALE",
        owner="shared",
    )
    stale_prompt = assemble_prompt(
        session,
        role,
        turns,
        current,
        dyn=(stale,),
        mode=ContextMode.DYNAMIC,
        raw_tail=0,
    )
    assert "STALE" not in stale_prompt
    assert "S0" in stale_prompt
    assert "S2" in stale_prompt
    assert "S4" in stale_prompt
    assert "A1" not in stale_prompt
    assert "B3" not in stale_prompt

    # Range ending on another owner's private turn is invisible -> raw fallback.
    foreign_endpoint = _manual_range(
        "foreign-endpoint",
        start="t0",
        end="t1",
        covers_from=0,
        covers_to=1,
        text="FOREIGN",
        owner="shared",
    )
    foreign_prompt = assemble_prompt(
        session,
        role,
        turns,
        current,
        dyn=(foreign_endpoint,),
        mode=ContextMode.DYNAMIC,
        raw_tail=0,
    )
    assert "FOREIGN" not in foreign_prompt
    assert "S0" in foreign_prompt
    assert "S2" in foreign_prompt
    assert "S4" in foreign_prompt
    assert "A1" not in foreign_prompt

    # Static mode ignores dyn but preserves owner-visible raw history.
    static_shared = assemble_prompt(
        session,
        role,
        turns,
        current,
        dyn=dyns,
        mode=ContextMode.STATIC,
        raw_tail=0,
    )
    assert "SHARED-RANGE" not in static_shared
    assert "S0" in static_shared and "S2" in static_shared and "S4" in static_shared
    assert "A1" not in static_shared and "B3" not in static_shared
    static_alice = assemble_prompt(
        session,
        role,
        turns,
        current,
        dyn=dyns,
        mode=ContextMode.STATIC,
        raw_tail=0,
        owner="participant:alice",
    )
    assert "ALICE-RANGE" not in static_alice
    assert "S0" in static_alice and "A1" in static_alice
    assert "S2" in static_alice and "S4" in static_alice and "A5" in static_alice
    assert "B3" not in static_alice

    # Supersedes chain is owner-scoped after filtering.
    alice_replacement = await log.write_dyn(
        session.id,
        start_turn=t1.id,
        end_turn=t5.id,
        text="ALICE-REPLACEMENT",
        client_id=client,
        now=NOW,
        owner="participant:alice",
        supersedes=alice.id,
    )
    replaced_alice = assemble_prompt(
        session,
        role,
        turns,
        current,
        dyn=(alice, alice_replacement),
        mode=ContextMode.DYNAMIC,
        raw_tail=0,
        owner=DynOwner.participant("alice"),
    )
    assert "ALICE-REPLACEMENT" in replaced_alice
    assert "ALICE-RANGE" not in replaced_alice
    await log.release(session.id, client_id=client, now=NOW)
