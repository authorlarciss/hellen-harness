"""tau/psi: ADR-0011 Turn participant/ownership fields and isolation."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_log import ArchiveSessionLog
from hellen_harness.beta.public.archive_sessions import (
    ArchiveSessionStore,
    ArchiveSessionStoreError,
)
from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.beta.public.history import turns_from
from hellen_harness.psi.contracts.alpha import (
    ClientId,
    ContextMode,
    DynOwner,
    Session,
    SessionId,
    Turn,
    TurnAuthor,
    TurnId,
    TurnKind,
    TurnStatus,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _store(tmp_path: Path) -> ArchiveSessionStore:
    storage = StorageResolver().make_json_storage(tmp_path / "ledger")
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
    )
    return ArchiveSessionStore(engine, clock=lambda: NOW)


def _session(session_id: str = "s-turns") -> Session:
    return Session(
        id=SessionId(session_id),
        role="role-dev",
        cwd="/work",
        created_at=NOW,
    )


def _user_turn(
    turn_id: str,
    text: str = "hello",
    **kwargs: Any,
) -> Turn:
    return Turn(
        id=TurnId(turn_id),
        session_id=SessionId("s-turns"),
        author=TurnAuthor.USER,
        text=text,
        created_at=NOW,
        **kwargs,
    )


def _agent_turn(
    turn_id: str,
    text: str = "response",
    **kwargs: Any,
) -> Turn:
    return Turn(
        id=TurnId(turn_id),
        session_id=SessionId("s-turns"),
        author=TurnAuthor.AGENT,
        text=text,
        created_at=NOW,
        frame_id="sha256:frame",
        **kwargs,
    )


def test_turn_legacy_defaults_and_explicit_participant_validation() -> None:
    assert TurnKind.USER_MESSAGE.value == "user_message"
    assert TurnKind.AGENT_RUN.value == "agent_run"

    legacy_user = _user_turn("u-legacy")
    assert legacy_user.kind is TurnKind.USER_MESSAGE
    assert legacy_user.owner == "shared"
    assert legacy_user.owner is DynOwner.SHARED
    assert legacy_user.sender_participant_id == "user"
    assert legacy_user.target_participant_id is None
    assert legacy_user.exchange_id is None
    assert legacy_user.is_shared_owner is True
    assert legacy_user.owner_participant_id is None

    legacy_agent = _agent_turn("a-legacy")
    assert legacy_agent.kind is TurnKind.AGENT_RUN
    assert legacy_agent.owner == "shared"
    assert legacy_agent.sender_participant_id == "agent"
    assert legacy_agent.target_participant_id is None
    assert legacy_agent.exchange_id is None

    explicit_user = _user_turn(
        "u-explicit",
        kind="user_message",
        owner="shared",
        sender_participant_id="user",
        target_participant_id="agent-1",
        exchange_id="exchange-1",
    )
    assert explicit_user.kind is TurnKind.USER_MESSAGE
    assert explicit_user.target_participant_id == "agent-1"
    assert explicit_user.exchange_id == "exchange-1"

    explicit_agent = _agent_turn(
        "a-explicit",
        kind="agent_run",
        owner="participant:agent-1",
        sender_participant_id="agent-1",
        target_participant_id="user",
        exchange_id="exchange-1",
    )
    assert explicit_agent.kind is TurnKind.AGENT_RUN
    assert explicit_agent.owner == DynOwner.participant("agent-1")
    assert explicit_agent.owner.is_shared is False
    assert explicit_agent.owner.participant_id == "agent-1"
    assert explicit_agent.owner_participant_id == "agent-1"
    assert explicit_agent.sender_participant_id == "agent-1"
    assert explicit_agent.target_participant_id == "user"
    assert explicit_agent.exchange_id == "exchange-1"

    # Failed/partial agent turns still allow explicit participant metadata.
    failed = _agent_turn(
        "a-failed",
        text="",
        status=TurnStatus.FAILED,
        owner="participant:agent-2",
        sender_participant_id="agent-2",
    )
    assert failed.kind is TurnKind.AGENT_RUN
    assert failed.owner == "participant:agent-2"
    assert failed.text == ""

    with pytest.raises(ValueError, match="user_message turn kind requires user"):
        _user_turn("bad-user-kind", kind=TurnKind.AGENT_RUN)
    with pytest.raises(ValueError, match="agent_run turn kind requires agent"):
        _agent_turn("bad-agent-kind", kind=TurnKind.USER_MESSAGE)
    with pytest.raises(ValueError):
        _user_turn("bad-kind", kind="bogus")
    with pytest.raises(ValueError, match="invalid turn owner"):
        _user_turn("bad-owner", owner="participant:")
    with pytest.raises(ValueError, match="invalid turn owner"):
        _user_turn("bad-owner-2", owner="alice")
    for bad_sender in ("", " ", " agent", "agent 1", "agent\t1", 123):
        with pytest.raises(ValueError):
            _user_turn("bad-sender", sender_participant_id=bad_sender)
    for field_name in ("target_participant_id", "exchange_id"):
        for bad_value in ("", " ", " target", "a b", 123):
            bad_kwargs = cast(Any, {field_name: bad_value})
            with pytest.raises(ValueError):
                _user_turn("bad-field", **bad_kwargs)
    assert _user_turn("none-owner", owner=None).owner == "shared"


async def test_turn_participant_archive_roundtrip_legacy_and_reopen(tmp_path: Path) -> None:
    store = _store(tmp_path)
    await store.ensure_schema()
    session = _session()
    await store.create_session(session)

    legacy_user = await store.append_turn(_user_turn("u0", "legacy user"))
    legacy_agent = await store.append_turn(_agent_turn("a0", "legacy agent"))
    explicit_user = await store.append_turn(
        _user_turn(
            "u1",
            "addressed user",
            target_participant_id="agent-1",
            exchange_id="exchange-1",
        )
    )
    explicit_agent = await store.append_turn(
        _agent_turn(
            "a1",
            "private agent run",
            parent_id=explicit_user.id,
            owner="participant:agent-1",
            sender_participant_id="agent-1",
            target_participant_id="user",
            exchange_id="exchange-1",
        )
    )
    bob_agent = await store.append_turn(
        _agent_turn(
            "a2",
            "bob private run",
            owner="participant:bob",
            sender_participant_id="bob",
            exchange_id="exchange-2",
        )
    )

    assert legacy_user.kind is TurnKind.USER_MESSAGE
    assert legacy_user.sender_participant_id == "user"
    assert legacy_agent.kind is TurnKind.AGENT_RUN
    assert legacy_agent.sender_participant_id == "agent"
    assert explicit_user.target_participant_id == "agent-1"
    assert explicit_user.exchange_id == "exchange-1"
    assert explicit_agent.owner == "participant:agent-1"
    assert explicit_agent.sender_participant_id == "agent-1"
    assert explicit_agent.target_participant_id == "user"
    assert explicit_agent.exchange_id == "exchange-1"
    assert bob_agent.owner == "participant:bob"

    history = await store.history(session.id)
    assert [turn.id for turn in history] == [
        TurnId("u0"),
        TurnId("a0"),
        TurnId("u1"),
        TurnId("a1"),
        TurnId("a2"),
    ]

    # Archive axes/entity check: kind/owner/sender/target/exchange.
    archived_store = cast(Any, store)
    entities = list(await archived_store._engine.list())
    turn_entities = {
        str(entity.id): entity
        for entity in entities
        if isinstance(entity, Entity) and str(entity.kind) == "hellen.session.turn"
    }
    agent_entity = turn_entities["a1"]
    assert cast(Any, agent_entity.facets["hellen.session.turn_kind"][0]).value == "agent_run"
    assert cast(Any, agent_entity.facets["hellen.session.turn_owner"][0]).value == (
        "participant:agent-1"
    )
    assert cast(Any, agent_entity.facets["hellen.session.turn_sender_participant_id"][0]).value == (
        "agent-1"
    )
    assert cast(Any, agent_entity.facets["hellen.session.turn_target_participant_id"][0]).value == (
        "user"
    )
    assert cast(Any, agent_entity.facets["hellen.session.turn_exchange"][0]).target == (
        "exchange-1"
    )
    assert "hellen.session.turn_owner" in manifest().canonical_axis_ids
    assert "hellen.session.turn_kind" in manifest().canonical_axis_ids
    assert "hellen.session.turn_sender_participant_id" in manifest().canonical_axis_ids
    assert "hellen.session.turn_target_participant_id" in manifest().canonical_axis_ids

    # JSON reopen preserves all participant/ownership fields and exchange refs.
    reopened = _store(tmp_path)
    reopened_history = await reopened.history(session.id)
    assert reopened_history == history
    reopened_by_id = {turn.id: turn for turn in reopened_history}
    assert reopened_by_id[TurnId("a1")].owner == "participant:agent-1"
    assert reopened_by_id[TurnId("a1")].target_participant_id == "user"
    assert reopened_by_id[TurnId("a1")].exchange_id == "exchange-1"
    assert reopened_by_id[TurnId("u0")].sender_participant_id == "user"
    assert reopened_by_id[TurnId("a0")].sender_participant_id == "agent"

    # ArchiveSessionLog read/history decode preserves fields through LogRecord payload.
    log = ArchiveSessionLog(reopened, clock=lambda: NOW)
    records = await log.read(session.id)
    decoded = turns_from(records, session.id)
    assert decoded == reopened_history

    # Legacy archive entity missing new axes falls back to author-based defaults.
    legacy_entity = store._turn_entity(_user_turn("u-legacy-entity"), seq=9)  # noqa: SLF001
    legacy_entity = replace(legacy_entity, id=EntityId("legacy-turn-id"))
    legacy_facets = dict(legacy_entity.facets)
    for axis in (
        "hellen.session.turn_kind",
        "hellen.session.turn_owner",
        "hellen.session.turn_sender_participant_id",
        "hellen.session.turn_target_participant_id",
        "hellen.session.turn_exchange",
    ):
        legacy_facets.pop(axis, None)
    parsed_legacy = store._turn_from_entity(  # noqa: SLF001
        replace(legacy_entity, facets=legacy_facets)
    )
    assert parsed_legacy.kind is TurnKind.USER_MESSAGE
    assert parsed_legacy.owner == "shared"
    assert parsed_legacy.sender_participant_id == "user"
    assert parsed_legacy.target_participant_id is None
    assert parsed_legacy.exchange_id is None

    legacy_agent_entity = store._turn_entity(_agent_turn("a-legacy-entity"), seq=10)  # noqa: SLF001
    legacy_agent_entity = replace(legacy_agent_entity, id=EntityId("legacy-agent-turn-id"))
    legacy_agent_facets = dict(legacy_agent_entity.facets)
    for axis in (
        "hellen.session.turn_kind",
        "hellen.session.turn_owner",
        "hellen.session.turn_sender_participant_id",
        "hellen.session.turn_target_participant_id",
        "hellen.session.turn_exchange",
    ):
        legacy_agent_facets.pop(axis, None)
    parsed_agent = store._turn_from_entity(  # noqa: SLF001
        replace(legacy_agent_entity, facets=legacy_agent_facets)
    )
    assert parsed_agent.kind is TurnKind.AGENT_RUN
    assert parsed_agent.owner == "shared"
    assert parsed_agent.sender_participant_id == "agent"
    assert parsed_agent.target_participant_id is None
    assert parsed_agent.exchange_id is None


async def test_turn_archive_log_append_owner_fields_and_exchange_owner_check(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    await store.ensure_schema()
    session = _session("s-log")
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
    turn = await log.append_turn(
        session.id,
        author=TurnAuthor.AGENT,
        text="run",
        now=NOW,
        client_id=client,
        frame_id="sha256:frame",
        kind="agent_run",
        owner="participant:agent-1",
        sender_participant_id="agent-1",
        target_participant_id="user",
        exchange_id="exchange-log",
    )
    assert turn.kind is TurnKind.AGENT_RUN
    assert turn.owner == "participant:agent-1"
    assert turn.sender_participant_id == "agent-1"
    assert turn.target_participant_id == "user"
    assert turn.exchange_id == "exchange-log"

    # Same exchange id in another session is rejected by exchange ownership.
    other = _session("s-log-other")
    await store.create_session(other)
    with pytest.raises(ArchiveSessionStoreError, match="exchange"):
        await store.append_turn(
            _agent_turn(
                "a-other",
                owner="shared",
                exchange_id="exchange-log",
            )
        )
    # An entity created in another session cannot be reused by first session.
    # (the append above uses session s-turns mismatch; build a matching turn)
    other_turn = Turn(
        id=TurnId("a-other-owner"),
        session_id=other.id,
        author=TurnAuthor.AGENT,
        text="other",
        created_at=NOW,
        frame_id="sha256:frame",
        exchange_id="exchange-log",
    )
    with pytest.raises(ArchiveSessionStoreError, match="exchange"):
        await store.append_turn(other_turn)
    await log.release(session.id, client_id=client, now=NOW)


def test_context_turn_owner_participant_isolation() -> None:
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={"model": (TextValue(value="echo"),)},
    )
    session = Session(
        id=SessionId("s-turns"),
        role=str(role.address),
        cwd="/work",
        created_at=NOW,
        context_mode=ContextMode.DYNAMIC,
    )
    shared_user = _user_turn("u-shared", "SHARED-MSG")
    alice_private = _agent_turn(
        "a-alice",
        "ALICE-PRIVATE",
        owner="participant:alice",
        sender_participant_id="alice",
    )
    bob_private = _agent_turn(
        "a-bob",
        "BOB-PRIVATE",
        owner="participant:bob",
        sender_participant_id="bob",
    )
    current = _user_turn("u-current", "new message")
    history = (shared_user, alice_private, bob_private)

    shared_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        mode=ContextMode.DYNAMIC,
        raw_tail=0,
    )
    assert "SHARED-MSG" in shared_prompt
    assert "ALICE-PRIVATE" not in shared_prompt
    assert "BOB-PRIVATE" not in shared_prompt

    alice_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        mode=ContextMode.DYNAMIC,
        raw_tail=0,
        owner="participant:alice",
    )
    assert "SHARED-MSG" in alice_prompt
    assert "ALICE-PRIVATE" in alice_prompt
    assert "BOB-PRIVATE" not in alice_prompt
    assert (
        assemble_prompt(
            session,
            role,
            history,
            current,
            mode=ContextMode.DYNAMIC,
            raw_tail=0,
            participant_id="alice",
        )
        == alice_prompt
    )

    bob_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        mode=ContextMode.DYNAMIC,
        raw_tail=0,
        owner="participant:bob",
    )
    assert "SHARED-MSG" in bob_prompt
    assert "BOB-PRIVATE" in bob_prompt
    assert "ALICE-PRIVATE" not in bob_prompt
    # Current user turn stays visible regardless of history owner filter.
    for prompt in (shared_prompt, alice_prompt, bob_prompt):
        assert "new message" in prompt
