"""tau/psi: ADR-0011 Participant DTO and archive storage."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_axis.psi.contracts.alpha import Entity
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import (
    ArchiveSessionStore,
    ArchiveSessionStoreError,
)
from hellen_harness.psi.contracts.alpha import (
    Participant,
    ParticipantKind,
    ParticipantStatus,
    Session,
    SessionId,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
LATER = NOW + timedelta(seconds=5)


def _store(tmp_path: Path) -> ArchiveSessionStore:
    storage = StorageResolver().make_json_storage(tmp_path / "ledger")
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
    )
    return ArchiveSessionStore(engine, clock=lambda: NOW)


def _session(session_id: str = "s-participants") -> Session:
    return Session(
        id=SessionId(session_id),
        role="role-dev",
        cwd="/work",
        created_at=NOW,
    )


def _participant(
    participant_id: str = "p1",
    *,
    session_id: str = "s-participants",
    kind: ParticipantKind = ParticipantKind.AGENT,
    display_name: str = "Agent One",
    role_id: str | None = "role-dev",
    profile_key: str | None = "profile-1",
    status: ParticipantStatus = ParticipantStatus.ACTIVE,
    metadata: dict[str, Any] | None = None,
) -> Participant:
    return Participant(
        participant_id=participant_id,
        session_id=SessionId(session_id),
        kind=kind,
        display_name=display_name,
        role_id=role_id,
        profile_key=profile_key,
        status=status,
        metadata={} if metadata is None else metadata,
    )


def test_participant_dto_validation_and_session_additive_field() -> None:
    assert ParticipantKind.USER.value == "user"
    assert ParticipantKind.AGENT.value == "agent"
    assert ParticipantStatus.ACTIVE.value == "active"
    assert ParticipantStatus.DISABLED.value == "disabled"

    default_user = Participant.default_user(SessionId("s1"))
    assert default_user.participant_id == "user"
    assert default_user.id == "user"
    assert default_user.session_id == SessionId("s1")
    assert default_user.kind is ParticipantKind.USER
    assert default_user.display_name == "User"
    assert default_user.status is ParticipantStatus.ACTIVE
    assert default_user.is_active is True
    assert default_user.metadata == {}

    participant = _participant(
        metadata={"team": "core", "flags": [1, True, None]},
    )
    assert participant.role_id == "role-dev"
    assert participant.profile_key == "profile-1"
    assert participant.kind is ParticipantKind.AGENT
    assert participant.status is ParticipantStatus.ACTIVE
    assert participant.metadata == {"team": "core", "flags": [1, True, None]}
    with pytest.raises(FrozenInstanceError):
        participant.display_name = "changed"  # type: ignore[misc]

    disabled = _participant(status="disabled", role_id=None, profile_key=None)  # type: ignore[arg-type]
    assert disabled.status is ParticipantStatus.DISABLED
    assert disabled.is_active is False

    for bad_id in ("", " ", " p1", "p 1", "p1 "):
        with pytest.raises(ValueError):
            _participant(bad_id)
    with pytest.raises(ValueError):
        Participant(
            participant_id="p1",
            session_id=SessionId(""),
            kind=ParticipantKind.AGENT,
            display_name="Agent",
        )
    with pytest.raises(ValueError):
        _participant(kind="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _participant(status="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _participant(display_name="")
    with pytest.raises(ValueError):
        _participant(role_id=" ")
    with pytest.raises(ValueError):
        _participant(profile_key="")
    with pytest.raises(ValueError):
        Participant(
            participant_id="p1",
            session_id=SessionId("s-participants"),
            kind=ParticipantKind.AGENT,
            display_name="Agent",
            metadata=cast(Any, "not-mapping"),
        )
    with pytest.raises(ValueError):
        _participant(metadata={"bad": b"bytes"})
    with pytest.raises(ValueError):
        _participant(metadata={"bad": float("nan")})

    # Additive Session.participants: default empty, matching session accepted.
    session = _session()
    assert session.participants == ()
    explicit = _participant(
        participant_id="user",
        kind=ParticipantKind.USER,
        display_name="User",
        role_id=None,
        profile_key=None,
    )
    with_participants = Session(
        id=SessionId("s-participants"),
        role="role-dev",
        cwd="/work",
        created_at=NOW,
        participants=(explicit,),
    )
    assert with_participants.participants == (explicit,)
    with pytest.raises(ValueError, match="session_id"):
        Session(
            id=SessionId("other"),
            role="role-dev",
            cwd="/work",
            created_at=NOW,
            participants=(explicit,),
        )


def test_participant_manifest_axes_and_policy() -> None:
    item = manifest()
    assert "hellen.session.participant" in item.canonical_kind_ids
    for axis in (
        "hellen.session.participant_id",
        "hellen.session.participant_session",
        "hellen.session.participant_kind",
        "hellen.session.participant_role_id",
        "hellen.session.participant_profile_key",
        "hellen.session.participant_display_name",
        "hellen.session.participant_status",
        "hellen.session.participant_metadata",
        "hellen.session.participant_order",
        "hellen.session.participant_created_at",
        "hellen.session.participant_updated_at",
    ):
        assert axis in item.canonical_axis_ids
    policies = {str(policy.kind): policy for policy in item.canonical_kind_policies}
    assert "hellen.session.participant" in policies


async def test_participant_roundtrip_order_update_and_json_reopen(tmp_path: Path) -> None:
    store = _store(tmp_path)
    await store.ensure_schema()
    session = _session()
    await store.create_session(session)

    agent1 = _participant(
        "agent-1",
        display_name="Agent One",
        role_id="role-one",
        profile_key="profile-one",
        metadata={"order": 1, "nested": {"ok": True}},
    )
    agent2 = _participant(
        "agent-2",
        kind=ParticipantKind.AGENT,
        display_name="Agent Two",
        role_id="role-two",
        profile_key=None,
        metadata={"order": 2},
    )
    inserted1 = await store.append_participant(agent1)
    # Keyword/session-owner call variant.
    inserted2 = await store.append_participant(
        participant=agent2,
        created_at=NOW,
    )
    user = _participant(
        "user",
        kind=ParticipantKind.USER,
        display_name="User",
        role_id=None,
        profile_key=None,
        metadata={},
    )
    inserted3 = await store.append_participant(session.id, user)
    assert inserted1 == agent1
    assert inserted2 == agent2
    assert inserted3 == user

    listed = await store.list_participants(session.id)
    assert listed == (agent1, agent2, user)
    assert await store.get_participant(session.id, "agent-1") == agent1
    assert await store.get_participant(session.id, "user") == user
    assert await store.get_participant(session.id, "missing") is None

    updated = await store.update_participant_status(
        session.id,
        "agent-2",
        ParticipantStatus.DISABLED,
        updated_at=LATER,
    )
    assert updated.status is ParticipantStatus.DISABLED
    assert updated.participant_id == "agent-2"
    assert await store.list_participants(session.id) == (
        agent1,
        updated,
        user,
    )
    reenabled = await store.set_participant_status(
        session.id,
        "agent-2",
        "active",
        updated_at=LATER,
    )
    assert reenabled.status is ParticipantStatus.ACTIVE
    disabled_again = await store.update_participant_status(
        session.id,
        "agent-2",
        ParticipantStatus.DISABLED,
        updated_at=LATER,
    )
    assert disabled_again.status is ParticipantStatus.DISABLED

    # Session additive participants field reflects explicit archive rows.
    loaded_session = await store.get_session(session.id)
    assert loaded_session is not None
    assert loaded_session.participants == (agent1, disabled_again, user)
    all_sessions = await store.list_sessions()
    assert all_sessions == (loaded_session,)

    # Archive axes reflect owner/session/kind/status/order.
    archived_store = cast(Any, store)
    entities = list(await archived_store._engine.list())
    participant_entities = [
        entity
        for entity in entities
        if isinstance(entity, Entity) and str(entity.kind) == "hellen.session.participant"
    ]
    assert len(participant_entities) == 3
    by_id = {
        entity.facets["hellen.session.participant_id"][0].value: entity  # type: ignore[union-attr]
        for entity in participant_entities
    }
    assert by_id["agent-2"].facets["hellen.session.participant_status"][0].value == ("disabled")  # type: ignore[union-attr]
    assert by_id["agent-2"].facets["hellen.session.participant_kind"][0].value == "agent"  # type: ignore[union-attr]
    assert by_id["agent-2"].facets["hellen.session.participant_session"][0].target == session.id  # type: ignore[union-attr]
    # Order is preserved after status update/reopen.
    reopened = _store(tmp_path)
    reopened_list = await reopened.list_participants(session.id)
    assert [item.participant_id for item in reopened_list] == [
        "agent-1",
        "agent-2",
        "user",
    ]
    assert reopened_list == (agent1, disabled_again, user)
    reopened_session = await reopened.get_session(session.id)
    assert reopened_session is not None
    assert reopened_session.participants == (agent1, disabled_again, user)
    assert await reopened.get_participant(session.id, "agent-1") == agent1


async def test_participant_legacy_implicit_user_and_explicit_list(tmp_path: Path) -> None:
    store = _store(tmp_path)
    await store.ensure_schema()
    legacy = _session("s-legacy")
    await store.create_session(legacy)
    assert (await store.get_session(legacy.id)).participants == ()  # type: ignore[union-attr]

    # Untouched legacy session: implicit active user participant fallback.
    implicit = await store.list_participants(legacy.id)
    assert len(implicit) == 1
    user = implicit[0]
    assert user == Participant.default_user(legacy.id)
    assert user.participant_id == "user"
    assert user.kind is ParticipantKind.USER
    assert user.status is ParticipantStatus.ACTIVE
    assert user.display_name == "User"
    assert await store.get_participant(legacy.id, "user") == user
    assert await store.get_participant(legacy.id, "agent-x") is None
    assert await store.list_participants(legacy.id, include_implicit_legacy=False) == ()

    # Reopen keeps implicit legacy behavior (nothing persisted for it).
    reopened = _store(tmp_path)
    assert await reopened.list_participants(legacy.id) == (user,)
    assert await reopened.list_participants(legacy.id, include_implicit_legacy=False) == ()

    # Once an explicit participant exists, explicit list wins (no implicit mix).
    agent = _participant(
        "legacy-agent",
        session_id=str(legacy.id),
        display_name="Legacy Agent",
        role_id=None,
        profile_key=None,
        metadata={"migrated": True},
    )
    await store.append_participant(agent)
    assert await store.list_participants(legacy.id) == (agent,)
    assert await store.get_participant(legacy.id, "user") is None
    reopened_after = _store(tmp_path)
    assert await reopened_after.list_participants(legacy.id) == (agent,)
    assert (await reopened_after.get_session(legacy.id)).participants == (agent,)  # type: ignore[union-attr]

    # Explicit user participant also works and suppresses implicit fallback.
    explicit_user_session = _session("s-explicit-user")
    explicit_user = _participant(
        "user",
        session_id=str(explicit_user_session.id),
        kind=ParticipantKind.USER,
        display_name="Explicit User",
        role_id=None,
        profile_key=None,
    )
    created = await store.create_session(
        Session(
            id=explicit_user_session.id,
            role="role-dev",
            cwd="/work",
            created_at=NOW,
            participants=(explicit_user,),
        )
    )
    assert created.participants == (explicit_user,)
    assert await store.list_participants(explicit_user_session.id) == (explicit_user,)
    reopened_explicit = _store(tmp_path)
    assert (await reopened_explicit.get_session(explicit_user_session.id)).participants == (  # type: ignore[union-attr]
        explicit_user,
    )


async def test_participant_duplicates_ownership_and_invalid_updates(tmp_path: Path) -> None:
    store = _store(tmp_path)
    await store.ensure_schema()
    first = _session("s-first")
    second = _session("s-second")
    await store.create_session(first)
    await store.create_session(second)

    p1 = _participant("shared-id", session_id=str(first.id))
    await store.append_participant(p1)
    with pytest.raises(ArchiveSessionStoreError, match="already exists"):
        await store.append_participant(p1)
    with pytest.raises(ArchiveSessionStoreError, match="already exists"):
        await store.append_participant(first.id, p1)

    # Same participant_id is allowed in another session.
    p_other = _participant("shared-id", session_id=str(second.id))
    await store.append_participant(p_other)
    assert await store.get_participant(first.id, "shared-id") == p1
    assert await store.get_participant(second.id, "shared-id") == p_other

    # Unknown session / ownership mismatch rejected on append.
    missing = _participant("missing-session-p", session_id="s-missing")
    with pytest.raises(ArchiveSessionStoreError, match="owner session"):
        await store.append_participant(missing)
    mismatch = _participant("mismatch", session_id=str(first.id))
    with pytest.raises(ArchiveSessionStoreError, match="does not match"):
        await store.append_participant(second.id, mismatch)
    with pytest.raises(ValueError, match="Participant"):
        await store.append_participant(None, None)

    # Cross-session get/list never leaks; missing session has no implicit user.
    assert await store.get_participant(second.id, "mismatch") is None
    assert await store.list_participants(SessionId("s-missing")) == ()
    assert await store.get_participant(SessionId("s-missing"), "user") is None

    # update-status ownership and validation errors.
    with pytest.raises(ArchiveSessionStoreError, match="not found"):
        await store.update_participant_status(
            second.id,
            "mismatch",
            ParticipantStatus.DISABLED,
        )
    with pytest.raises(ArchiveSessionStoreError, match="session"):
        await store.update_participant_status(
            SessionId("s-missing"),
            "shared-id",
            ParticipantStatus.DISABLED,
        )
    with pytest.raises(ValueError, match="invalid participant status"):
        await store.update_participant_status(
            first.id,
            "shared-id",
            "bogus",
        )
    # Legacy implicit user cannot be updated until materialized.
    with pytest.raises(ArchiveSessionStoreError, match="not found"):
        await store.update_participant_status(
            second.id,
            "user",
            ParticipantStatus.DISABLED,
        )

    # Duplicate participants in Session explicit list rejected before session write.
    bad_session_id = SessionId("s-bad")
    duplicate_session = Session(
        id=bad_session_id,
        role="role-dev",
        cwd="/work",
        created_at=NOW,
        participants=(
            _participant("dup", session_id=str(bad_session_id)),
            _participant("dup", session_id=str(bad_session_id)),
        ),
    )
    with pytest.raises(ArchiveSessionStoreError, match="duplicate"):
        await store.create_session(duplicate_session)
    assert await store.get_session(bad_session_id) is None
