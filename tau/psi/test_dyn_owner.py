"""tau/psi: ADR-0011 DynOwner visibility for dyn/range summaries."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    DynAuthor,
    DynId,
    DynOwner,
    DynStatus,
    DynTurn,
    ResponderReply,
    RoleSpec,
    Session,
    SessionId,
    StreamChunk,
    Turn,
    TurnAuthor,
    TurnId,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Capture:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.prompts.append(request.prompt)
        return ResponderReply(text="ok")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.prompts.append(request.prompt)
        yield StreamChunk(text="ok")


def _turn(session_id: str, index: int) -> Turn:
    return Turn(
        id=TurnId(f"t-{index}"),
        session_id=SessionId(session_id),
        author=TurnAuthor.USER,
        text=f"raw-{index}",
        created_at=NOW,
    )


def _dyn(
    *,
    dyn_id: str = "dyn-1",
    session_id: str = "s1",
    start: str = "t-0",
    end: str = "t-2",
    covers_from: int = 0,
    covers_to: int = 2,
    text: str = "summary text",
    owner: DynOwner | str | None = None,
    supersedes: DynId | None = None,
) -> DynTurn:
    kwargs: dict[str, object] = {}
    if owner is not None:
        kwargs["owner"] = owner
    return DynTurn(
        id=DynId(dyn_id),
        session_id=SessionId(session_id),
        static_turn_id=TurnId(start),
        covers_from=covers_from,
        covers_to=covers_to,
        text=text,
        author=DynAuthor.AGENT,
        created_at=NOW,
        supersedes=supersedes,
        start_turn_id=TurnId(start),
        end_turn_id=TurnId(end),
        status=DynStatus.ACTIVE,
        **kwargs,  # type: ignore[arg-type]
    )


def test_dyn_owner_validation_helpers_and_legacy_default() -> None:
    shared = DynOwner.SHARED
    assert shared == "shared"
    assert shared.value == "shared"
    assert shared.is_shared is True
    assert shared.visibility == "shared"
    assert shared.participant_id is None
    assert DynOwner.shared() == "shared"
    assert DynOwner("shared") == shared

    alice = DynOwner.participant("alice")
    assert alice == "participant:alice"
    assert alice.value == "participant:alice"
    assert alice.is_shared is False
    assert alice.visibility == "participant"
    assert alice.participant_id == "alice"
    assert DynOwner("participant:team-1") == "participant:team-1"
    assert DynOwner.coerce("participant:bob") == "participant:bob"

    for bad in ("", "alice", "participant:", "participant: ", " participant:a", "shared:x"):
        with pytest.raises(ValueError):
            DynOwner(bad)
    with pytest.raises(ValueError):
        DynOwner.participant("")
    with pytest.raises(ValueError):
        DynOwner.participant("a b")
    with pytest.raises(ValueError):
        DynOwner(123)

    legacy = _dyn(dyn_id="legacy")
    assert legacy.owner == "shared"
    assert legacy.owner is DynOwner.SHARED
    assert legacy.is_shared_owner is True
    assert legacy.owner_participant_id is None
    explicit = _dyn(dyn_id="alice", owner="participant:alice")
    assert isinstance(explicit.owner, DynOwner)
    assert explicit.owner.participant_id == "alice"
    assert explicit.owner_participant_id == "alice"
    assert explicit.is_shared_owner is False
    with pytest.raises(ValueError, match="invalid dyn owner"):
        _dyn(dyn_id="bad", owner="bad-owner")
    assert _dyn(dyn_id="none", owner=None).owner == "shared"


async def test_owner_archive_reopen_range_and_overlap_by_owner(tmp_path: Path) -> None:
    assert "hellen.session.summary_owner" in manifest().canonical_axis_ids
    capture = Capture()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    await runtime.send(session.id, "one")
    await runtime.send(session.id, "two")
    turns = await runtime.history(session.id)
    assert len(turns) == 4

    shared = await runtime.write_summary(
        session.id,
        start_turn=turns[1].id,
        end_turn=turns[2].id,
        text="shared range",
    )
    assert shared.owner == "shared"
    alice = await runtime.write_summary(
        session.id,
        start_turn=turns[1].id,
        end_turn=turns[2].id,
        text="alice range",
        owner="participant:alice",
    )
    assert alice.owner == DynOwner.participant("alice")
    assert alice.covers_from == shared.covers_from
    assert alice.covers_to == shared.covers_to

    # Same owner overlap is rejected; different owner overlap is allowed.
    with pytest.raises(ValueError, match="overlap"):
        await runtime.write_summary(
            session.id,
            start_turn=turns[1].id,
            end_turn=turns[2].id,
            text="shared duplicate",
            owner="shared",
        )
    with pytest.raises(ValueError, match="overlap"):
        await runtime.write_summary(
            session.id,
            start_turn=turns[2].id,
            end_turn=turns[3].id,
            text="alice overlap",
            owner="participant:alice",
        )

    # Cross-owner supersedes rejected; same-owner supersedes allowed.
    with pytest.raises(ValueError, match="owner"):
        await runtime.write_summary(
            session.id,
            start_turn=turns[1].id,
            end_turn=turns[2].id,
            text="bad supersede",
            owner="participant:alice",
            supersedes=shared.id,
        )
    replacement = await runtime.write_summary(
        session.id,
        start_turn=turns[1].id,
        end_turn=turns[2].id,
        text="alice replacement",
        owner="participant:alice",
        supersedes=alice.id,
    )
    assert replacement.supersedes == alice.id
    assert replacement.owner == "participant:alice"

    bob_per_turn = await runtime.write_summary(
        session.id,
        turns[0].id,
        "bob per turn",
        owner="participant:bob",
    )
    assert bob_per_turn.owner == "participant:bob"

    # JSON reopen preserves owner/range/supersedes axes.
    reopened = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    all_dyns = await reopened.summaries(session.id)
    by_id = {str(item.id): item for item in all_dyns}
    assert by_id[str(shared.id)].owner == "shared"
    assert by_id[str(replacement.id)].owner == "participant:alice"
    assert by_id[str(replacement.id)].supersedes == alice.id
    assert by_id[str(bob_per_turn.id)].owner == "participant:bob"
    assert by_id[str(bob_per_turn.id)].is_range is False

    shared_only = await reopened.summaries(session.id, owner="shared")
    assert [item.id for item in shared_only] == [shared.id]
    alice_only = await reopened.summaries(session.id, owner=DynOwner.participant("alice"))
    assert {item.id for item in alice_only} == {alice.id, replacement.id}
    bob_only = await reopened.summaries(session.id, owner="participant:bob")
    assert [item.id for item in bob_only] == [bob_per_turn.id]

    # Archive entity has summary_owner facet; legacy missing owner defaults shared.
    archived_store = cast(Any, reopened.sessions._log)._store
    entities = list(await archived_store._engine.list())
    owner_facets = [
        e.facets.get("hellen.session.summary_owner")
        for e in entities
        if e.facets.get("hellen.session.summary_owner")
    ]
    assert owner_facets
    assert any(
        facet and getattr(facet[0], "value", None) == "participant:alice" for facet in owner_facets
    )

    legacy_dyn = _dyn(dyn_id="legacy-entity", session_id=str(session.id))
    store = archived_store
    entity = store._dyn_entity(legacy_dyn)  # noqa: SLF001
    legacy_facets = dict(entity.facets)
    legacy_facets.pop("hellen.session.summary_owner", None)
    legacy_entity = replace(entity, facets=legacy_facets)
    parsed = store._dyn_from_entity(legacy_entity)  # noqa: SLF001
    assert parsed.owner == "shared"


def test_context_owner_isolation_shared_participant_and_legacy() -> None:
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={"model": (TextValue(value="echo"),)},
    )
    session = Session(
        id=SessionId("s1"),
        role=str(role.address),
        cwd="/work",
        created_at=NOW,
    )
    history = tuple(_turn("s1", i) for i in range(3))
    current = _turn("s1", 9)
    shared = _dyn(dyn_id="shared", text="SHARED-RANGE", owner="shared")
    alice = _dyn(
        dyn_id="alice",
        text="ALICE-RANGE",
        owner="participant:alice",
    )
    bob = _dyn(dyn_id="bob", text="BOB-RANGE", owner="participant:bob")

    default_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(shared, alice, bob),
        raw_tail=0,
    )
    assert "SHARED-RANGE" in default_prompt
    assert "ALICE-RANGE" not in default_prompt
    assert "BOB-RANGE" not in default_prompt
    assert "raw-0" not in default_prompt

    shared_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(shared, alice, bob),
        raw_tail=0,
        owner="shared",
    )
    assert shared_prompt == default_prompt

    alice_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(shared, alice, bob),
        raw_tail=0,
        owner=DynOwner.participant("alice"),
    )
    assert "ALICE-RANGE" in alice_prompt
    assert "SHARED-RANGE" not in alice_prompt
    assert "BOB-RANGE" not in alice_prompt
    assert "raw-0" not in alice_prompt
    assert (
        assemble_prompt(
            session,
            role,
            history,
            current,
            dyn=(shared, alice, bob),
            raw_tail=0,
            participant_id="alice",
        )
        == alice_prompt
    )

    # Participant owner with no matching summary falls back to raw, never shared.
    bob_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(shared, alice),
        raw_tail=0,
        owner="participant:bob",
    )
    assert all(f"raw-{i}" in bob_prompt for i in range(3))
    assert "SHARED-RANGE" not in bob_prompt
    assert "ALICE-RANGE" not in bob_prompt

    # Static mode ignores dyn for both owners.
    static_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(shared, alice),
        mode=ContextMode.STATIC,
        raw_tail=0,
        owner="participant:alice",
    )
    assert all(f"raw-{i}" in static_prompt for i in range(3))
    assert "ALICE-RANGE" not in static_prompt

    with pytest.raises(ValueError):
        assemble_prompt(
            session,
            role,
            history,
            current,
            dyn=(shared,),
            raw_tail=0,
            owner="invalid",
        )
    with pytest.raises(ValueError, match="conflicts"):
        assemble_prompt(
            session,
            role,
            history,
            current,
            dyn=(shared,),
            raw_tail=0,
            owner="participant:bob",
            participant_id="alice",
        )


def test_context_owner_isolation_per_turn_and_supersedes() -> None:
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    session = Session(
        id=SessionId("s1"),
        role=str(role.address),
        cwd="/work",
        created_at=NOW,
    )
    history = (_turn("s1", 0), _turn("s1", 1))
    current = _turn("s1", 2)
    shared = _dyn(
        dyn_id="shared-pt",
        start="t-1",
        end="t-1",
        covers_from=1,
        covers_to=1,
        text="SHARED-PER-TURN",
        owner="shared",
    )
    alice = _dyn(
        dyn_id="alice-pt",
        start="t-0",
        end="t-0",
        covers_from=0,
        covers_to=0,
        text="ALICE-PER-TURN",
        owner="participant:alice",
    )
    shared_prompt = assemble_prompt(
        session, role, history, current, dyn=(shared, alice), raw_tail=0
    )
    assert "SHARED-PER-TURN" in shared_prompt
    assert "ALICE-PER-TURN" not in shared_prompt
    assert "raw-0" in shared_prompt
    assert "raw-1" not in shared_prompt

    alice_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(shared, alice),
        raw_tail=0,
        owner="participant:alice",
    )
    assert "ALICE-PER-TURN" in alice_prompt
    assert "SHARED-PER-TURN" not in alice_prompt
    assert "raw-0" not in alice_prompt
    assert "raw-1" in alice_prompt

    # Supersedes chain is owner-scoped: shared old/new replacement only affects shared.
    old_shared = _dyn(
        dyn_id="old-shared",
        start="t-0",
        end="t-1",
        covers_from=0,
        covers_to=1,
        text="OLD-SHARED",
        owner="shared",
    )
    new_shared = _dyn(
        dyn_id="new-shared",
        start="t-0",
        end="t-1",
        covers_from=0,
        covers_to=1,
        text="NEW-SHARED",
        owner="shared",
        supersedes=old_shared.id,
    )
    old_alice = _dyn(
        dyn_id="old-alice",
        start="t-0",
        end="t-1",
        covers_from=0,
        covers_to=1,
        text="OLD-ALICE",
        owner="participant:alice",
    )
    shared_replaced = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(old_shared, new_shared, old_alice),
        raw_tail=0,
    )
    assert "NEW-SHARED" in shared_replaced
    assert "OLD-SHARED" not in shared_replaced
    assert "OLD-ALICE" not in shared_replaced

    alice_unreplaced = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(old_shared, new_shared, old_alice),
        raw_tail=0,
        owner="participant:alice",
    )
    assert "OLD-ALICE" in alice_unreplaced
    assert "NEW-SHARED" not in alice_unreplaced
