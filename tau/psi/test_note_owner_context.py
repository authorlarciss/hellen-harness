"""tau/psi: ADR-0011 Note private memory, owner isolation and context block."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import (
    ArchiveSessionStore,
    ArchiveSessionStoreError,
)
from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    ContextSettings,
    DynOwner,
    Effect,
    EffectId,
    EffectKind,
    Note,
    NoteAuthor,
    NoteId,
    Participant,
    ParticipantKind,
    Pin,
    PinId,
    ResponderReply,
    RoleSpec,
    Session,
    SessionId,
    StreamChunk,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
LATER = NOW + timedelta(minutes=5)


class Capture:
    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return ResponderReply(text="ok")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(text="ok")


def _store(tmp_path: Path) -> ArchiveSessionStore:
    storage = StorageResolver().make_json_storage(tmp_path / "ledger")
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
    )
    return ArchiveSessionStore(engine, clock=lambda: LATER)


def _session(session_id: str = "s-notes") -> Session:
    return Session(
        id=SessionId(session_id),
        role="role-dev",
        cwd="/work",
        created_at=NOW,
    )


def _note(
    note_id: str,
    text: str,
    *,
    session_id: str = "s-notes",
    owner: DynOwner | str = "shared",
    author: NoteAuthor = NoteAuthor.AGENT,
    supersedes: NoteId | None = None,
    updated_at: datetime | None = None,
) -> Note:
    return Note(
        id=NoteId(note_id),
        session_id=SessionId(session_id),
        text=text,
        created_at=NOW,
        updated_at=updated_at or NOW,
        author=author,
        supersedes=supersedes,
        owner=DynOwner.coerce(owner),
    )


def _participant(participant_id: str, *, session_id: str) -> Participant:
    return Participant(
        participant_id=participant_id,
        session_id=SessionId(session_id),
        kind=ParticipantKind.AGENT,
        display_name=participant_id.title(),
    )


def test_note_dto_validation_and_archive_axes() -> None:
    item = manifest()
    for axis in (
        "hellen.session.note_owner",
        "hellen.session.note_author",
        "hellen.session.note_supersedes",
        "hellen.session.note_order",
        "hellen.session.note_created_at",
        "hellen.session.note_updated_at",
    ):
        assert axis in item.canonical_axis_ids
    policies = {str(policy.kind): policy for policy in item.canonical_kind_policies}
    assert policies["hellen.session.note"].mutation.value == "mutable"

    note = Note(
        id=NoteId("n1"),
        session_id=SessionId("s1"),
        text="remember",
        created_at=NOW,
    )
    assert note.author is NoteAuthor.USER
    assert note.owner == "shared"
    assert note.updated_at == NOW
    assert note.supersedes is None

    explicit = _note(
        "n2",
        "private",
        owner="participant:alice",
        author=NoteAuthor.AGENT,
        supersedes=NoteId("n1"),
        updated_at=LATER,
    )
    assert explicit.owner == "participant:alice"
    assert explicit.author is NoteAuthor.AGENT
    assert explicit.supersedes == NoteId("n1")
    assert explicit.updated_at == LATER

    with pytest.raises(ValueError):
        Note(
            id=NoteId("bad"),
            session_id=SessionId("s1"),
            text=" ",
            created_at=NOW,
        )
    with pytest.raises(ValueError):
        Note(
            id=NoteId("bad"),
            session_id=SessionId("s1"),
            text="x",
            created_at=NOW,
            owner="alice",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        Note(
            id=NoteId("bad"),
            session_id=SessionId("s1"),
            text="x",
            created_at=NOW,
            supersedes=NoteId("bad"),
        )
    with pytest.raises(ValueError):
        Note(
            id=NoteId("bad"),
            session_id=SessionId("s1"),
            text="x",
            created_at=LATER,
            updated_at=NOW,
        )
    with pytest.raises(ValueError):
        Note(
            id=NoteId("bad"),
            session_id=SessionId("s1"),
            text="x",
            created_at=NOW,
            author="tool",  # type: ignore[arg-type]
        )


async def test_note_store_owner_isolation_legacy_reopen_update_and_supersede(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    await store.ensure_schema()
    session = _session()
    await store.create_session(session)

    shared = _note("n-shared", "SHARED-NOTE", author=NoteAuthor.USER)
    alice = _note(
        "n-alice",
        "ALICE-NOTE",
        owner="participant:alice",
        author=NoteAuthor.AGENT,
    )
    bob = _note(
        "n-bob",
        "BOB-NOTE",
        owner="participant:bob",
        author=NoteAuthor.AGENT,
    )
    assert await store.append_note(shared) == shared
    assert await store.append_note(session.id, alice) == alice
    assert await store.append_note(note=bob) == bob

    assert [item.id for item in await store.list_notes(session.id)] == [
        NoteId("n-shared"),
        NoteId("n-alice"),
        NoteId("n-bob"),
    ]
    assert [item.id for item in await store.list_notes(session.id, owner="shared")] == [
        NoteId("n-shared")
    ]
    assert [item.id for item in await store.list_notes(session.id, owner="participant:alice")] == [
        NoteId("n-alice")
    ]
    assert [item.id for item in await store.list_notes(session.id, owner="participant:bob")] == [
        NoteId("n-bob")
    ]
    # get_note visibility: shared is visible; foreign private is hidden.
    assert await store.get_note(session.id, shared.id, owner="participant:alice") == shared
    assert await store.get_note(session.id, alice.id, owner="participant:alice") == alice
    assert await store.get_note(session.id, alice.id, owner="participant:bob") is None
    assert await store.get_note(session.id, bob.id, owner="participant:alice") is None
    assert await store.get_note(session.id, alice.id) == alice
    assert await store.get_note(SessionId("other"), alice.id) is None
    assert await store.get_note(session.id, NoteId("missing")) is None

    # Mutable update in place keeps id/owner/author/order and bumps updated_at.
    updated = await store.update_note(
        session.id,
        alice.id,
        "ALICE-UPDATED",
        owner="participant:alice",
        updated_at=LATER,
    )
    assert updated.id == alice.id
    assert updated.text == "ALICE-UPDATED"
    assert updated.created_at == alice.created_at
    assert updated.updated_at == LATER
    assert updated.owner == "participant:alice"
    assert updated.author is NoteAuthor.AGENT
    with pytest.raises(ArchiveSessionStoreError, match="another owner"):
        await store.update_note(
            session.id,
            alice.id,
            "hijack",
            owner="participant:bob",
        )
    with pytest.raises(ArchiveSessionStoreError, match="not found"):
        await store.update_note(session.id, NoteId("missing"), "x")

    # Supersede appends replacement and active_only hides old note.
    replacement = _note(
        "n-shared-2",
        "SHARED-NOTE-2",
        author=NoteAuthor.USER,
        supersedes=shared.id,
    )
    await store.append_note(replacement)
    assert [item.id for item in await store.list_notes(session.id, active_only=True)] == [
        NoteId("n-alice"),
        NoteId("n-bob"),
        NoteId("n-shared-2"),
    ]
    assert [item.id for item in await store.list_notes(session.id, owner="shared")] == [
        NoteId("n-shared"),
        NoteId("n-shared-2"),
    ]
    with pytest.raises(ArchiveSessionStoreError, match="another owner"):
        await store.append_note(
            _note(
                "n-bad-supersede",
                "bad",
                owner="participant:alice",
                supersedes=shared.id,
            )
        )
    with pytest.raises(ArchiveSessionStoreError, match="not found"):
        await store.append_note(
            _note(
                "n-bad-target",
                "bad",
                supersedes=NoteId("missing"),
            )
        )
    with pytest.raises(ArchiveSessionStoreError, match="already exists"):
        await store.append_note(shared)

    revised = await store.revise_note(
        session.id,
        bob.id,
        "BOB-REVISED",
        new_id=NoteId("n-bob-2"),
    )
    assert revised.supersedes == bob.id
    assert revised.owner == "participant:bob"
    assert revised.text == "BOB-REVISED"
    assert revised.author is NoteAuthor.AGENT
    assert revised.updated_at == LATER

    # JSON reopen roundtrip preserves owner/author/order/supersedes/updated_at.
    reopened = _store(tmp_path)
    reopened_notes = await reopened.list_notes(session.id)
    assert [item.id for item in reopened_notes] == [
        NoteId("n-shared"),
        NoteId("n-alice"),
        NoteId("n-bob"),
        NoteId("n-shared-2"),
        NoteId("n-bob-2"),
    ]
    by_id = {item.id: item for item in reopened_notes}
    assert by_id[alice.id].text == "ALICE-UPDATED"
    assert by_id[alice.id].updated_at == LATER
    assert by_id[shared.id].author is NoteAuthor.USER
    assert by_id[alice.id].owner == "participant:alice"
    assert by_id[replacement.id].supersedes == shared.id
    assert by_id[revised.id].supersedes == bob.id
    assert [item.id for item in await reopened.list_notes(session.id, active_only=True)] == [
        NoteId("n-alice"),
        NoteId("n-shared-2"),
        NoteId("n-bob-2"),
    ]

    # Legacy entity missing note_owner/note_author/supersedes/updated_at reads defaults.
    legacy_entity = store._note_entity(  # noqa: SLF001
        _note("n-legacy", "LEGACY"),
        order=9,
        created_at=NOW,
        updated_at=NOW,
    )
    legacy_facets = dict(legacy_entity.facets)
    for axis in (
        "hellen.session.note_owner",
        "hellen.session.note_author",
        "hellen.session.note_supersedes",
        "hellen.session.note_order",
        "hellen.session.note_updated_at",
    ):
        legacy_facets.pop(axis, None)
    parsed = store._note_from_entity(  # noqa: SLF001
        replace(legacy_entity, facets=legacy_facets)
    )
    assert parsed.owner == "shared"
    assert parsed.author is NoteAuthor.USER
    assert parsed.supersedes is None
    assert parsed.updated_at == parsed.created_at
    assert parsed.text == "LEGACY"


async def test_note_runtime_api_private_context_memory_block_and_reopen(
    tmp_path: Path,
) -> None:
    capture = Capture()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(RoleSpec(id="role-assistant", model="echo"))
    session = await runtime.create_session("role-assistant", cwd="/work")
    await runtime.append_participant(
        session.id,
        _participant("alice", session_id=str(session.id)),
    )
    await runtime.set_context(
        session.id,
        ContextSettings(mode=ContextMode.DYNAMIC, raw_tail=0),
    )

    shared = await runtime.write_note(
        session.id,
        "SHARED-NOTE",
        note_id=NoteId("n-shared"),
        author=NoteAuthor.USER,
        owner="shared",
    )
    alice = await runtime.append_note(
        session.id,
        "ALICE-NOTE",
        note_id=NoteId("n-alice"),
        author=NoteAuthor.AGENT,
        owner=DynOwner.participant("alice"),
    )
    bob = await runtime.append_note(
        session.id,
        _note(
            "n-bob",
            "BOB-NOTE",
            session_id=str(session.id),
            owner="participant:bob",
        ),
    )
    assert shared.owner == "shared"
    assert alice.owner == "participant:alice"
    assert bob.owner == "participant:bob"

    assert [note.text for note in await runtime.notes(session.id)] == [
        "SHARED-NOTE",
        "ALICE-NOTE",
        "BOB-NOTE",
    ]
    assert [note.text for note in await runtime.notes(session.id, owner="shared")] == [
        "SHARED-NOTE"
    ]
    assert [note.text for note in await runtime.notes(session.id, owner="participant:alice")] == [
        "ALICE-NOTE"
    ]
    assert [note.text for note in await runtime.list_notes(session.id)] == [
        "SHARED-NOTE",
        "ALICE-NOTE",
        "BOB-NOTE",
    ]
    assert await runtime.get_note(session.id, alice.id) == alice
    assert await runtime.get_note(session.id, alice.id, owner="participant:alice") == alice
    assert await runtime.get_note(session.id, alice.id, owner="participant:bob") is None

    # Context: alice sees shared + own private notes; bob's private hidden.
    await runtime.send(session.id, "to alice", participant_id="alice")
    alice_prompt = capture.requests[-1].prompt
    assert "SHARED-NOTE" in alice_prompt
    assert "ALICE-NOTE" in alice_prompt
    assert "BOB-NOTE" not in alice_prompt
    assert "notes:\n- SHARED-NOTE\n- ALICE-NOTE\n" in alice_prompt

    # Legacy/default send sees shared notes only.
    await runtime.send(session.id, "legacy")
    legacy_prompt = capture.requests[-1].prompt
    assert "SHARED-NOTE" in legacy_prompt
    assert "ALICE-NOTE" not in legacy_prompt
    assert "BOB-NOTE" not in legacy_prompt

    # Mutable update changes note in place; supersede/replace hides old in context.
    updated = await runtime.update_note(
        session.id,
        alice.id,
        "ALICE-UPDATED",
        owner="participant:alice",
    )
    assert updated.text == "ALICE-UPDATED"
    assert updated.id == alice.id

    replacement = await runtime.supersede_note(
        session.id,
        shared.id,
        "SHARED-NOTE-2",
        new_id=NoteId("n-shared-2"),
        author=NoteAuthor.USER,
        owner="shared",
    )
    assert replacement.supersedes == shared.id
    assert replacement.owner == "shared"
    active_shared = await runtime.notes(session.id, owner="shared")
    assert [item.id for item in active_shared] == [NoteId("n-shared-2")]
    all_shared = await runtime.notes(session.id, owner="shared", active_only=False)
    assert [item.id for item in all_shared] == [NoteId("n-shared"), NoteId("n-shared-2")]

    await runtime.send(session.id, "to alice after", participant_id="alice")
    alice_after = capture.requests[-1].prompt
    assert "ALICE-UPDATED" in alice_after
    assert "ALICE-NOTE" not in alice_after
    assert "SHARED-NOTE-2" in alice_after
    assert "SHARED-NOTE\n" not in alice_after
    assert "BOB-NOTE" not in alice_after

    # Revise bob via owner-scoped public API; foreign owner rejected.
    bob_revised = await runtime.revise_note(
        session.id,
        bob.id,
        "BOB-REVISED",
        new_id=NoteId("n-bob-2"),
        owner="participant:bob",
    )
    assert bob_revised.supersedes == bob.id
    assert bob_revised.owner == "participant:bob"
    with pytest.raises(ValueError):
        await runtime.revise_note(
            session.id,
            bob_revised.id,
            "hijack",
            owner="participant:alice",
        )

    # Reopen preserves notes and owner isolation.
    reopened = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=Capture(),
    )
    reopened_notes = await reopened.notes(session.id)
    assert [(item.id, item.text, item.owner) for item in reopened_notes] == [
        (NoteId("n-alice"), "ALICE-UPDATED", "participant:alice"),
        (NoteId("n-shared-2"), "SHARED-NOTE-2", "shared"),
        (NoteId("n-bob-2"), "BOB-REVISED", "participant:bob"),
    ]
    assert await reopened.get_note(session.id, alice.id, owner="participant:bob") is None


def test_assemble_prompt_notes_block_order_and_visibility() -> None:
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={"persona": (TextValue(value="developer"),)},
    )
    session = Session(
        id=SessionId("s-ctx"),
        role=str(role.address),
        cwd="/work",
        created_at=NOW,
        role_rev=1,
    )
    history = (
        Turn(
            id=TurnId("t-1"),
            session_id=session.id,
            author=TurnAuthor.USER,
            text="first",
            created_at=NOW,
        ),
    )
    current = Turn(
        id=TurnId("t-2"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="current",
        created_at=NOW,
    )
    pins = (
        Pin(
            id=PinId("p-1"),
            session_id=session.id,
            text="PIN-ONE",
            created_at=NOW,
        ),
    )
    effects = (
        Effect(
            id=EffectId("e-1"),
            session_id=session.id,
            kind=EffectKind.WRITE,
            path="src/a.py",
            undo_ref="git:abc",
            created_at=NOW,
        ),
    )
    shared = _note("n-shared", "SHARED-CONTEXT", session_id=str(session.id))
    alice = _note(
        "n-alice",
        "ALICE-CONTEXT",
        session_id=str(session.id),
        owner="participant:alice",
    )
    bob = _note(
        "n-bob",
        "BOB-CONTEXT",
        session_id=str(session.id),
        owner="participant:bob",
    )
    old_shared = _note(
        "n-old",
        "OLD-CONTEXT",
        session_id=str(session.id),
        supersedes=None,
    )
    new_shared = _note(
        "n-new",
        "NEW-CONTEXT",
        session_id=str(session.id),
        supersedes=old_shared.id,
    )
    notes = (shared, alice, bob, old_shared, new_shared)

    default_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        pins=pins,
        effects=effects,
        notes=notes,
    )
    assert "SHARED-CONTEXT" in default_prompt
    assert "NEW-CONTEXT" in default_prompt
    assert "OLD-CONTEXT" not in default_prompt
    assert "ALICE-CONTEXT" not in default_prompt
    assert "BOB-CONTEXT" not in default_prompt
    notes_index = default_prompt.index("notes:")
    assert default_prompt.index("pins:") < default_prompt.index("effects:") < notes_index
    assert notes_index < default_prompt.index("history:")
    assert default_prompt.index("notes:") < default_prompt.index("current user:")
    assert "notes:\n- SHARED-CONTEXT\n- NEW-CONTEXT\nhistory:" in default_prompt

    alice_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        pins=pins,
        effects=effects,
        notes=notes,
        participant_id="alice",
    )
    assert "SHARED-CONTEXT" in alice_prompt
    assert "ALICE-CONTEXT" in alice_prompt
    assert "BOB-CONTEXT" not in alice_prompt
    assert "OLD-CONTEXT" not in alice_prompt

    bob_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        notes=notes,
        context_owner="participant:bob",
    )
    assert "SHARED-CONTEXT" in bob_prompt
    assert "BOB-CONTEXT" in bob_prompt
    assert "ALICE-CONTEXT" not in bob_prompt


# Keep imports at use sites explicit for imported DTO aliases in this module.
from hellen_harness.psi.contracts.alpha import Turn, TurnAuthor, TurnId  # noqa: E402
