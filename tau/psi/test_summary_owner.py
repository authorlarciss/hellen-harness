"""tau/psi: ADR-0011 Summary owner and owner-scoped context."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.beta.public.summaries import SUMMARY_AXES, SummaryRepository
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    ContextSettings,
    DynOwner,
    Participant,
    ParticipantKind,
    ResponderReply,
    RoleSpec,
    Session,
    SessionId,
    Snapshot,
    StreamChunk,
    Summary,
    SummaryId,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.iota import line_hash

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Capture:
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.reply = "range summary text"

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.prompts.append(request.prompt)
        return ResponderReply(text=self.reply)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.prompts.append(request.prompt)
        yield StreamChunk(text=self.reply)


def _turn(session_id: str, index: int, *, owner: DynOwner | str = "shared") -> Turn:
    return Turn(
        id=TurnId(f"t-{index}"),
        session_id=SessionId(session_id),
        author=TurnAuthor.USER,
        text=f"raw-{index}",
        created_at=NOW,
        owner=DynOwner.coerce(owner),
    )


def _summary(
    summary_id: str,
    *,
    session_id: str = "s1",
    turns: tuple[Turn, ...],
    history: tuple[Turn, ...] | None = None,
    text: str = "summary text",
    owner: DynOwner | str | None = None,
    snapshot_hash: str | None = None,
    orphaned: bool = False,
) -> Summary:
    source_history = history or turns
    end_index = max(
        index for index, turn in enumerate(source_history) if turn.id in {t.id for t in turns}
    )
    works = {"owner": DynOwner.coerce(owner)} if owner is not None else {}
    return Summary(
        id=SummaryId(summary_id),
        text=text,
        turns=tuple(turn.id for turn in turns),
        snapshot=Snapshot(
            line_hash=snapshot_hash or line_hash(source_history[: end_index + 1]),
            context_mode=ContextMode.DYNAMIC,
            tip=turns[-1].id,
        ),
        source_session=SessionId(session_id),
        created_at=NOW,
        orphaned=orphaned,
        **works,  # type: ignore[arg-type]
    )


def test_summary_dto_owner_default_validation_and_axes() -> None:
    snapshot = Snapshot(line_hash="hash", context_mode=ContextMode.DYNAMIC)
    legacy = Summary(
        id=SummaryId("s-legacy"),
        text="legacy",
        turns=(TurnId("t0"),),
        snapshot=snapshot,
        source_session=SessionId("s1"),
        created_at=NOW,
    )
    assert legacy.owner == "shared"
    assert legacy.owner is DynOwner.SHARED
    assert legacy.is_shared_owner is True
    assert legacy.owner_participant_id is None

    alice = Summary(
        id=SummaryId("s-alice"),
        text="alice",
        turns=(TurnId("t0"),),
        snapshot=snapshot,
        source_session=SessionId("s1"),
        created_at=NOW,
        owner=DynOwner.participant("alice"),
    )
    assert isinstance(alice.owner, DynOwner)
    assert alice.owner == DynOwner.participant("alice")
    assert alice.owner.participant_id == "alice"
    assert alice.is_shared_owner is False
    assert alice.owner_participant_id == "alice"
    assert (
        Summary(
            id=SummaryId("s-none"),
            text="none",
            turns=(TurnId("t0"),),
            snapshot=snapshot,
            source_session=SessionId("s1"),
            created_at=NOW,
            owner=None,  # type: ignore[arg-type]
        ).owner
        == "shared"
    )

    with pytest.raises(ValueError, match="invalid summary owner"):
        Summary(
            id=SummaryId("s-bad"),
            text="bad",
            turns=(TurnId("t0"),),
            snapshot=snapshot,
            source_session=SessionId("s1"),
            created_at=NOW,
            owner=cast(Any, "bad-owner"),
        )
    assert any(axis.name == "owner" for axis in SUMMARY_AXES)
    assert "hellen.session.compaction_owner" in manifest().canonical_axis_ids
    assert "hellen.session.summary_owner" in manifest().canonical_axis_ids


async def test_summary_repository_owner_roundtrip_filters_and_legacy(tmp_path: Path) -> None:
    storage = StorageResolver().make_json_storage(tmp_path / "summaries")
    repo = SummaryRepository(storage, clock=lambda: NOW)
    await repo.ensure_schema()
    snapshot = Snapshot(line_hash="hash", context_mode=ContextMode.DYNAMIC)
    shared = Summary(
        id=SummaryId("sum-shared"),
        text="shared",
        turns=(TurnId("t0"),),
        snapshot=snapshot,
        source_session=SessionId("s1"),
        created_at=NOW,
    )
    alice = Summary(
        id=SummaryId("sum-alice"),
        text="alice",
        turns=(TurnId("t1"),),
        snapshot=snapshot,
        source_session=SessionId("s1"),
        created_at=NOW,
        owner=DynOwner.participant("alice"),
    )
    bob = Summary(
        id=SummaryId("sum-bob"),
        text="bob",
        turns=(TurnId("t2"),),
        snapshot=snapshot,
        source_session=SessionId("s1"),
        created_at=NOW,
        owner=DynOwner.participant("bob"),
    )
    await repo.create(shared)
    await repo.create(alice)
    await repo.create(bob)
    assert {item.id for item in await repo.list(SessionId("s1"))} == {
        SummaryId("sum-shared"),
        SummaryId("sum-alice"),
        SummaryId("sum-bob"),
    }
    assert [item.id for item in await repo.list(SessionId("s1"), owner="shared")] == [
        SummaryId("sum-shared")
    ]
    assert [
        item.id
        for item in await repo.list(
            SessionId("s1"),
            owner=DynOwner.participant("alice"),
        )
    ] == [SummaryId("sum-alice")]
    await repo.mark_orphaned(SummaryId("sum-alice"))
    alice_orphaned = (await repo.list(SessionId("s1"), owner="participant:alice"))[0]
    assert alice_orphaned.orphaned is True
    assert alice_orphaned.owner == "participant:alice"

    entity = cast(Any, storage)
    # JSON reopen preserves owner facet.
    raw_entity = await storage.get(EntityId("sum-alice"))
    assert raw_entity is not None
    owner_values = raw_entity.facets.get("owner")
    assert owner_values
    assert cast(Any, owner_values[0]).value == "participant:alice"

    reopened_storage = StorageResolver().make_json_storage(tmp_path / "summaries")
    reopened = SummaryRepository(reopened_storage, clock=lambda: NOW)
    listed = await reopened.list(SessionId("s1"), owner="participant:alice")
    assert len(listed) == 1
    assert listed[0].owner == "participant:alice"
    assert listed[0].orphaned is True

    # Legacy entity without owner facet reads as shared.
    legacy_entity = replace(
        raw_entity,
        facets={key: value for key, value in raw_entity.facets.items() if key != "owner"},
    )
    parsed_legacy = reopened._from_entity(legacy_entity)  # noqa: SLF001
    assert parsed_legacy.owner == "shared"
    assert entity is not None


async def test_range_summary_owner_runtime_reopen_and_context(tmp_path: Path) -> None:
    capture = Capture()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    await runtime.append_participant(
        session.id,
        Participant(
            participant_id="alice",
            session_id=session.id,
            kind=ParticipantKind.AGENT,
            display_name="Alice",
        ),
    )
    capture.reply = "initial"
    await runtime.send(session.id, "one")
    turns = await runtime.line(session.id)
    capture.reply = "range summary text"
    summary = await runtime.summarize_range(
        session.id,
        (turns[0].id, turns[1].id),
        0.5,
        owner=DynOwner.participant("alice"),
    )
    assert summary.owner == "participant:alice"
    assert [item.id for item in await runtime.range_summaries(session.id)] == [summary.id]
    assert [
        item.id
        for item in await runtime.range_summaries(
            session.id,
            owner=DynOwner.participant("alice"),
        )
    ] == [summary.id]
    assert await runtime.range_summaries(session.id, owner="shared") == ()

    await runtime.set_context(
        session.id,
        ContextSettings(mode=ContextMode.DYNAMIC, raw_tail=0),
    )
    capture.reply = "ok"
    await runtime.send(session.id, "default context")
    assert "[range summary]" not in capture.prompts[-1]
    assert "user: one" in capture.prompts[-1]

    await runtime.send(
        session.id,
        "alice context",
        participant_id="alice",
    )
    assert "[range summary]: range summary text" in capture.prompts[-1]
    assert "user: one" not in capture.prompts[-1]

    reopened = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=Capture(),
    )
    persisted = await reopened.range_summaries(session.id)
    assert len(persisted) == 1
    assert persisted[0].owner == "participant:alice"
    assert persisted[0].text == "range summary text"
    assert await reopened.range_summaries(session.id, owner="shared") == ()


def test_context_summary_owner_isolation_overlap_stale_and_legacy() -> None:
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
    history = tuple(_turn("s1", i) for i in range(6))
    current = _turn("s1", 99)
    shared_summary = _summary(
        "shared-sum",
        turns=(history[0], history[1]),
        history=history,
        text="SHARED-SUM",
        owner="shared",
    )
    alice_summary = _summary(
        "alice-sum",
        turns=(history[2], history[3]),
        history=history,
        text="ALICE-SUM",
        owner=DynOwner.participant("alice"),
    )
    bob_summary = _summary(
        "bob-sum",
        turns=(history[4], history[5]),
        history=history,
        text="BOB-SUM",
        owner="participant:bob",
    )
    all_summaries = (shared_summary, alice_summary, bob_summary)

    shared_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        summaries=all_summaries,
        raw_tail=0,
    )
    assert "SHARED-SUM" in shared_prompt
    assert "ALICE-SUM" not in shared_prompt
    assert "BOB-SUM" not in shared_prompt
    assert "raw-0" not in shared_prompt and "raw-1" not in shared_prompt
    assert "raw-2" in shared_prompt and "raw-5" in shared_prompt

    alice_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        summaries=all_summaries,
        raw_tail=0,
        owner=DynOwner.participant("alice"),
    )
    assert "SHARED-SUM" in alice_prompt
    assert "ALICE-SUM" in alice_prompt
    assert "BOB-SUM" not in alice_prompt
    assert "raw-4" in alice_prompt and "raw-5" in alice_prompt

    bob_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        summaries=all_summaries,
        raw_tail=0,
        owner="participant:bob",
    )
    assert "SHARED-SUM" in bob_prompt
    assert "BOB-SUM" in bob_prompt
    assert "ALICE-SUM" not in bob_prompt
    assert "raw-2" in bob_prompt and "raw-3" in bob_prompt

    # Cross-owner overlap -> raw fallback for both overlapping summaries.
    shared_overlap = _summary(
        "shared-overlap",
        turns=(history[0], history[1]),
        history=history,
        text="SHARED-OVERLAP",
        owner="shared",
    )
    alice_overlap = _summary(
        "alice-overlap",
        turns=(history[0], history[1]),
        history=history,
        text="ALICE-OVERLAP",
        owner=DynOwner.participant("alice"),
    )
    overlap_alice = assemble_prompt(
        session,
        role,
        history,
        current,
        summaries=(shared_overlap, alice_overlap),
        raw_tail=0,
        owner=DynOwner.participant("alice"),
    )
    assert "SHARED-OVERLAP" not in overlap_alice
    assert "ALICE-OVERLAP" not in overlap_alice
    assert "raw-0" in overlap_alice and "raw-1" in overlap_alice

    overlap_shared = assemble_prompt(
        session,
        role,
        history,
        current,
        summaries=(shared_overlap, alice_overlap),
        raw_tail=0,
    )
    assert "SHARED-OVERLAP" in overlap_shared
    assert "ALICE-OVERLAP" not in overlap_shared

    stale = _summary(
        "stale",
        turns=(history[0], history[1]),
        history=history,
        text="STALE",
        snapshot_hash="wrong-hash",
    )
    stale_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        summaries=(stale,),
        raw_tail=0,
    )
    assert "STALE" not in stale_prompt
    assert "raw-0" in stale_prompt and "raw-1" in stale_prompt

    # Legacy Summary without owner defaults shared and is visible in shared context.
    legacy_summary = _summary(
        "legacy",
        turns=(history[0], history[1]),
        history=history,
        text="LEGACY-SUM",
    )
    legacy_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        summaries=(legacy_summary,),
        raw_tail=0,
    )
    assert "LEGACY-SUM" in legacy_prompt
    assert "raw-0" not in legacy_prompt


def test_context_owner_static_summary_interleaved_private_turns() -> None:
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
    shared0 = _turn("s1", 0, owner="shared")
    alice1 = _turn("s1", 1, owner="participant:alice")
    shared2 = _turn("s1", 2, owner="shared")
    history = (shared0, alice1, shared2)
    current = _turn("s1", 99)
    shared_summary = _summary(
        "shared-interleaved",
        turns=(shared0, shared2),
        history=history,
        text="SHARED-INTERLEAVED",
        owner="shared",
    )
    alice_summary = _summary(
        "alice-interleaved",
        turns=(alice1,),
        history=history,
        text="ALICE-INTERLEAVED",
        owner=DynOwner.participant("alice"),
    )

    shared_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        summaries=(shared_summary, alice_summary),
        raw_tail=0,
    )
    assert "SHARED-INTERLEAVED" in shared_prompt
    assert "ALICE-INTERLEAVED" not in shared_prompt
    assert "raw-0" not in shared_prompt and "raw-2" not in shared_prompt
    assert "raw-1" not in shared_prompt

    alice_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        summaries=(shared_summary, alice_summary),
        raw_tail=0,
        owner=DynOwner.participant("alice"),
    )
    assert "SHARED-INTERLEAVED" in alice_prompt
    assert "ALICE-INTERLEAVED" in alice_prompt
    assert "raw-1" not in alice_prompt
    assert "raw-0" not in alice_prompt and "raw-2" not in alice_prompt
