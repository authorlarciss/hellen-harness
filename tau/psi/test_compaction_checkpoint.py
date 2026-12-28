"""tau/psi: ADR-0011 CompactionCheckpoint owner/sealed/context tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Capability, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.compactions import (
    COMPACTION_CHECKPOINT_AXES,
    KIND_COMPACTION_CHECKPOINT,
    CompactionCheckpointRepository,
)
from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.beta.public.summaries import SummaryRepository
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    CompactionCheckpoint,
    CompactionId,
    CompactionStatus,
    ContextMode,
    DynOwner,
    Participant,
    ParticipantKind,
    PinAuthor,
    ResponderReply,
    RoleSpec,
    Session,
    SessionId,
    Snapshot,
    StreamChunk,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.iota import line_hash

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Capture:
    def __init__(self, reply: str = "answer") -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.prompts.append(request.prompt)
        return ResponderReply(text=self.reply)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.prompts.append(request.prompt)
        yield StreamChunk(text=self.reply)


def _turn(index: int, *, owner: DynOwner | str = "shared") -> Turn:
    return Turn(
        id=TurnId(f"t-{index}"),
        session_id=SessionId("s1"),
        author=TurnAuthor.USER,
        text=f"raw-{index}",
        created_at=NOW,
        owner=DynOwner.coerce(owner),
    )


def _checkpoint(
    checkpoint_id: str,
    *,
    session_id: str = "s1",
    turns: tuple[Turn, ...],
    history: tuple[Turn, ...] | None = None,
    text: str = "COMPACT",
    owner: DynOwner | str | None = None,
    source_hash: str | None = None,
    snapshot_hash: str | None = None,
    status: CompactionStatus = CompactionStatus.ACTIVE,
    supersedes: str | None = None,
    sealed: bool = True,
    context_mode: ContextMode = ContextMode.DYNAMIC,
) -> CompactionCheckpoint:
    source_history = history or turns
    end_index = max(
        index for index, turn in enumerate(source_history) if turn.id in {item.id for item in turns}
    )
    hash_value = line_hash(source_history[: end_index + 1])
    kwargs: dict[str, Any] = {"owner": owner} if owner is not None else {}
    return CompactionCheckpoint(
        id=CompactionId(checkpoint_id),
        session_id=SessionId(session_id),
        turn_ids=tuple(turn.id for turn in turns),
        snapshot=Snapshot(
            line_hash=snapshot_hash or hash_value,
            context_mode=context_mode,
            tip=turns[-1].id,
        ),
        tip=turns[-1].id,
        context_mode=context_mode,
        text=text,
        source_hash=source_hash or hash_value,
        status=status,
        supersedes=CompactionId(supersedes) if supersedes is not None else None,
        created_at=NOW,
        sealed=sealed,
        **kwargs,
    )


def _session_and_role() -> tuple[Session, Entity]:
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
    return session, role


def test_compaction_checkpoint_dto_validation_and_archive_axes() -> None:
    snapshot = Snapshot(
        line_hash="hash",
        context_mode=ContextMode.STATIC,
        tip=TurnId("t1"),
    )
    checkpoint = CompactionCheckpoint(
        id=CompactionId("cmp-1"),
        session_id=SessionId("s1"),
        turn_ids=(TurnId("t1"),),
        snapshot=snapshot,
        text="sealed prefix",
        created_at=NOW,
    )
    assert checkpoint.owner == "shared"
    assert checkpoint.tip == TurnId("t1")
    assert checkpoint.context_mode is ContextMode.STATIC
    assert checkpoint.source_hash == "hash"
    assert checkpoint.status is CompactionStatus.ACTIVE
    assert checkpoint.supersedes is None
    assert checkpoint.sealed is True
    assert checkpoint.is_sealed is True
    assert checkpoint.read_only is True
    assert checkpoint.is_shared_owner is True
    assert checkpoint.owner_participant_id is None

    alice = CompactionCheckpoint(
        id=CompactionId("cmp-alice"),
        session_id=SessionId("s1"),
        turn_ids=(TurnId("t1"),),
        snapshot=snapshot,
        text="alice prefix",
        created_at=NOW,
        owner=DynOwner.participant("alice"),
        source_hash="source-hash",
        status=CompactionStatus.SEALED,
        supersedes=CompactionId("cmp-1"),
        sealed=False,
    )
    assert alice.owner == DynOwner.participant("alice")
    assert alice.owner_participant_id == "alice"
    assert alice.is_shared_owner is False
    assert alice.source_hash == "source-hash"
    assert alice.status is CompactionStatus.SEALED
    assert alice.supersedes == CompactionId("cmp-1")
    assert alice.sealed is False
    assert alice.read_only is True

    base: dict[str, Any] = {
        "id": CompactionId("cmp-x"),
        "session_id": SessionId("s1"),
        "turn_ids": (TurnId("t1"),),
        "snapshot": snapshot,
        "text": "text",
        "created_at": NOW,
    }
    with pytest.raises(ValueError):
        CompactionCheckpoint(**{**base, "turn_ids": ()})
    with pytest.raises(ValueError):
        CompactionCheckpoint(**{**base, "turn_ids": (TurnId("t1"), TurnId("t1"))})
    with pytest.raises(ValueError):
        CompactionCheckpoint(**{**base, "text": " "})
    with pytest.raises(ValueError):
        CompactionCheckpoint(**{**base, "created_at": datetime(2026, 1, 1)})
    with pytest.raises(ValueError):
        CompactionCheckpoint(**{**base, "owner": cast(Any, "bad-owner")})
    with pytest.raises(ValueError):
        CompactionCheckpoint(**{**base, "status": cast(Any, "bad-status")})
    with pytest.raises(ValueError):
        CompactionCheckpoint(**{**base, "supersedes": CompactionId("cmp-x")})
    with pytest.raises(ValueError):
        CompactionCheckpoint(**{**base, "sealed": "yes"})
    with pytest.raises(ValueError):
        CompactionCheckpoint(**{**base, "source_hash": " "})
    assert any(axis.name == "compaction_sealed" for axis in COMPACTION_CHECKPOINT_AXES)
    canonical = manifest().canonical_axis_ids
    assert "hellen.session.compaction_owner" in canonical
    assert "hellen.session.compaction_source_hash" in canonical
    assert "hellen.session.compaction_status" in canonical
    assert "hellen.session.compaction_sealed" in canonical
    assert "hellen.session.compaction_context_mode" in canonical
    assert "hellen.session.compaction_supersedes" in canonical


async def test_compaction_repository_owner_filters_reopen_legacy_sealed(
    tmp_path: Path,
) -> None:
    storage = StorageResolver().make_json_storage(tmp_path / "compactions")
    await SummaryRepository(storage, clock=lambda: NOW).ensure_schema()
    repo = CompactionCheckpointRepository(storage, clock=lambda: NOW)
    await repo.ensure_schema()
    snapshot = Snapshot(
        line_hash="hash",
        context_mode=ContextMode.DYNAMIC,
        tip=TurnId("t0"),
    )
    shared = CompactionCheckpoint(
        id=CompactionId("cmp-shared"),
        session_id=SessionId("s1"),
        turn_ids=(TurnId("t0"),),
        snapshot=snapshot,
        text="shared",
        created_at=NOW,
    )
    alice = CompactionCheckpoint(
        id=CompactionId("cmp-alice"),
        session_id=SessionId("s1"),
        turn_ids=(TurnId("t0"),),
        snapshot=snapshot,
        text="alice",
        created_at=NOW,
        owner=DynOwner.participant("alice"),
        status=CompactionStatus.SEALED,
        source_hash="source-alice",
        supersedes=CompactionId("cmp-shared"),
    )
    bob = CompactionCheckpoint(
        id=CompactionId("cmp-bob"),
        session_id=SessionId("s1"),
        turn_ids=(TurnId("t0"),),
        snapshot=snapshot,
        text="bob",
        created_at=NOW,
        owner=DynOwner.participant("bob"),
        sealed=False,
    )
    await repo.create(shared)
    await repo.create(alice)
    await repo.create(bob)
    listed = await repo.list(SessionId("s1"))
    assert {item.id for item in listed} == {
        CompactionId("cmp-shared"),
        CompactionId("cmp-alice"),
        CompactionId("cmp-bob"),
    }
    assert [item.id for item in await repo.list(SessionId("s1"), owner="shared")] == [
        CompactionId("cmp-shared")
    ]
    assert [
        item.id
        for item in await repo.list(
            SessionId("s1"),
            owner=DynOwner.participant("alice"),
        )
    ] == [CompactionId("cmp-alice")]
    assert await repo.list(SessionId("other")) == ()
    assert await repo.get(CompactionId("cmp-alice"), owner="participant:alice") is not None
    assert await repo.get(CompactionId("cmp-alice"), owner="shared") is None
    assert await repo.get(CompactionId("cmp-alice"), session_id=SessionId("other")) is None
    raw = await storage.get(EntityId("cmp-alice"))
    assert raw is not None
    assert raw.kind == KIND_COMPACTION_CHECKPOINT
    assert Capability.READONLY in raw.capabilities
    assert cast(Any, raw.facets["compaction_sealed"][0]).value == "true"

    reopened = CompactionCheckpointRepository(
        StorageResolver().make_json_storage(tmp_path / "compactions"),
        clock=lambda: NOW,
    )
    reopened_alice = await reopened.get(
        CompactionId("cmp-alice"),
        owner=DynOwner.participant("alice"),
    )
    assert reopened_alice is not None
    assert reopened_alice.owner == "participant:alice"
    assert reopened_alice.status is CompactionStatus.SEALED
    assert reopened_alice.source_hash == "source-alice"
    assert reopened_alice.supersedes == CompactionId("cmp-shared")
    assert reopened_alice.sealed is True
    reopened_bob = await reopened.get(CompactionId("cmp-bob"))
    assert reopened_bob is not None and reopened_bob.sealed is False
    assert reopened_bob.read_only is True

    # Legacy entity missing owner/status/sealed/source_hash/tip/context_mode reads
    # with shared/active/sealed defaults and source_hash fallback line_hash.
    legacy_facets = {
        key: value
        for key, value in raw.facets.items()
        if key
        not in {
            "compaction_owner",
            "compaction_status",
            "compaction_sealed",
            "compaction_source_hash",
            "compaction_tip",
            "compaction_context_mode",
            "compaction_supersedes",
        }
    }
    legacy = reopened._from_entity(  # noqa: SLF001
        replace(raw, facets=legacy_facets)
    )
    assert legacy.owner == "shared"
    assert legacy.status is CompactionStatus.ACTIVE
    assert legacy.sealed is True
    assert legacy.source_hash == "hash"
    assert legacy.context_mode is ContextMode.DYNAMIC
    assert legacy.tip is None

    # Legacy Summary kind with summary_kind=compaction marker.
    from hellen_axis.psi.contracts.alpha import CategoricalValue

    legacy_summary_entity = Entity(
        id=EntityId("cmp-legacy-summary"),
        kind=Kind("summary"),
        provenance=Provenance(actor=Actor.AGENT, source="legacy", at=NOW),
        capabilities=frozenset({Capability.READONLY}),
        facets={
            "session": (TextValue(value="s1"),),
            "turns": (TextValue(value="t0"),),
            "line_hash": (TextValue(value="hash"),),
            "context_mode": (CategoricalValue(value="dynamic"),),
            "owner": (TextValue(value="shared"),),
            "text": (TextValue(value="legacy compaction"),),
            "created_at": (TextValue(value=NOW.isoformat()),),
            "summary_kind": (TextValue(value="compaction"),),
        },
        rev=0,
    )
    assert await storage.upsert(legacy_summary_entity) == []
    legacy_reopened = CompactionCheckpointRepository(
        StorageResolver().make_json_storage(tmp_path / "compactions"),
        clock=lambda: NOW,
    )
    legacy_compaction = await legacy_reopened.get(CompactionId("cmp-legacy-summary"))
    assert legacy_compaction is not None
    assert legacy_compaction.owner == "shared"
    assert legacy_compaction.status is CompactionStatus.ACTIVE
    assert legacy_compaction.sealed is True
    assert legacy_compaction.source_hash == "hash"
    assert any(
        item.id == CompactionId("cmp-legacy-summary")
        for item in await legacy_reopened.list(SessionId("s1"))
    )


def test_compaction_context_owner_isolation_stale_supersedes_sealed_and_raw() -> None:
    session, role = _session_and_role()
    history = tuple(_turn(i) for i in range(4))
    current = _turn(99)
    shared_cp = _checkpoint(
        "cmp-shared-prefix",
        turns=(history[0], history[1]),
        history=history,
        text="SHARED-COMPACT",
        owner="shared",
    )
    prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        raw_tail=0,
        compactions=(shared_cp,),
    )
    assert "[compaction summary]: SHARED-COMPACT" in prompt
    assert "raw-0" not in prompt and "raw-1" not in prompt
    assert "raw-2" in prompt and "raw-3" in prompt
    assert "raw-99" in prompt

    alice_cp = _checkpoint(
        "cmp-alice-prefix",
        turns=(history[0], history[1]),
        history=history,
        text="ALICE-COMPACT",
        owner=DynOwner.participant("alice"),
    )
    shared_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        raw_tail=0,
        compactions=(alice_cp,),
    )
    assert "ALICE-COMPACT" not in shared_prompt
    assert "raw-0" in shared_prompt and "raw-1" in shared_prompt
    alice_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        raw_tail=0,
        compactions=(alice_cp,),
        owner=DynOwner.participant("alice"),
    )
    assert "[compaction summary]: ALICE-COMPACT" in alice_prompt
    assert "raw-0" not in alice_prompt and "raw-1" not in alice_prompt
    bob_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        raw_tail=0,
        compactions=(alice_cp,),
        owner=DynOwner.participant("bob"),
    )
    assert "ALICE-COMPACT" not in bob_prompt
    assert "raw-0" in bob_prompt

    stale_cp = _checkpoint(
        "cmp-stale",
        turns=(history[0], history[1]),
        history=history,
        text="STALE-COMPACT",
        source_hash="wrong",
    )
    stale_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        raw_tail=0,
        compactions=(stale_cp,),
    )
    assert "STALE-COMPACT" not in stale_prompt
    assert "raw-0" in stale_prompt and "raw-1" in stale_prompt

    for status in (
        CompactionStatus.SUPERSEDED,
        CompactionStatus.STALE,
        CompactionStatus.UNKNOWN,
    ):
        skipped = _checkpoint(
            f"cmp-{status.value}",
            turns=(history[0], history[1]),
            history=history,
            text=f"SKIP-{status.value}",
            status=status,
        )
        skipped_prompt = assemble_prompt(
            session,
            role,
            history,
            current,
            raw_tail=0,
            compactions=(skipped,),
        )
        assert f"SKIP-{status.value}" not in skipped_prompt
        assert "raw-0" in skipped_prompt

    unsealed = _checkpoint(
        "cmp-unsealed",
        turns=(history[0], history[1]),
        history=history,
        text="UNSEALED",
        sealed=False,
    )
    unsealed_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        raw_tail=0,
        compactions=(unsealed,),
    )
    assert "UNSEALED" not in unsealed_prompt
    assert "raw-0" in unsealed_prompt

    static_mismatch = assemble_prompt(
        session,
        role,
        history,
        current,
        raw_tail=0,
        compactions=(shared_cp,),
        mode=ContextMode.STATIC,
    )
    assert "SHARED-COMPACT" not in static_mismatch
    assert "raw-0" in static_mismatch

    old = _checkpoint(
        "cmp-old",
        turns=(history[0], history[1]),
        history=history,
        text="OLD-COMPACT",
    )
    new = _checkpoint(
        "cmp-new",
        turns=(history[0], history[1]),
        history=history,
        text="NEW-COMPACT",
        supersedes="cmp-old",
    )
    superseded_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        raw_tail=0,
        compactions=(old, new),
    )
    assert "OLD-COMPACT" not in superseded_prompt
    assert "[compaction summary]: NEW-COMPACT" in superseded_prompt
    # Alias parameter also works.
    alias_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        raw_tail=0,
        checkpoints=(shared_cp,),
    )
    assert "[compaction summary]: SHARED-COMPACT" in alias_prompt


async def test_runtime_compaction_owner_pins_reopen_and_raw_fallback(
    tmp_path: Path,
) -> None:
    capture = Capture("answer")
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    for participant_id in ("alice", "bob"):
        await runtime.append_participant(
            session.id,
            Participant(
                participant_id=participant_id,
                session_id=session.id,
                kind=ParticipantKind.AGENT,
                display_name=participant_id.title(),
            ),
        )
    first = await runtime.send(session.id, "one")
    await runtime.send(session.id, "two")
    turns = await runtime.line(session.id)
    assert len(turns) == 4
    await runtime.write_pin(
        session.id,
        "PIN-SURVIVES",
        author=PinAuthor.USER,
        owner="shared",
    )
    checkpoint = await runtime.create_compaction_checkpoint(
        session.id,
        "ALICE-PREFIX",
        turn_ids=(turns[0].id, turns[1].id),
        owner=DynOwner.participant("alice"),
    )
    assert checkpoint.owner == "participant:alice"
    assert checkpoint.sealed is True
    assert checkpoint.read_only is True
    assert [item.id for item in await runtime.compaction_checkpoints(session.id)] == [checkpoint.id]
    assert [
        item.id
        for item in await runtime.compaction_checkpoints(
            session.id,
            owner=DynOwner.participant("alice"),
        )
    ] == [checkpoint.id]
    assert await runtime.compaction_checkpoints(session.id, owner="shared") == ()
    found = await runtime.get_compaction_checkpoint(
        session.id,
        checkpoint.id,
        owner=DynOwner.participant("alice"),
    )
    assert found == checkpoint
    assert (
        await runtime.get_compaction_checkpoint(
            session.id,
            checkpoint.id,
            owner=DynOwner.participant("bob"),
        )
        is None
    )

    # Default/shared context must not see alice private checkpoint.
    await runtime.send(session.id, "shared turn")
    shared_prompt = capture.prompts[-1]
    assert "ALICE-PREFIX" not in shared_prompt
    assert "user: one" in shared_prompt
    assert "PIN-SURVIVES" in shared_prompt

    # Alice context applies own checkpoint over sealed prefix; pins/current remain.
    await runtime.send(session.id, "alice turn", participant_id="alice")
    alice_prompt = capture.prompts[-1]
    assert "[compaction summary]: ALICE-PREFIX" in alice_prompt
    assert "user: one" not in alice_prompt
    assert "agent: answer" not in alice_prompt or "user: two" in alice_prompt
    assert "user: two" in alice_prompt
    assert "PIN-SURVIVES" in alice_prompt
    assert "alice turn" in alice_prompt
    assert first.user_turn.id is not None

    # Bob context cannot see alice checkpoint.
    await runtime.send(session.id, "bob turn", participant_id="bob")
    bob_prompt = capture.prompts[-1]
    assert "ALICE-PREFIX" not in bob_prompt
    assert "user: one" in bob_prompt

    # Reopen preserves checkpoint and context application.
    reopened = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=(reopen_capture := Capture("answer2")),
    )
    persisted = await reopened.compaction_checkpoints(session.id)
    assert len(persisted) == 1
    assert persisted[0].id == checkpoint.id
    assert persisted[0].owner == "participant:alice"
    await reopened.send(session.id, "reopened alice", participant_id="alice")
    assert "[compaction summary]: ALICE-PREFIX" in reopen_capture.prompts[-1]

    # Stale branch/line: checkpoint no longer matches source hash -> raw fallback.
    await reopened.edit(session.id, first.user_turn.id, "edited one")
    reopen_capture.prompts.clear()
    await reopened.send(session.id, "after edit", participant_id="alice")
    edited_prompt = reopen_capture.prompts[-1]
    assert "ALICE-PREFIX" not in edited_prompt
    assert "edited one" in edited_prompt
