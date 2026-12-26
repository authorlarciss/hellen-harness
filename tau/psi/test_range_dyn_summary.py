"""tau/psi: ADR-0011 range DynSummary archive/context compatibility."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    ContextSettings,
    DynAuthor,
    DynId,
    DynStatus,
    DynTurn,
    ResponderReply,
    RoleSpec,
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
        session_id=__import__(
            "hellen_harness.psi.contracts.alpha", fromlist=["SessionId"]
        ).SessionId(session_id),
        author=TurnAuthor.USER,
        text=f"raw-{index}",
        created_at=NOW,
    )


def _range_dyn(
    session_id: str,
    *,
    dyn_id: str = "dyn-range",
    start: str = "t-1",
    end: str = "t-3",
    covers_from: int = 1,
    covers_to: int = 3,
    status: DynStatus | str = DynStatus.ACTIVE,
    supersedes: DynId | None = None,
    text: str = "range summary text",
) -> DynTurn:
    return DynTurn(
        id=DynId(dyn_id),
        session_id=__import__(
            "hellen_harness.psi.contracts.alpha", fromlist=["SessionId"]
        ).SessionId(session_id),
        static_turn_id=TurnId(start),
        covers_from=covers_from,
        covers_to=covers_to,
        text=text,
        author=DynAuthor.AGENT,
        created_at=NOW,
        supersedes=supersedes,
        start_turn_id=TurnId(start),
        end_turn_id=TurnId(end),
        status=status if isinstance(status, DynStatus) else DynStatus(status),
    )


def _role_now() -> tuple[object, dict[str, object]]:
    from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
    from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue

    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={"model": (TextValue(value="echo"),)},
    )
    return role, {}


async def test_range_dyn_archive_api_and_json_reopen(tmp_path: Path) -> None:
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
    # Arbitrary range: turns[1] .. turns[2] (agent + next user), not exchange-aligned.
    range_dyn = await runtime.write_summary(
        session.id,
        start_turn=turns[1].id,
        end_turn=turns[2].id,
        text="range covering agent and next user",
    )
    assert range_dyn.static_turn_id == turns[1].id
    assert range_dyn.start_turn_id == turns[1].id
    assert range_dyn.end_turn_id == turns[2].id
    assert range_dyn.covers_from == 1
    assert range_dyn.covers_to == 2
    assert range_dyn.status is DynStatus.ACTIVE
    assert range_dyn.start_turn == turns[1].id
    assert range_dyn.is_range is True

    # Replace overlapping range explicitly via supersedes.
    replacement = await runtime.write_summary(
        session.id,
        start_turn_id=turns[1].id,
        end_turn_id=turns[3].id,
        covers_from=1,
        covers_to=3,
        text="replacement range",
        supersedes=range_dyn.id,
        status=DynStatus.COMPLETE,
    )
    assert replacement.supersedes == range_dyn.id
    assert replacement.status is DynStatus.COMPLETE
    assert replacement.covers_to == 3

    # JSON archive reopen preserves range/status/supersedes axes.
    reopened = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    dyns = await reopened.summaries(session.id)
    assert {
        (d.id, d.start_turn_id, d.end_turn_id, d.covers_from, d.covers_to, d.status, d.supersedes)
        for d in dyns
    } == {
        (
            range_dyn.id,
            turns[1].id,
            turns[2].id,
            1,
            2,
            DynStatus.ACTIVE,
            None,
        ),
        (
            replacement.id,
            turns[1].id,
            turns[3].id,
            1,
            3,
            DynStatus.COMPLETE,
            range_dyn.id,
        ),
    }

    # Context: replacement covers turns[1..3] atomically; turn[0] remains raw.
    capture2 = Capture()
    # Build runtime with capture responder on same ledger.
    runtime2 = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture2,
    )
    await runtime2.set_context(
        session.id,
        ContextSettings(mode=ContextMode.DYNAMIC, raw_tail=0),
    )
    await runtime2.send(session.id, "after")
    prompt = capture2.prompts[-1]
    assert "user: one" in prompt
    assert "user: two" not in prompt
    assert "agent: ok" not in prompt
    assert "[range summary]: replacement range" in prompt
    assert "range covering agent and next user" not in prompt
    assert "current user:\nafter" in prompt


async def test_write_dyn_invalid_overlap_out_of_range_and_status() -> None:
    from hellen_agora.delta.public import StorageAdapter
    from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
    from hellen_storage.psi.contracts.delta import StorageResolver

    from hellen_harness.alpha.public.archive_type import manifest
    from hellen_harness.beta.public.archive_log import ArchiveSessionLog
    from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
    from hellen_harness.psi.contracts.alpha import (
        ClientId,
        ContextMode,
        Session,
        SessionId,
    )

    # Minimal in-memory archive log via runtime-like setup.
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    engine = ArchiveEngine(registry, StorageAdapter(StorageResolver().make_memory_storage()))
    store = ArchiveSessionStore(engine, clock=lambda: NOW)
    log = ArchiveSessionLog(store, clock=lambda: NOW)
    await log.ensure_schema()
    session = Session(
        id=SessionId("s-range"),
        role="role-dev",
        cwd="/work",
        context_mode=ContextMode.DYNAMIC,
        created_at=NOW,
    )
    await log.create_session(session)
    client = ClientId("client")
    await log.acquire(
        session.id,
        client_id=client,
        host="host",
        pid=1,
        ttl_seconds=60,
        now=NOW,
    )
    turns_list = []
    for i in range(4):
        turns_list.append(
            await log.append_turn(
                session.id,
                author=TurnAuthor.USER,
                text=f"t{i}",
                now=NOW,
                client_id=client,
            )
        )
    turns = tuple(turns_list)
    first = await log.write_dyn(
        session.id,
        start_turn=turns[1].id,
        end_turn=turns[2].id,
        text="range one",
        client_id=client,
        now=NOW,
    )
    assert (first.start_turn_id, first.end_turn_id) == (turns[1].id, turns[2].id)
    with pytest.raises(ValueError, match="overlap"):
        await log.write_dyn(
            session.id,
            start_turn=turns[0].id,
            end_turn=turns[1].id,
            text="overlap",
            client_id=client,
            now=NOW,
        )
    with pytest.raises(ValueError, match="out of range"):
        await log.write_dyn(
            session.id,
            start_turn=TurnId("missing"),
            end_turn=turns[1].id,
            text="bad start",
            client_id=client,
            now=NOW,
        )
    with pytest.raises(ValueError, match="out of range"):
        await log.write_dyn(
            session.id,
            start_turn=turns[2].id,
            end_turn=turns[1].id,
            text="reversed",
            client_id=client,
            now=NOW,
        )
    with pytest.raises(ValueError, match="out of range"):
        await log.write_dyn(
            session.id,
            start_turn=turns[1].id,
            end_turn=turns[2].id,
            covers_from=0,
            covers_to=2,
            text="bad covers",
            client_id=client,
            now=NOW,
        )
    with pytest.raises(ValueError, match="status"):
        await log.write_dyn(
            session.id,
            start_turn=turns[3].id,
            end_turn=turns[3].id,
            text="bad status",
            status="bogus",
            client_id=client,
            now=NOW,
        )
    # Per-turn legacy write remains available at_turn=...
    legacy = await log.write_dyn(
        session.id,
        at_turn=turns[0].id,
        text="legacy per turn",
        client_id=client,
        now=NOW,
    )
    assert legacy.static_turn_id == turns[0].id
    assert legacy.start_turn_id == turns[0].id
    assert legacy.end_turn_id == turns[0].id
    assert legacy.status is DynStatus.ACTIVE


async def test_context_range_raw_fallback_for_partial_stale_missing_superseded() -> None:
    from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
    from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue

    from hellen_harness.psi.contracts.alpha import Session, SessionId

    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={"model": (TextValue(value="echo"),)},
    )
    session = Session(
        id=SessionId("s"),
        role=str(role.address),
        cwd="/work",
        created_at=NOW,
    )
    history = tuple(_turn("s", i) for i in range(4))
    current = _turn("s", 4)
    current = Turn(
        id=TurnId("current"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="current",
        created_at=NOW,
    )

    # Stale covers mismatch -> raw fallback.
    stale = _range_dyn("s", covers_from=0, covers_to=3)
    prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(stale,),
        raw_tail=0,
    )
    assert all(f"raw-{i}" in prompt for i in range(4))
    assert "range summary text" not in prompt

    # Partial status -> raw fallback.
    partial = _range_dyn("s", status=DynStatus.PARTIAL)
    prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(partial,),
        raw_tail=0,
    )
    assert all(f"raw-{i}" in prompt for i in range(4))
    assert "range summary text" not in prompt

    # Missing end turn -> raw fallback.
    missing = _range_dyn("s", end="missing-end")
    prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(missing,),
        raw_tail=0,
    )
    assert all(f"raw-{i}" in prompt for i in range(4))
    assert "range summary text" not in prompt

    # Superseded old summary -> raw fallback (or only active replacement).
    old = _range_dyn("s", dyn_id="old-range", supersedes=None, text="old range")
    newer = _range_dyn(
        "s",
        dyn_id="new-range",
        status=DynStatus.PARTIAL,
        supersedes=old.id,
        text="partial replacement",
    )
    prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(old, newer),
        raw_tail=0,
    )
    assert all(f"raw-{i}" in prompt for i in range(4))
    assert "old range" not in prompt
    assert "partial replacement" not in prompt

    # Valid range applies to covered turns only, raw outside; no split.
    valid = _range_dyn("s")
    prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(valid,),
        raw_tail=0,
    )
    assert "raw-0" in prompt
    assert all(f"raw-{i}" not in prompt for i in (1, 2, 3))
    assert prompt.count("[range summary]: range summary text") == 1

    # Overlapping valid ranges -> whole overlapping ranges fall back raw.
    a = _range_dyn("s", start="t-1", end="t-2", covers_from=1, covers_to=2, text="A")
    b = _range_dyn("s", start="t-2", end="t-3", covers_from=2, covers_to=3, text="B")
    prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        dyn=(a, b),
        raw_tail=0,
    )
    assert all(f"raw-{i}" in prompt for i in range(4))
    assert "range summary text" not in prompt
