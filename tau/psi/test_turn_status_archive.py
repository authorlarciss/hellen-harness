"""tau/psi: ADR-0011 turn lifecycle/status archive and context support."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.beta.public.context import assemble_prompt, assemble_range_prompt
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    FinishReason,
    ResponderReply,
    RoleSpec,
    Session,
    SessionId,
    StreamChunk,
    Turn,
    TurnAuthor,
    TurnFinishReason,
    TurnId,
    TurnStatus,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Capture:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.prompts.append(request.prompt)
        return ResponderReply(text="reply")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.prompts.append(request.prompt)
        yield StreamChunk(text="reply")


def _turn(
    turn_id: str,
    *,
    author: TurnAuthor = TurnAuthor.AGENT,
    text: str = "ok",
    status: TurnStatus = TurnStatus.COMPLETE,
    finish_reason: FinishReason | None = None,
    error_code: str | None = None,
    parent_id: TurnId | None = None,
) -> Turn:
    return Turn(
        id=TurnId(turn_id),
        session_id=SessionId("s1"),
        author=author,
        text=text,
        created_at=NOW,
        parent_id=parent_id,
        frame_id="sha256:frame" if author is TurnAuthor.AGENT else None,
        status=status,
        finish_reason=finish_reason,
        error_code=error_code,
    )


def test_turn_status_dto_legacy_and_empty_text_rules() -> None:
    assert FinishReason.MAX_OUTPUT.value == "max_output"
    assert TurnFinishReason.BUDGET_EXHAUSTED is FinishReason.BUDGET_EXHAUSTED
    legacy_user = Turn(
        id=TurnId("u0"),
        session_id=SessionId("s1"),
        author=TurnAuthor.USER,
        text="hello",
        created_at=NOW,
    )
    assert legacy_user.status is TurnStatus.COMPLETE
    assert legacy_user.finish_reason is None
    assert legacy_user.error_code is None
    legacy_agent = _turn("a0")
    assert legacy_agent.status is TurnStatus.COMPLETE
    assert legacy_agent.finish_reason is None
    assert legacy_agent.error_code is None

    with pytest.raises(ValueError, match="complete turn text"):
        Turn(
            id=TurnId("u1"),
            session_id=SessionId("s1"),
            author=TurnAuthor.USER,
            text="",
            created_at=NOW,
        )
    with pytest.raises(ValueError, match="user turn status"):
        Turn(
            id=TurnId("u2"),
            session_id=SessionId("s1"),
            author=TurnAuthor.USER,
            text="x",
            created_at=NOW,
            status=TurnStatus.PARTIAL,
        )
    with pytest.raises(ValueError, match="complete turn text"):
        _turn("a-empty-complete", text="", status=TurnStatus.COMPLETE)

    partial = _turn(
        "a-partial",
        text="",
        status=TurnStatus.PARTIAL,
        finish_reason=FinishReason.MAX_OUTPUT,
        error_code="max_output",
    )
    assert partial.text == "" and partial.status is TurnStatus.PARTIAL
    assert partial.finish_reason is FinishReason.MAX_OUTPUT
    interrupted = _turn(
        "a-interrupted",
        text="",
        status=TurnStatus.INTERRUPTED,
        finish_reason=FinishReason.INTERRUPTED,
        error_code="interrupted",
    )
    assert interrupted.text == "" and interrupted.status is TurnStatus.INTERRUPTED
    failed = _turn(
        "a-failed",
        text="",
        status=TurnStatus.FAILED,
        finish_reason=FinishReason.ERROR,
        error_code="responder_error",
    )
    assert failed.text == "" and failed.status is TurnStatus.FAILED

    with pytest.raises(ValueError):
        _turn("a-bad-status", status="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _turn("a-bad-reason", finish_reason="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _turn("a-bad-error", error_code="  ")


def test_archive_manifest_and_json_roundtrip_legacy_and_statuses(tmp_path: Path) -> None:
    item = manifest()
    assert "hellen.session.turn_status" in item.canonical_axis_ids
    assert "hellen.session.turn_finish_reason" in item.canonical_axis_ids
    assert "hellen.session.turn_error_code" in item.canonical_axis_ids

    storage = StorageResolver().make_json_storage(tmp_path / "ledger")
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    engine = ArchiveEngine(registry, StorageAdapter(storage))
    store = ArchiveSessionStore(engine, clock=lambda: NOW)
    session = Session(
        id=SessionId("s1"),
        role="role-dev",
        cwd="/work",
        context_mode=ContextMode.DYNAMIC,
        created_at=NOW,
    )
    import asyncio

    asyncio.run(store.ensure_schema())
    asyncio.run(store.create_session(session))
    turns = (
        _turn("u0", author=TurnAuthor.USER, text="hello"),
        _turn(
            "a0",
            text="",
            parent_id=TurnId("u0"),
            status=TurnStatus.PARTIAL,
            finish_reason=FinishReason.MAX_OUTPUT,
            error_code="max_output",
        ),
        _turn(
            "a1",
            text="",
            parent_id=TurnId("u0"),
            status=TurnStatus.INTERRUPTED,
            finish_reason=FinishReason.INTERRUPTED,
            error_code="interrupted",
        ),
        _turn(
            "a2",
            text="",
            parent_id=TurnId("u0"),
            status=TurnStatus.FAILED,
            finish_reason=FinishReason.ERROR,
            error_code="responder_error",
        ),
    )
    for turn in turns:
        asyncio.run(store.append_turn(turn))

    reopened_storage = StorageResolver().make_json_storage(tmp_path / "ledger")
    reopened_engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(reopened_storage),
    )
    reopened_store = ArchiveSessionStore(reopened_engine, clock=lambda: NOW)
    loaded = asyncio.run(reopened_store.history(session.id))
    by_id = {turn.id: turn for turn in loaded}
    assert by_id[TurnId("u0")].status is TurnStatus.COMPLETE
    assert by_id[TurnId("u0")].finish_reason is None
    assert by_id[TurnId("a0")].text == ""
    assert by_id[TurnId("a0")].status is TurnStatus.PARTIAL
    assert by_id[TurnId("a0")].finish_reason is FinishReason.MAX_OUTPUT
    assert by_id[TurnId("a0")].error_code == "max_output"
    assert by_id[TurnId("a1")].status is TurnStatus.INTERRUPTED
    assert by_id[TurnId("a1")].finish_reason is FinishReason.INTERRUPTED
    assert by_id[TurnId("a2")].status is TurnStatus.FAILED
    assert by_id[TurnId("a2")].finish_reason is FinishReason.ERROR
    assert by_id[TurnId("a2")].error_code == "responder_error"


async def test_runtime_reopen_and_context_raw_sees_status_error(tmp_path: Path) -> None:
    # Build runtime, archive non-complete turns through its ledger storage path.
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model", responder=Capture())
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    storage = StorageResolver().make_json_storage(tmp_path / "ledger")
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
    )
    store = ArchiveSessionStore(engine, clock=lambda: NOW)
    partial = _turn(
        "a-partial",
        text="",
        status=TurnStatus.PARTIAL,
        finish_reason=FinishReason.MAX_OUTPUT,
        error_code="max_output",
    )
    interrupted = _turn(
        "a-interrupted",
        text="",
        parent_id=TurnId("a-partial"),
        status=TurnStatus.INTERRUPTED,
        finish_reason=FinishReason.INTERRUPTED,
        error_code="interrupted",
    )
    partial = Turn(
        id=partial.id,
        session_id=session.id,
        author=partial.author,
        text=partial.text,
        created_at=partial.created_at,
        frame_id=partial.frame_id,
        status=partial.status,
        finish_reason=partial.finish_reason,
        error_code=partial.error_code,
    )
    interrupted = Turn(
        id=interrupted.id,
        session_id=session.id,
        author=interrupted.author,
        text=interrupted.text,
        created_at=interrupted.created_at,
        parent_id=interrupted.parent_id,
        frame_id=interrupted.frame_id,
        status=interrupted.status,
        finish_reason=interrupted.finish_reason,
        error_code=interrupted.error_code,
    )
    await store.append_turn(partial)
    await store.append_turn(interrupted)

    capture = Capture()
    reopened = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    turns = await reopened.history(session.id)
    assert [(turn.id, turn.status, turn.error_code) for turn in turns] == [
        (TurnId("a-partial"), TurnStatus.PARTIAL, "max_output"),
        (TurnId("a-interrupted"), TurnStatus.INTERRUPTED, "interrupted"),
    ]
    await reopened.send(session.id, "continue")
    prompt = capture.prompts[-1]
    assert "status=partial" in prompt
    assert "finish_reason=max_output" in prompt
    assert "error_code=max_output" in prompt
    assert "status=interrupted" in prompt
    assert "finish_reason=interrupted" in prompt
    assert "error_code=interrupted" in prompt


def test_context_and_range_summarizer_see_turn_status_error() -> None:
    history = (
        _turn("a0", text="ok", status=TurnStatus.COMPLETE),
        _turn(
            "a1",
            text="",
            status=TurnStatus.FAILED,
            finish_reason=FinishReason.BUDGET_EXHAUSTED,
            error_code="budget_exhausted",
        ),
    )
    from hellen_alphabet.psi.contracts.alpha import Actor as AlphActor
    from hellen_alphabet.psi.contracts.alpha import Kind, Provenance
    from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue

    entity = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=AlphActor.USER, source="test", at=NOW),
        facets={"model": (TextValue(value="echo"),)},
    )
    session = Session(
        id=SessionId("s1"),
        role=str(entity.address),
        cwd="/work",
        created_at=NOW,
    )
    current = Turn(
        id=TurnId("u0"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="next",
        created_at=NOW,
    )
    prompt = assemble_prompt(
        session,
        entity,
        history,
        current,
        mode=ContextMode.DYNAMIC,
        raw_tail=10,
    )
    assert "agent: ok" in prompt
    assert "status=completed" not in prompt
    assert "status=failed" in prompt
    assert "finish_reason=budget_exhausted" in prompt
    assert "error_code=budget_exhausted" in prompt
    assert "agent: " in prompt

    range_prompt = assemble_range_prompt(
        session,
        entity,
        history,
        tuple(range(len(history))),
        target_chars=200,
        target_tokens=100,
        ratio=1.0,
    )
    # range summary prompt is raw (even for failed/empty turn) and includes lifecycle metadata
    assert "status=failed" in range_prompt
    assert "finish_reason=budget_exhausted" in range_prompt
    assert "error_code=budget_exhausted" in range_prompt
    assert "1:agent:  [status=failed" in range_prompt
