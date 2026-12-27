"""tau/psi: opt-in auto DynSummary generation protocol/runtime tests."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.dyn_generator import (
    DynSummaryGeneratorError,
    DynSummaryTimeoutError,
    generate_dyn_summary,
    parse_dyn_summary_draft,
)
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    DynOwner,
    DynStatus,
    DynSummaryDraft,
    DynSummaryGenerator,
    FinishReason,
    Participant,
    ParticipantKind,
    ResponderReply,
    RoleSpec,
    SessionId,
    StreamChunk,
    TokenUsage,
    Turn,
    TurnAuthor,
    TurnId,
    TurnStatus,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class CaptureResponder:
    def __init__(self, reply: str = "answer") -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.requests: list[ChatRequest] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        self.prompts.append(request.prompt)
        return ResponderReply(text=self.reply)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        self.prompts.append(request.prompt)
        yield StreamChunk(text=self.reply)


class AsyncGenerator:
    def __init__(
        self,
        result: Any = "auto summary",
        *,
        delay: float = 0.0,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.delay = delay
        self.error = error
        self.calls: list[tuple[str, tuple[TurnId, ...], DynOwner | None]] = []

    async def generate(
        self,
        session: Any,
        turn_ids: Sequence[TurnId],
        owner: DynOwner | None = None,
    ) -> Any:
        self.calls.append((str(session.id), tuple(turn_ids), owner))
        if self.delay > 0:
            import asyncio

            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.result


class SyncGenerator:
    def __init__(self, result: Any = "sync summary") -> None:
        self.result = result
        self.calls: list[tuple[str, tuple[TurnId, ...], DynOwner | None]] = []

    def generate(
        self,
        session: Any,
        turn_ids: Sequence[TurnId],
        owner: DynOwner | None = None,
    ) -> Any:
        self.calls.append((str(session.id), tuple(turn_ids), owner))
        return self.result


def test_dyn_generator_helper_parse_sync_async_protocol_and_timeout() -> None:
    assert isinstance(SyncGenerator(), DynSummaryGenerator)
    assert isinstance(AsyncGenerator(), DynSummaryGenerator)

    draft = parse_dyn_summary_draft("plain summary")
    assert draft == DynSummaryDraft(text="plain summary")
    assert draft.status is DynStatus.ACTIVE

    parsed = parse_dyn_summary_draft(
        {
            "text": "partial summary",
            "status": "partial",
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
            "source": "fake-generator",
        }
    )
    assert parsed.text == "partial summary"
    assert parsed.status is DynStatus.PARTIAL
    assert parsed.source == "fake-generator"
    assert parsed.usage == TokenUsage(2, 3, 5)
    tuple_draft = parse_dyn_summary_draft(("tuple summary", "partial", TokenUsage(1, 1, 2)))
    assert tuple_draft.status is DynStatus.PARTIAL
    assert tuple_draft.usage == TokenUsage(1, 1, 2)
    with pytest.raises(ValueError):
        parse_dyn_summary_draft({"text": "bad", "status": "complete"})
    with pytest.raises(DynSummaryGeneratorError):
        parse_dyn_summary_draft({"text": ""})
    with pytest.raises(ValueError):
        parse_dyn_summary_draft({"text": "x", "status": "failed"})

    session = type("S", (), {"id": SessionId("s1")})()
    turn_ids = (TurnId("t1"), TurnId("t2"))
    sync_seen: list[tuple[TurnId, ...]] = []

    def sync_two_args(session_arg: Any, ids: tuple[TurnId, ...]) -> str:
        sync_seen.append(ids)
        return "two-args"

    import asyncio

    out = asyncio.run(generate_dyn_summary(sync_two_args, session, turn_ids))
    assert out.text == "two-args"
    assert sync_seen == [turn_ids]

    async def async_result() -> dict[str, Any]:
        return {
            "text": "async summary",
            "status": "partial",
            "usage": TokenUsage(1, 2, 3),
            "source": "async-source",
        }

    owner_seen: list[DynOwner | None] = []

    def sync_owner(session_arg: Any, ids: tuple[TurnId, ...], owner: DynOwner) -> Any:
        owner_seen.append(owner)
        return async_result()

    out2 = asyncio.run(
        generate_dyn_summary(
            sync_owner,
            session,
            turn_ids,
            "participant:alice",
        )
    )
    assert out2.text == "async summary"
    assert out2.status is DynStatus.PARTIAL
    assert out2.usage == TokenUsage(1, 2, 3)
    assert out2.source == "async-source"
    assert owner_seen == [DynOwner.participant("alice")]

    class Slow:
        async def generate(self, session: Any, ids: Any, owner: Any = None) -> Any:
            await asyncio.sleep(1.0)
            return "late"

    with pytest.raises(DynSummaryTimeoutError):
        asyncio.run(
            generate_dyn_summary(
                Slow(),
                session,
                turn_ids,
                timeout_s=0.01,
            )
        )
    with pytest.raises(DynSummaryGeneratorError):
        asyncio.run(
            generate_dyn_summary(
                AsyncGenerator(error=RuntimeError("boom")),
                session,
                turn_ids,
            )
        )


async def _runtime_with_generator(
    tmp_path: Path,
    generator: Any,
    *,
    responder: CaptureResponder | None = None,
    **kwargs: Any,
) -> Any:
    capture = responder or CaptureResponder("answer")
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
        dyn_generator=generator,
        **kwargs,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    await runtime.put_role(RoleSpec(id="role-alice", model="echo"))
    return runtime, capture


async def test_auto_dyn_summary_success_usage_source_steps_and_reopen(
    tmp_path: Path,
) -> None:
    usage = TokenUsage(4, 6, 10)
    generator = AsyncGenerator(
        {
            "text": "auto generated summary",
            "status": "active",
            "usage": usage,
            "source": "fake-generator",
        }
    )
    runtime, capture = await _runtime_with_generator(tmp_path, generator)
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert len(generator.calls) == 1
    call_session, call_ids, call_owner = generator.calls[0]
    assert call_session == str(session.id)
    assert call_ids == (result.user_turn.id, result.agent_turn.id)
    assert call_owner == "shared"
    summaries = await runtime.summaries(session.id)
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary.text == "auto generated summary"
    assert summary.status is DynStatus.ACTIVE
    assert summary.owner == "shared"
    assert summary.source == "fake-generator"
    assert summary.usage == usage
    assert summary.start_turn == result.user_turn.id
    assert summary.end_turn == result.agent_turn.id
    assert summary.covers_from == 0
    assert summary.covers_to == 1
    assert await runtime.total_usage(session.id) == 10
    # Raw turns remain intact.
    line_turns = await runtime.line(session.id)
    assert [turn.id for turn in line_turns] == [
        result.user_turn.id,
        result.agent_turn.id,
    ]
    assert "auto generated summary" in capture.prompts[-1] or len(capture.prompts) == 1

    # Context next turn uses active auto summary for the range.
    from hellen_harness.psi.contracts.alpha import ContextSettings

    await runtime.set_context(
        session.id,
        ContextSettings(mode=ContextMode.DYNAMIC, raw_tail=0),
    )
    await runtime.send(session.id, "next")
    assert "[range summary]: auto generated summary" in capture.prompts[-1]
    assert "user: hello" not in capture.prompts[-1]

    reopened = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=CaptureResponder("answer2"),
    )
    persisted = await reopened.summaries(session.id)
    assert len(persisted) == 2
    first_summary = next(item for item in persisted if item.text == "auto generated summary")
    assert first_summary.source == "fake-generator"
    assert first_summary.usage == usage
    assert first_summary.owner == "shared"


async def test_auto_dyn_summary_sync_partial_uses_raw_fallback(
    tmp_path: Path,
) -> None:
    generator = SyncGenerator({"text": "partial summary", "status": "partial"})
    runtime, capture = await _runtime_with_generator(tmp_path, generator)
    session = await runtime.create_session("role-dev", cwd="/work")
    first = await runtime.send(session.id, "hello")
    assert len(generator.calls) == 1
    summaries = await runtime.summaries(session.id)
    assert len(summaries) == 1
    assert summaries[0].status is DynStatus.PARTIAL
    assert summaries[0].text == "partial summary"
    # partial DynSummary is not applicable -> raw fallback in context.
    await runtime.send(session.id, "second")
    prompt = capture.prompts[-1]
    assert "user: hello" in prompt
    assert "agent: answer" in prompt
    assert "partial summary" not in prompt
    assert len(generator.calls) == 2
    assert first.agent_turn.status is TurnStatus.COMPLETE


async def test_auto_dyn_summary_edit_stream_and_regenerate_supersede(
    tmp_path: Path,
) -> None:
    class CountingGenerator:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(
            self,
            session: Any,
            turn_ids: tuple[TurnId, ...],
            owner: DynOwner | None = None,
        ) -> dict[str, Any]:
            self.calls += 1
            return {"text": f"summary {self.calls}", "status": "active"}

    generator = CountingGenerator()
    runtime, capture = await _runtime_with_generator(tmp_path, generator)
    session = await runtime.create_session("role-dev", cwd="/work")
    first = await runtime.send(session.id, "hello")
    assert generator.calls == 1
    edited = await runtime.edit(session.id, first.user_turn.id, "edited")
    assert generator.calls == 2
    edited_summaries = await runtime.summaries(session.id)
    assert any(item.text == "summary 2" for item in edited_summaries)
    assert any(
        item.start_turn == edited.user_turn.id and item.end_turn == edited.agent_turn.id
        for item in edited_summaries
    )
    # Regenerate creates new range that overlaps the previous agent summary range
    # (same user turn) and supersedes the old auto summary.
    regenerated = await runtime.regenerate(
        session.id,
        edited.agent_turn.id,
    )
    assert generator.calls == 3
    summaries = await runtime.summaries(session.id)
    latest = next(
        item
        for item in summaries
        if item.end_turn == regenerated.agent_turn.id and item.start_turn == edited.user_turn.id
    )
    assert latest.text == "summary 3"
    assert latest.supersedes is not None
    assert latest.supersedes == next(
        item.id
        for item in summaries
        if item.start_turn == edited.user_turn.id and item.end_turn == edited.agent_turn.id
    )

    # Stream/eStream hook and edit/regenerate covered; stream send also triggers.
    before_stream_calls = generator.calls
    events = [event async for event in runtime.stream(session.id, "streamed")]
    assert any(event.kind.value == "done" for event in events)
    assert generator.calls == before_stream_calls + 1
    assert any(
        item.start_turn == events[0].turn.id or item.end_turn == events[-1].turn.id
        for item in await runtime.summaries(session.id)
    )

    # Manual write_summary remains available in disabled test below.
    assert capture.prompts


async def test_auto_dyn_summary_error_timeout_do_not_break_turn(
    tmp_path: Path,
) -> None:
    failing = AsyncGenerator(error=RuntimeError("generator exploded"))
    runtime, capture = await _runtime_with_generator(tmp_path, failing)
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert result.agent_turn.text == "answer"
    assert result.agent_turn.status is TurnStatus.COMPLETE
    assert await runtime.summaries(session.id) == ()
    assert len(await runtime.line(session.id)) == 2

    # Subsequent exchanges continue to work and still fail generator safely.
    second = await runtime.send(session.id, "again")
    assert second.agent_turn.text == "answer"
    assert len(failing.calls) == 2
    assert await runtime.summaries(session.id) == ()

    timeout_generator = AsyncGenerator("late", delay=1.0)
    timeout_runtime = await build_runtime(
        tmp_path / "ledger-timeout",
        tmp_path / "model-timeout",
        responder=CaptureResponder("timeout answer"),
        dyn_summary_generator=timeout_generator,
        dyn_generator_timeout_s=0.05,
    )
    await timeout_runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    timeout_session = await timeout_runtime.create_session(
        "role-dev",
        cwd="/work",
    )
    timed = await timeout_runtime.send(timeout_session.id, "slow summary")
    assert timed.agent_turn.text == "timeout answer"
    assert await timeout_runtime.summaries(timeout_session.id) == ()
    assert len(timeout_generator.calls) == 1
    assert len(await timeout_runtime.line(timeout_session.id)) == 2


async def test_auto_dyn_summary_disabled_static_skipped_statuses_and_owner(
    tmp_path: Path,
) -> None:
    disabled_runtime = await build_runtime(
        tmp_path / "ledger-disabled",
        tmp_path / "model-disabled",
        responder=CaptureResponder("answer"),
    )
    await disabled_runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    disabled_session = await disabled_runtime.create_session(
        "role-dev",
        cwd="/work",
    )
    await disabled_runtime.send(disabled_session.id, "hello")
    assert await disabled_runtime.summaries(disabled_session.id) == ()
    disabled_manual = await disabled_runtime.write_summary(
        disabled_session.id,
        (await disabled_runtime.line(disabled_session.id))[-1].id,
        "manual legacy summary",
    )
    assert disabled_manual.text == "manual legacy summary"
    assert disabled_manual.owner == "shared"

    # Static session skips generator without call.
    static_generator = AsyncGenerator("static summary")
    static_runtime, _capture = await _runtime_with_generator(
        tmp_path / "static",
        static_generator,
    )
    static_session = await static_runtime.create_session(
        "role-dev",
        cwd="/work",
        context_mode=ContextMode.STATIC,
    )
    await static_runtime.send(static_session.id, "static hello")
    assert static_generator.calls == []
    assert await static_runtime.summaries(static_session.id) == ()

    # Non-complete turn statuses skip generator.
    gate_generator = AsyncGenerator("should not run")
    gate_runtime, _ = await _runtime_with_generator(tmp_path / "gates", gate_generator)
    gate_session = await gate_runtime.create_session("role-dev", cwd="/work")
    service = gate_runtime.sessions
    user_turn = Turn(
        id=TurnId("u1"),
        session_id=gate_session.id,
        author=TurnAuthor.USER,
        text="u",
        created_at=NOW,
    )
    for status, finish in (
        (TurnStatus.PARTIAL, FinishReason.STOP),
        (TurnStatus.INTERRUPTED, FinishReason.INTERRUPTED),
        (TurnStatus.FAILED, FinishReason.ERROR),
    ):
        agent_turn = Turn(
            id=TurnId(f"a-{status.value}"),
            session_id=gate_session.id,
            author=TurnAuthor.AGENT,
            text="a",
            created_at=NOW,
            parent_id=user_turn.id,
            frame_id="frame-gate",
            status=status,
            finish_reason=finish,
        )
        skipped = await service._maybe_generate_dyn_summary(  # noqa: SLF001
            gate_session,
            user_turn,
            agent_turn,
            owner=DynOwner.SHARED,
            client_id="c-gate",
        )
        assert skipped is None
    assert gate_generator.calls == []

    # Participant owner matched and isolated.
    owner_generator = AsyncGenerator("alice summary")
    owner_runtime, owner_capture = await _runtime_with_generator(
        tmp_path / "owner",
        owner_generator,
    )
    owner_session = await owner_runtime.create_session("role-dev", cwd="/work")
    await owner_runtime.append_participant(
        owner_session.id,
        Participant(
            participant_id="alice",
            session_id=owner_session.id,
            kind=ParticipantKind.AGENT,
            display_name="Alice",
            role_id="role-alice",
        ),
    )
    result = await owner_runtime.send(
        owner_session.id,
        "hi alice",
        participant_id="alice",
    )
    assert len(owner_generator.calls) == 1
    assert owner_generator.calls[0][2] == "participant:alice"
    assert owner_generator.calls[0][1] == (
        result.user_turn.id,
        result.agent_turn.id,
    )
    alice_summaries = await owner_runtime.summaries(
        owner_session.id,
        owner="participant:alice",
    )
    assert len(alice_summaries) == 1
    assert alice_summaries[0].owner == "participant:alice"
    assert await owner_runtime.summaries(owner_session.id, owner="shared") == ()
    # Shared context cannot see participant-owned auto summary -> raw fallback.
    await owner_runtime.send(owner_session.id, "shared next")
    shared_prompt = owner_capture.prompts[-1]
    assert "alice summary" not in shared_prompt
    assert "user: hi alice" in shared_prompt
