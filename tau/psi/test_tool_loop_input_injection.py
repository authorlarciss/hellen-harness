"""tau/psi: ADR-0011 safe-point user input injection in ToolLoop."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    EchoTool,
    ModelManifest,
    ResponderReply,
    Session,
    SessionId,
    StreamChunk,
    TextBlock,
    ToolCall,
    ToolStreamKind,
    Turn,
    TurnAuthor,
    TurnId,
    UserInputStatus,
    UserInputStep,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _request(text: str = "hello") -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("tu"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text=text,
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt=f"user: {text}")


def _input(
    message_id: str,
    text: str,
    *,
    inbox_id: str | None = None,
    status: UserInputStatus = UserInputStatus.DELIVERED,
) -> UserInputStep:
    return UserInputStep(
        message_id=message_id,
        inbox_id=inbox_id,
        text=text,
        status=status,
    )


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="scripted",
        model="scripted-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, replies: list[ResponderReply]) -> None:
        self._replies = list(replies)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if not self._replies:
            raise AssertionError("scripted provider ran out of replies")
        return self._replies.pop(0)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

    def count_tokens(self, text: str) -> int | None:
        return None


class StreamingProvider(ScriptedProvider):
    def __init__(self, turns: list[list[StreamChunk]]) -> None:
        super().__init__([])
        self._turns = list(turns)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        if not self._turns:
            raise AssertionError("streaming provider ran out of turns")
        for chunk in self._turns.pop(0):
            yield chunk

    async def complete(self, request: ChatRequest) -> ResponderReply:
        raise AssertionError("complete must not be used by streaming loop")


class QueueProvider:
    def __init__(self, batches: list[list[UserInputStep | dict[str, Any]]]) -> None:
        self._batches = list(batches)
        self.calls = 0

    async def pending_inputs(self) -> list[UserInputStep | dict[str, Any]]:
        self.calls += 1
        if not self._batches:
            return []
        return self._batches.pop(0)


def _registry() -> ToolRegistry:
    return ToolRegistry(builtins=[EchoTool()])


def _dispatcher() -> ToolDispatcher:
    return ToolDispatcher(_registry())


async def test_sync_initial_boundary_multiple_inputs_attribution_and_cancelled() -> None:
    provider = ScriptedProvider([ResponderReply(text="final")])
    source = QueueProvider(
        [
            [
                _input("m1", "first injected", inbox_id="inbox-1"),
                _input(
                    "m2",
                    "cancelled input",
                    inbox_id="inbox-2",
                    status=UserInputStatus.CANCELLED,
                ),
                {
                    "message_id": "m3",
                    "inbox_id": "inbox-3",
                    "input": {"payload": "json injected"},
                },
            ]
        ]
    )
    loop = ToolLoop(provider, _dispatcher(), pending_inputs=source)
    result = await loop.run(_request())
    assert result.reply is not None and result.reply.text == "final"
    assert source.calls == 1
    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert [message.message_id for message in request.user_messages] == ["m1", "m3"]
    assert request.messages == request.user_messages
    assert request.injected_inputs == request.user_messages
    assert [message.inbox_id for message in request.user_messages] == ["inbox-1", "inbox-3"]
    for message in request.user_messages:
        assert message.actor is Actor.USER
        assert message.role == "user"
        assert message.kind is not None and message.kind.value == "user_input"
    assert "message_id=m1" in request.prompt
    assert "inbox_id=inbox-1" in request.prompt
    assert "actor=user" in request.prompt
    assert "role=user" in request.prompt
    assert "first injected" in request.prompt
    assert "payload" in request.prompt and "json injected" in request.prompt
    assert "cancelled input" not in request.prompt
    text_blocks = [block for block in request.blocks if isinstance(block, TextBlock)]
    assert any("first injected" in block.text for block in text_blocks)

    # Trajectory preserves delivered and cancelled inputs in provider order.
    assert [step.message_id for step in result.user_inputs] == ["m1", "m2", "m3"]
    assert [step.status for step in result.user_inputs] == [
        UserInputStatus.DELIVERED,
        UserInputStatus.CANCELLED,
        UserInputStatus.DELIVERED,
    ]
    assert result.tool_steps == ()
    assert result.tool_calls == ()
    assert result.tool_results == ()
    assert all(step.session_id == SessionId("s1") for step in result.user_inputs)


async def test_sync_no_split_tool_batch_and_no_callback_between_calls() -> None:
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(id="c1", name="echo", arguments={"text": "one"}),
                    ToolCall(id="c2", name="echo", arguments={"text": "two"}),
                ),
            ),
            ResponderReply(text="done"),
        ]
    )
    source = QueueProvider(
        [
            [_input("before-1", "before first model call")],
            [_input("before-2", "before second model call")],
        ]
    )
    loop = ToolLoop(provider, _dispatcher(), input_source=source)
    result = await loop.run(_request())
    assert source.calls == 2
    assert len(provider.requests) == 2
    assert [m.message_id for m in provider.requests[0].user_messages] == ["before-1"]
    assert [m.message_id for m in provider.requests[1].user_messages] == [
        "before-1",
        "before-2",
    ]
    assert "before first model call" in provider.requests[0].prompt
    assert "before second model call" in provider.requests[1].prompt
    # No user input was fetched/delivered between the two tool calls in the batch.
    kinds = [
        "input" if isinstance(step, UserInputStep) else step.tool_call.id for step in result.steps
    ]
    assert kinds == ["input", "c1", "c2", "input"]
    assert [step.message_id for step in result.user_inputs] == ["before-1", "before-2"]
    assert [step.tool_call.id for step in result.tool_steps] == ["c1", "c2"]


async def test_sync_legacy_no_source_keeps_tool_step_trajectory() -> None:
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "hi"}),),
            ),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(provider, _dispatcher())
    assert loop.input_source is None
    assert loop.pending_inputs is None
    result = await loop.run(_request())
    assert result.user_inputs == ()
    assert len(result.tool_steps) == 1
    assert result.steps == result.tool_steps
    assert result.tool_calls[0].id == "c1"


async def test_stream_events_boundary_and_mixed_trajectory() -> None:
    provider = StreamingProvider(
        [
            [
                StreamChunk(
                    tool_calls=(
                        ToolCall(id="c1", name="echo", arguments={"text": "one"}),
                        ToolCall(id="c2", name="echo", arguments={"text": "two"}),
                    )
                )
            ],
            [StreamChunk(text="final stream")],
        ]
    )
    source = QueueProvider(
        [
            [_input("s1", "stream input one", inbox_id="si1")],
            [_input("s2", "stream input two", inbox_id="si2")],
        ]
    )
    loop = ToolLoop(provider, _dispatcher(), input_source=source)
    events = [event async for event in loop.stream(_request())]
    assert source.calls == 2
    input_events = [event for event in events if event.kind is ToolStreamKind.USER_INPUT]
    assert [event.user_input.message_id for event in input_events if event.user_input] == [
        "s1",
        "s2",
    ]
    assert all(event.kind is ToolStreamKind.INPUT for event in input_events)
    assert all(event.input_step is event.user_input for event in input_events)
    result = events[-1].result
    assert result is not None and result.reply is not None
    assert result.reply.text == "final stream"
    assert [step.message_id for step in result.user_inputs] == ["s1", "s2"]
    assert [step.tool_call.id for step in result.tool_steps] == ["c1", "c2"]
    # Event order: input1 -> both tool calls/results -> input2 -> final.
    event_names = [event.kind.value for event in events]
    assert event_names.index("user_input") < event_names.index("tool_call")
    second_input_index = len(event_names) - 1 - event_names[::-1].index("user_input")
    second_tool_result_index = len(event_names) - 1 - event_names[::-1].index("tool_result")
    assert second_input_index > second_tool_result_index
    assert event_names[-1] == "done"
    # No user_input event between tool_call and the following tool_result events.
    for index, kind in enumerate(event_names):
        if kind == "user_input":
            between = event_names[index + 1 : event_names.index("tool_result")]
            assert "user_input" not in between or index == 0

    # Both requests visible to model; prompt/blocks include injected user messages.
    assert [m.message_id for m in provider.requests[0].user_messages] == ["s1"]
    assert [m.message_id for m in provider.requests[1].user_messages] == ["s1", "s2"]
    assert "stream input one" in provider.requests[1].prompt
    assert "stream input two" in provider.requests[1].prompt


async def test_stream_callback_timeout_closes_source_and_keeps_partial_input() -> None:
    yielded = asyncio.Event()
    closed = False

    async def source() -> AsyncIterator[UserInputStep]:
        nonlocal closed
        try:
            yield _input("partial", "delivered before interruption")
            yielded.set()
            await asyncio.sleep(10)
        finally:
            closed = True

    provider = StreamingProvider([[StreamChunk(text="never reached")]])
    loop = ToolLoop(provider, _dispatcher(), input_source=source, timeout_s=0.05)
    events = [event async for event in loop.stream(_request())]
    assert yielded.is_set()
    assert closed is True
    assert events[-1].kind is ToolStreamKind.ERROR
    assert events[-1].stop_reason == "timeout"
    result = events[-1].result
    assert result is not None
    assert [step.message_id for step in result.user_inputs] == ["partial"]
    assert result.user_inputs[0].status is UserInputStatus.CANCELLED
    assert provider.requests == []


async def test_sync_callback_cancel_closes_provider_and_propagates() -> None:
    closed = False

    class CancellingSource:
        async def __call__(self) -> list[UserInputStep]:
            raise asyncio.CancelledError

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    provider = ScriptedProvider([ResponderReply(text="unused")])
    loop = ToolLoop(provider, _dispatcher(), input_source=CancellingSource())
    with pytest.raises(asyncio.CancelledError):
        await loop.run(_request())
    assert closed is True


async def test_stream_callback_error_emits_error_and_preserves_prior_steps() -> None:
    provider = StreamingProvider([[StreamChunk(text="unused")]])

    async def source() -> list[UserInputStep]:
        raise RuntimeError("input source broken")

    loop = ToolLoop(provider, _dispatcher(), input_source=source)
    events = [event async for event in loop.stream(_request())]
    assert events[-1].kind is ToolStreamKind.ERROR
    assert "input source broken" in (events[-1].error or "")
    assert events[-1].result is not None


async def test_runtime_sync_and_stream_persist_injected_user_input_steps(
    tmp_path: Any,
) -> None:
    from pathlib import Path

    from hellen_harness.psi.bootstrap import build_runtime
    from hellen_harness.psi.contracts.alpha import RoleSpec

    assert isinstance(tmp_path, Path)
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "hi"}),),
            ),
            ResponderReply(text="done"),
        ]
    )
    source = QueueProvider([[_input("runtime-m1", "runtime injected")]])
    loop = ToolLoop(provider, _dispatcher(), input_source=source)
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        tool_loop=loop,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    stored = await runtime.steps(session.id, turn_id=result.agent_turn.id)
    assert [step.message_id for step in stored if isinstance(step, UserInputStep)] == ["runtime-m1"]
    assert result.tool_loop is not None
    assert [step.message_id for step in result.tool_loop.user_inputs] == ["runtime-m1"]
