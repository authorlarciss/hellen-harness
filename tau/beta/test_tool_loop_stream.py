"""tau/beta: streaming ToolLoop (model stream → tools → final)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.beta.public.approval_gate import HarnessApprovalGate
from hellen_harness.beta.public.approvals import ApprovalRepository
from hellen_harness.beta.public.builtin_tools import WorkspaceTool
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    EchoTool,
    ModelManifest,
    ResponderReply,
    StreamChunk,
    TokenUsage,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolResult,
    ToolRisk,
    ToolStreamKind,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class StreamingProvider:
    manifest = ModelManifest(
        provider_id="stream",
        model="stream-1",
        capabilities=("chat", "stream", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, turns: list[list[StreamChunk]]) -> None:
        self._turns = list(turns)
        self.requests: list[ChatRequest] = []

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        if not self._turns:
            raise AssertionError("streaming provider ran out of turns")
        for chunk in self._turns.pop(0):
            yield chunk

    async def complete(self, request: ChatRequest) -> ResponderReply:
        raise AssertionError("complete must not be used by streaming loop")

    def count_tokens(self, text: str) -> int | None:
        return None


class FailingStreamProvider(StreamingProvider):
    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        raise RuntimeError("stream boom")
        yield StreamChunk(text="unreachable")  # pragma: no cover


class SlowStreamProvider(StreamingProvider):
    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        await asyncio.sleep(0.05)
        yield StreamChunk(text="late")


class BrokenTool:
    manifest = ToolManifest(
        name="broken",
        description="Always fails",
        risk=ToolRisk.READ,
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        raise RuntimeError("boom")


class DangerTool:
    manifest = ToolManifest(
        name="danger",
        description="Needs approval",
        risk=ToolRisk.EXECUTE,
        requires_approval=True,
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output="danger")


async def _request() -> ChatRequest:
    from hellen_alphabet.psi.contracts.alpha import Kind, Provenance
    from hellen_axis.psi.contracts.alpha import Entity, EntityId

    from hellen_harness.psi.contracts.alpha import Session, SessionId, Turn, TurnAuthor, TurnId

    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="hello",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt="hello")


async def test_stream_tool_call_result_done() -> None:
    call = ToolCall(id="c1", name="echo", arguments={"text": "hi"})
    provider = StreamingProvider(
        [
            [
                StreamChunk(text="plan "),
                StreamChunk(tool_calls=(call,)),
            ],
            [
                StreamChunk(text="final "),
                StreamChunk(
                    text="answer",
                    usage=TokenUsage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
                ),
            ],
        ]
    )
    loop = ToolLoop(provider, ToolDispatcher(ToolRegistry(builtins=[EchoTool()])))

    events = [event async for event in loop.stream(await _request())]
    assert [event.kind for event in events] == [
        ToolStreamKind.DELTA,
        ToolStreamKind.TOOL_CALL,
        ToolStreamKind.TOOL_RESULT,
        ToolStreamKind.DELTA,
        ToolStreamKind.DELTA,
        ToolStreamKind.DONE,
    ]
    assert events[1].tool_call == call
    assert events[2].tool_result is not None and events[2].tool_result.output == "echo: hi"
    assert events[-1].result is not None
    assert events[-1].result.text == "final answer"
    assert events[-1].result.iterations == 2
    assert len(events[-1].result.steps) == 1
    assert provider.requests[1].tool_results[0].output == "echo: hi"


async def test_run_stream_returns_result_and_error_step() -> None:
    provider = StreamingProvider(
        [
            [StreamChunk(tool_calls=(ToolCall(id="c1", name="broken", arguments={}),))],
            [StreamChunk(text="recovered")],
        ]
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool(), BrokenTool()])),
    )
    result = await loop.run_stream(await _request())
    assert result.text == "recovered"
    assert result.stop_reason == "final"
    assert len(result.steps) == 1
    assert result.steps[0].tool_result.ok is False
    assert result.steps[0].tool_result.error == "boom"


async def test_stream_error_and_limit_and_timeout() -> None:
    failing = ToolLoop(
        FailingStreamProvider([]),
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
    )
    events = [event async for event in failing.stream(await _request())]
    assert events[-1].kind is ToolStreamKind.ERROR
    assert events[-1].stop_reason == "error"
    assert events[-1].result is not None
    assert "stream boom" in (events[-1].error or "")

    call = ToolCall(id="c1", name="echo", arguments={"text": "x"})
    limited_provider = StreamingProvider(
        [
            [StreamChunk(tool_calls=(call,))],
            [StreamChunk(tool_calls=(call,))],
        ]
    )
    limited = ToolLoop(
        limited_provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
        max_iterations=2,
    )
    limit_result = await limited.run_stream(await _request())
    assert limit_result.stop_reason == "limit"
    assert limit_result.error and "max_iterations=2" in limit_result.error

    timed_out = ToolLoop(
        SlowStreamProvider([]),
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
        timeout_s=0.01,
    )
    timeout_events = [event async for event in timed_out.stream(await _request())]
    assert timeout_events[-1].kind is ToolStreamKind.ERROR
    assert timeout_events[-1].stop_reason == "timeout"


async def test_stream_approval_error_event(tmp_path: Path) -> None:
    approvals = ApprovalRepository(StorageResolver().make_memory_storage(), clock=lambda: NOW)
    await approvals.ensure_schema()
    root = tmp_path / "ws"
    root.mkdir()
    provider = StreamingProvider(
        [
            [
                StreamChunk(
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="workspace.write",
                            arguments={"path": "a.txt", "content": "x"},
                        ),
                    )
                )
            ]
        ]
    )
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[WorkspaceTool(root=root)]),
        approval_gate=HarnessApprovalGate(approvals),
    )
    loop = ToolLoop(provider, dispatcher)
    context = ToolContext(
        actor=Actor.USER,
        scopes=frozenset({"workspace.write"}),
        role="role-dev",
        cwd="/work",
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    events = [event async for event in loop.stream(await _request(), context)]
    assert events[-1].kind is ToolStreamKind.ERROR
    assert events[-1].stop_reason == "approval_required"
    assert events[-1].approval_id is not None
    assert events[-1].result is not None
    assert events[-1].result.approval_id == events[-1].approval_id
    assert not (root / "a.txt").exists()
