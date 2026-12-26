"""tau/psi: streaming ToolLoop через SessionService.send_stream/AgentRuntime.stream."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ApprovalStatus,
    ChatRequest,
    ModelManifest,
    ResponderReply,
    RoleSpec,
    StreamChunk,
    StreamKind,
    TokenUsage,
    ToolCall,
    ToolStep,
)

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
        return ResponderReply(text="sync fallback")

    def count_tokens(self, text: str) -> int | None:
        return None


class FailingProvider(StreamingProvider):
    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        raise RuntimeError("stream failed")
        yield StreamChunk(text="unreachable")  # pragma: no cover


async def test_stream_tool_loop_events_and_steps_persistence(tmp_path: Path) -> None:
    provider = StreamingProvider(
        [
            [
                StreamChunk(text="pre "),
                StreamChunk(tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "hi"}),)),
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
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=provider,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    events = [event async for event in runtime.stream(session.id, "hello")]
    kinds = [event.kind for event in events]
    assert kinds[0] is StreamKind.USER
    assert StreamKind.DELTA in kinds
    assert StreamKind.TOOL_CALL in kinds
    assert StreamKind.TOOL_RESULT in kinds
    assert kinds[-1] is StreamKind.DONE
    done = events[-1]
    assert done.turn is not None
    assert done.turn.text == "final answer"
    assert events[-1].usage is not None
    steps = await runtime.steps(session.id, turn_id=done.turn.id)
    assert len(steps) == 1
    assert isinstance(steps[0], ToolStep)
    assert steps[0].tool_call.name == "echo"
    assert steps[0].tool_result.output == "echo: hi"


async def test_stream_tool_loop_approval_and_retry(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    call = ToolCall(
        id="c1",
        name="workspace.write",
        arguments={"path": "stream.txt", "content": "stream"},
    )
    provider = StreamingProvider(
        [
            [StreamChunk(tool_calls=(call,))],
            [
                StreamChunk(
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="workspace.write",
                            arguments=call.arguments,
                        ),
                    )
                )
            ],
            [StreamChunk(text="written")],
        ]
    )
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=provider,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo", tools=("workspace.write",)))
    session = await runtime.create_session("role-dev", cwd=str(root), project="p")

    events = [event async for event in runtime.stream(session.id, "write")]
    assert events[-1].kind is StreamKind.ERROR
    assert events[-1].approval_id is not None
    approval_id = events[-1].approval_id
    assert not (root / "stream.txt").exists()
    pending = await runtime.approvals.get(approval_id)
    assert pending is not None and pending.status is ApprovalStatus.PENDING

    await runtime.approve(approval_id)
    retried = [
        event async for event in runtime.stream(session.id, "write", approval_id=approval_id)
    ]
    assert retried[-1].kind is StreamKind.DONE
    assert retried[-1].turn is not None
    assert (root / "stream.txt").read_text(encoding="utf-8") == "stream"
    steps = await runtime.steps(session.id, turn_id=retried[-1].turn.id)
    assert len(steps) == 1
    assert isinstance(steps[0], ToolStep)
    assert steps[0].tool_call.name == "workspace.write"
    consumed = await runtime.approvals.get(approval_id)
    assert consumed is not None and consumed.status is ApprovalStatus.CONSUMED


async def test_stream_tool_loop_error_event(tmp_path: Path) -> None:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=FailingProvider([]),
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    events = [event async for event in runtime.stream(session.id, "hello")]
    assert events[-1].kind is StreamKind.ERROR
    assert events[-1].stop_reason == "error"
    assert events[-1].error and "stream failed" in events[-1].error


async def test_stream_disconnect_releases_lease(tmp_path: Path) -> None:
    provider = StreamingProvider(
        [
            [StreamChunk(text="first")],
            [StreamChunk(text="after")],
        ]
    )
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=provider,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    stream = cast(AsyncGenerator[Any], runtime.stream(session.id, "hello"))
    first = await anext(stream)
    assert first.kind is StreamKind.USER
    await stream.aclose()
    # Lease must be released after client disconnect; sync fallback path still works.
    result = await runtime.send(session.id, "after disconnect")
    assert result.agent_turn.text == "sync fallback"


async def test_stream_fallback_without_tool_loop(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    events = [event async for event in runtime.stream(session.id, "hello")]
    assert events[0].kind is StreamKind.USER
    assert events[-1].kind is StreamKind.DONE
    assert events[-1].turn is not None
    assert events[-1].turn.text == "echo: hello"
