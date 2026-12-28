"""tau/psi: ToolResult status/error_code in ToolStep/archive/JSON reopen."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_alphabet.psi.contracts.alpha import Actor, Capability, Kind, Provenance
from hellen_axis.psi.contracts.alpha import (
    CategoricalValue,
    DateValue,
    Entity,
    EntityId,
    MeasurableValue,
    TextValue,
)
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import (
    _AGENT_CONTEXT,
    ArchiveSessionStore,
)
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    RoleSpec,
    Session,
    SessionId,
    StreamChunk,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
    ToolStep,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class PartialTool:
    manifest = ToolSpec(
        name="partial_tool",
        description="Returns partial result",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(
            ok=False,
            error="partial failure",
            status=ToolResultStatus.PARTIAL,
            error_code="handler_error",
        )


class TimeoutTool:
    manifest = ToolSpec(
        name="timeout_tool",
        description="Times out",
        risk=ToolRisk.READ,
        timeout_s=0.02,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        await asyncio.sleep(0.3)
        return ToolResult(ok=True, output="late")


class FailTool:
    manifest = ToolSpec(
        name="fail_tool",
        description="Raises",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        raise RuntimeError("boom")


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
        self.replies = list(replies)

    async def complete(self, request: ChatRequest) -> ResponderReply:
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> Any:
        async def gen() -> Any:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


def _loop(replies: list[ResponderReply]) -> ToolLoop:
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[PartialTool(), TimeoutTool(), FailTool()]))
    return ToolLoop(ScriptedProvider(replies), dispatcher)


def _request() -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="run tools",
        created_at=NOW,
    )
    from hellen_alphabet.psi.contracts.alpha import Actor
    from hellen_axis.psi.contracts.alpha import Entity, EntityId

    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt="run tools")


async def test_tool_loop_sync_and_stream_preserve_status_error_code() -> None:
    replies = [
        ResponderReply(
            tool_calls=(
                ToolCall(id="c1", name="partial_tool", arguments={}),
                ToolCall(id="c2", name="timeout_tool", arguments={}),
                ToolCall(id="c3", name="fail_tool", arguments={}),
            )
        ),
        ResponderReply(text="done"),
    ]
    result = await _loop(replies).run(_request())
    statuses = [(step.status, step.error_code) for step in result.steps]
    assert statuses == [
        (ToolResultStatus.PARTIAL, "handler_error"),
        (ToolResultStatus.UNKNOWN, "timeout"),
        (ToolResultStatus.UNKNOWN, "handler_error"),
    ]
    assert [step.tool_result.status for step in result.steps] == [
        ToolResultStatus.PARTIAL,
        ToolResultStatus.UNKNOWN,
        ToolResultStatus.UNKNOWN,
    ]

    stream_replies = [
        ResponderReply(
            tool_calls=(
                ToolCall(id="s1", name="partial_tool", arguments={}),
                ToolCall(id="s2", name="timeout_tool", arguments={}),
                ToolCall(id="s3", name="fail_tool", arguments={}),
            )
        ),
        ResponderReply(text="stream done"),
    ]
    stream_result = await _loop(stream_replies).run_stream(_request())
    assert [(step.status, step.error_code) for step in stream_result.steps] == statuses


async def test_step_status_error_code_archive_json_reopen(tmp_path: Path) -> None:
    root = tmp_path / "steps"
    provider = ScriptedProvider(
        [
            ResponderReply(
                tool_calls=(
                    ToolCall(id="c1", name="partial_tool", arguments={}),
                    ToolCall(id="c2", name="timeout_tool", arguments={}),
                    ToolCall(id="c3", name="fail_tool", arguments={}),
                )
            ),
            ResponderReply(text="done"),
        ]
    )
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[PartialTool(), TimeoutTool(), FailTool()]))
    runtime = await build_runtime(
        root / "ledger",
        root / "model",
        model_provider=provider,
        tool_dispatcher=dispatcher,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert [(step.status, step.error_code) for step in result.tool_steps] == [
        (ToolResultStatus.PARTIAL, "handler_error"),
        (ToolResultStatus.UNKNOWN, "timeout"),
        (ToolResultStatus.UNKNOWN, "handler_error"),
    ]

    reopened = await build_runtime(root / "ledger", root / "model")
    after = await reopened.steps(session.id, turn_id=result.agent_turn.id)
    assert after == result.tool_steps
    tool_after = [step for step in after if isinstance(step, ToolStep)]
    assert len(tool_after) == len(after)
    assert [(step.status, step.error_code) for step in tool_after] == [
        (ToolResultStatus.PARTIAL, "handler_error"),
        (ToolResultStatus.UNKNOWN, "timeout"),
        (ToolResultStatus.UNKNOWN, "handler_error"),
    ]


async def test_legacy_step_without_status_axes_reads_defaults(tmp_path: Path) -> None:
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(StorageResolver().make_json_storage(tmp_path / "legacy")),
    )
    store = ArchiveSessionStore(engine, clock=lambda: NOW)
    await store.ensure_schema()
    session = Session(
        id=SessionId("s-legacy"),
        role="role-dev",
        cwd="/work",
        created_at=NOW,
    )
    await store.create_session(session)
    turn = Turn(
        id=TurnId("t-legacy"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="hello",
        created_at=NOW,
    )
    await store.append_turn(turn)
    legacy = Entity(
        id=EntityId("step_legacy"),
        kind=Kind("hellen.session.step"),
        provenance=Provenance(actor=Actor.AGENT, source="test", at=NOW),
        capabilities=frozenset({Capability.EDITABLE}),
        facets={
            "hellen.session.step_session": (
                __import__(
                    "hellen_axis.psi.contracts.alpha",
                    fromlist=["ReferenceValue"],
                ).ReferenceValue(target=EntityId(str(session.id))),
            ),
            "hellen.session.step_turn": (
                __import__(
                    "hellen_axis.psi.contracts.alpha",
                    fromlist=["ReferenceValue"],
                ).ReferenceValue(target=EntityId(str(turn.id))),
            ),
            "hellen.session.step_index": (MeasurableValue(value=1.0),),
            "hellen.session.step_iteration": (MeasurableValue(value=1.0),),
            "hellen.session.step_kind": (CategoricalValue(value="tool_call"),),
            "hellen.session.step_call_id": (TextValue(value="call-legacy"),),
            "hellen.session.step_tool": (TextValue(value="echo"),),
            "hellen.session.step_input": (TextValue(value="{}"),),
            "hellen.session.step_ok": (CategoricalValue(value="true"),),
            "hellen.session.step_output": (TextValue(value='"ok"'),),
            "hellen.session.step_created_at": (DateValue(value=int(NOW.timestamp() * 1000)),),
        },
    )
    errors = await engine.append(legacy, _AGENT_CONTEXT)
    assert errors == []
    steps = await store.list_steps(session.id)
    assert len(steps) == 1
    assert isinstance(steps[0], ToolStep)
    assert steps[0].tool_result.status is ToolResultStatus.OK
    assert steps[0].tool_result.error_code is None
    assert steps[0].status is ToolResultStatus.OK
    assert steps[0].error_code is None
