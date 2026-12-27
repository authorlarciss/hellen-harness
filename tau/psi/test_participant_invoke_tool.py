"""tau/psi: agent.invoke ParticipantInvokeTool DTO/validation/approval/ToolLoop."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.beta.public.participant_invoke import (
    DEFAULT_PARTICIPANT_INVOKE_TIMEOUT_S,
    PARTICIPANT_INVOKE_SCOPE,
    PARTICIPANT_INVOKE_TOOL_NAME,
    ParticipantInvokeTool,
)
from hellen_harness.psi.bootstrap import build_runtime

# remove placeholder import if present
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ChatRequest,
    ModelManifest,
    ParticipantInvocation,
    ParticipantInvoker,
    PolicyDeniedError,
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
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


class RecordingInvoker:
    def __init__(self, response: object = None) -> None:
        self.calls: list[ParticipantInvocation] = []
        self.response = (
            {"invocation_id": "inv-1", "status": "queued"} if response is None else response
        )

    async def invoke(self, invocation: ParticipantInvocation) -> object:
        self.calls.append(invocation)
        return self.response


class FailingInvoker:
    async def invoke(self, invocation: ParticipantInvocation) -> object:
        raise RuntimeError("invoke boom")


class SlowInvoker:
    async def invoke(self, invocation: ParticipantInvocation) -> object:
        await asyncio.sleep(0.2)
        return {"invocation_id": "late", "status": "queued"}


def _ctx(
    *,
    scopes: frozenset[str] = frozenset({PARTICIPANT_INVOKE_SCOPE}),
    session: str = "s1",
    metadata: dict[str, Any] | None = None,
) -> ToolContext:
    return ToolContext(
        actor=Actor.AGENT,
        scopes=scopes,
        session_id=SessionId(session),
        metadata=metadata or {},
    )


def _dispatcher(
    tool: ParticipantInvokeTool,
    *,
    approval: bool = True,
) -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate() if approval else None,
    )


async def _exec(
    dispatcher: ToolDispatcher,
    arguments: dict[str, Any],
    *,
    call_id: str = "c1",
    ctx: ToolContext | None = None,
) -> ToolResult:
    return await dispatcher.execute(
        ToolCall(id=call_id, name=PARTICIPANT_INVOKE_TOOL_NAME, arguments=arguments),
        ctx or _ctx(),
    )


def test_participant_invocation_dto_validation_and_aliases() -> None:
    invocation = ParticipantInvocation(
        target_participant_id="alice",
        message="hello",
        from_participant_id="caller",
        session_id=SessionId("s1"),
        call_id="call-1",
        metadata={"team": "core"},
    )
    assert invocation.target_participant_id == "alice"
    assert invocation.participant_id == "alice"
    assert invocation.target_participant == "alice"
    assert invocation.message == "hello"
    assert invocation.text == "hello"
    assert invocation.from_participant_id == "caller"
    assert invocation.from_participant == "caller"
    assert invocation.session_id == SessionId("s1")
    assert invocation.call_id == "call-1"
    assert invocation.metadata == {"team": "core"}

    alias = ParticipantInvocation(
        target_participant_id="bob",
        text="alias message",
        from_participant="sender",
    )
    assert alias.message == "alias message"
    assert alias.text == "alias message"
    assert alias.from_participant_id == "sender"
    assert alias.from_participant == "sender"

    class InlineInvoker:
        async def invoke(self, invocation: ParticipantInvocation) -> object:
            return {"invocation_id": "x"}

    assert isinstance(InlineInvoker(), ParticipantInvoker)

    with pytest.raises(ValueError):
        ParticipantInvocation(target_participant_id="", message="x")
    with pytest.raises(ValueError):
        ParticipantInvocation(target_participant_id="a b", message="x")
    with pytest.raises(ValueError):
        ParticipantInvocation(target_participant_id="alice")
    with pytest.raises(ValueError):
        ParticipantInvocation(target_participant_id="alice", message="a", text="b")
    with pytest.raises(ValueError):
        ParticipantInvocation(
            target_participant_id="alice",
            message="x",
            from_participant_id="a",
            from_participant="b",
        )
    with pytest.raises(ValueError):
        ParticipantInvocation(
            target_participant_id="alice",
            message="x",
            from_participant_id="bad id",
        )
    with pytest.raises(ValueError):
        ParticipantInvocation(
            target_participant_id="alice",
            message="x",
            session_id=SessionId(""),
        )
    with pytest.raises(ValueError):
        ParticipantInvocation(target_participant_id="alice", message="x", call_id="")
    with pytest.raises(ValueError):
        ParticipantInvocation(
            target_participant_id="alice",
            message="x",
            metadata=["not", "mapping"],  # type: ignore[arg-type]
        )


def test_participant_invoke_spec_and_approval_configuration() -> None:
    spec = ParticipantInvokeTool.manifest.specs[0]
    assert spec.name == PARTICIPANT_INVOKE_TOOL_NAME == "agent.invoke"
    assert spec.risk is ToolRisk.EXECUTE
    assert spec.scopes == ("agent.invoke",)
    assert spec.requires_approval is True
    assert spec.idempotent is True
    assert spec.metadata["participant_invoke"] is True
    assert set(spec.input_schema["properties"]) == {
        "participant_id",
        "target_participant_id",
        "target",
        "message",
        "text",
    }
    assert spec.input_schema["additionalProperties"] is False

    default_tool = ParticipantInvokeTool(RecordingInvoker())
    assert default_tool.requires_approval is True
    assert default_tool.timeout_s == DEFAULT_PARTICIPANT_INVOKE_TIMEOUT_S
    configured = ParticipantInvokeTool(
        RecordingInvoker(),
        requires_approval=False,
        timeout_s=1.0,
    )
    assert configured.requires_approval is False
    assert configured.manifest.specs[0].requires_approval is False
    assert configured.timeout_s == 1.0
    with pytest.raises(ValueError, match="timeout_s"):
        ParticipantInvokeTool(RecordingInvoker(), timeout_s=0)
    with pytest.raises(ValueError, match="invoker"):
        ParticipantInvokeTool(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not both"):
        ParticipantInvokeTool(RecordingInvoker(), participant_invoker=RecordingInvoker())


async def test_participant_invoke_callback_protocol_sync_and_metadata() -> None:
    invoker = RecordingInvoker()
    tool = ParticipantInvokeTool(invoker, requires_approval=False)
    dispatcher = _dispatcher(tool, approval=False)
    ctx = _ctx(metadata={"from_participant_id": "caller", "custom": "meta"})
    result = await _exec(
        dispatcher,
        {"participant_id": "alice", "message": "hello"},
        call_id="call-1",
        ctx=ctx,
    )
    assert result.ok is True
    assert result.status is ToolResultStatus.OK
    assert result.output["queued"] is True
    assert result.output["invocation_id"] == "inv-1"
    assert result.output["status"] == "queued"
    assert result.output["target_participant_id"] == "alice"
    assert result.output["call_id"] == "call-1"
    assert result.output["from_participant_id"] == "caller"
    assert len(invoker.calls) == 1
    invocation = invoker.calls[0]
    assert invocation.target_participant_id == "alice"
    assert invocation.message == "hello"
    assert invocation.from_participant_id == "caller"
    assert invocation.session_id == SessionId("s1")
    assert invocation.call_id == "call-1"
    assert invocation.metadata["custom"] == "meta"

    # target_participant_id alias and text alias.
    alias_tool = ParticipantInvokeTool(RecordingInvoker({"id": "inv-alias", "queued": True}))
    alias = await _exec(
        _dispatcher(alias_tool),
        {"target_participant_id": "bob", "text": "via alias"},
        call_id="call-alias",
    )
    assert alias.ok is True
    assert alias.output["invocation_id"] == "inv-alias"
    assert alias.output["queued"] is True
    assert alias.output["status"] == "queued"

    # Sync callable returning invocation id string.
    calls: list[ParticipantInvocation] = []

    def sync_invoker(invocation: ParticipantInvocation) -> str:
        calls.append(invocation)
        return "inv-sync"

    sync_tool = ParticipantInvokeTool(sync_invoker, requires_approval=False)
    sync_result = await _exec(
        _dispatcher(sync_tool, approval=False),
        {"target": "carol", "message": "sync"},
        call_id="call-sync",
    )
    assert sync_result.ok is True
    assert sync_result.output["invocation_id"] == "inv-sync"
    assert sync_result.output["queued"] is True
    assert calls[0].message == "sync"

    # None response generates invocation id and queued status.
    none_tool = ParticipantInvokeTool(
        lambda invocation: None,
        requires_approval=False,
    )
    none_result = await _exec(
        _dispatcher(none_tool, approval=False),
        {"participant_id": "alice", "message": "none"},
        call_id="call-none",
    )
    assert none_result.ok is True
    assert str(none_result.output["invocation_id"])
    assert none_result.output["status"] == "queued"
    assert none_result.output["queued"] is True


async def test_participant_invoke_validation_unavailable_error_timeout_and_dedupe() -> None:
    invoker = RecordingInvoker()
    tool = ParticipantInvokeTool(invoker, requires_approval=False)
    dispatcher = _dispatcher(tool, approval=False)

    invalid_cases: list[dict[str, Any]] = [
        {"message": "missing target"},
        {"participant_id": "alice"},
        {"participant_id": "alice", "message": ""},
        {"participant_id": "alice", "target_participant_id": "bob", "message": "x"},
        {"participant_id": "alice", "message": "a", "text": "b"},
        {"participant_id": "alice", "message": "x", "extra": 1},
        {"participant_id": "bad id", "message": "x"},
    ]
    for arguments in invalid_cases:
        result = await _exec(dispatcher, arguments, call_id="bad")
        assert result.ok is False
        assert result.error_code == "invalid_arguments", arguments
    assert invoker.calls == []

    unavailable = await _exec(
        _dispatcher(ParticipantInvokeTool(requires_approval=False), approval=False),
        {"participant_id": "alice", "message": "x"},
        call_id="unavailable",
    )
    assert unavailable.ok is False
    assert unavailable.error_code == "unavailable"
    assert "unavailable" in (unavailable.error or "").lower()

    failing = await _exec(
        _dispatcher(ParticipantInvokeTool(FailingInvoker()), approval=True),
        {"participant_id": "alice", "message": "x"},
        call_id="fail",
    )
    assert failing.ok is False
    assert failing.error_code == "handler_error"
    assert failing.status is ToolResultStatus.UNKNOWN
    assert "invoke boom" in (failing.error or "")

    slow_tool = ParticipantInvokeTool(
        SlowInvoker(),
        timeout_s=0.01,
        requires_approval=False,
    )
    timed_out = await _exec(
        _dispatcher(slow_tool, approval=False),
        {"participant_id": "alice", "message": "slow"},
        call_id="slow",
    )
    assert timed_out.ok is False
    assert timed_out.error_code == "timeout"
    assert timed_out.status is ToolResultStatus.UNKNOWN
    assert "timeout" in (timed_out.error or "").lower()

    # Failed invocation status mapping.
    failed_tool = ParticipantInvokeTool(
        RecordingInvoker({"invocation_id": "inv-f", "status": "failed", "error": "nope"}),
        requires_approval=False,
    )
    failed = await _exec(
        _dispatcher(failed_tool, approval=False),
        {"participant_id": "alice", "message": "x"},
        call_id="failed-status",
    )
    assert failed.ok is False
    assert failed.error_code == "failed"
    assert "nope" in (failed.error or "")

    # Dedupe by call_id: repeated call reuses cached successful result.
    dedupe_invoker = RecordingInvoker({"invocation_id": "inv-d", "status": "queued"})
    dedupe_tool = ParticipantInvokeTool(dedupe_invoker, requires_approval=False)
    dedupe_dispatcher = _dispatcher(dedupe_tool, approval=False)
    first = await _exec(
        dedupe_dispatcher,
        {"participant_id": "alice", "message": "once"},
        call_id="same-call",
    )
    second = await _exec(
        dedupe_dispatcher,
        {"participant_id": "alice", "message": "once"},
        call_id="same-call",
    )
    assert first == second
    assert len(dedupe_invoker.calls) == 1
    third = await _exec(
        dedupe_dispatcher,
        {"participant_id": "alice", "message": "once"},
        call_id="other-call",
    )
    assert third.ok is True and third.output["call_id"] == "other-call"
    assert len(dedupe_invoker.calls) == 2


async def test_participant_invoke_approval_scope_and_tool_loop() -> None:
    invoker = RecordingInvoker()
    tool = ParticipantInvokeTool(invoker)
    # Default requires approval and scope agent.invoke.
    with pytest.raises(ApprovalRequiredError):
        await _exec(
            _dispatcher(tool, approval=False),
            {"participant_id": "alice", "message": "x"},
            call_id="approval",
        )
    with pytest.raises(PolicyDeniedError):
        await _exec(
            _dispatcher(tool),
            {"participant_id": "alice", "message": "x"},
            call_id="scope",
            ctx=_ctx(scopes=frozenset()),
        )
    approved = await _exec(
        _dispatcher(tool),
        {"participant_id": "alice", "message": "approved"},
        call_id="approved",
    )
    assert approved.ok is True
    assert approved.output["invocation_id"] == "inv-1"

    # Configurable requires_approval=False works without gate.
    non_approval = ParticipantInvokeTool(
        RecordingInvoker({"invocation_id": "inv-noapproval", "status": "queued"}),
        requires_approval=False,
    )
    noapproval = await _exec(
        _dispatcher(non_approval, approval=False),
        {"participant_id": "alice", "message": "no approval"},
        call_id="noapproval",
    )
    assert noapproval.ok is True

    # ToolLoop drives agent.invoke and records ToolResult in trajectory.
    class ScriptedProvider:
        manifest = ModelManifest(
            provider_id="scripted",
            model="scripted-1",
            capabilities=("chat", "tools"),
            context_window=8192,
            max_output=1024,
            tools=True,
        )

        def __init__(self) -> None:
            self._replies = [
                ResponderReply(
                    text="",
                    tool_calls=(
                        ToolCall(
                            id="loop-call",
                            name="agent.invoke",
                            arguments={
                                "participant_id": "bob",
                                "message": "from loop",
                            },
                        ),
                    ),
                ),
                ResponderReply(text="done"),
            ]

        async def complete(self, request: ChatRequest) -> ResponderReply:
            return self._replies.pop(0)

        async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
            yield StreamChunk(text="")

        def count_tokens(self, text: str) -> int | None:
            return None

    loop_invoker = RecordingInvoker({"invocation_id": "inv-loop", "status": "queued"})
    loop_tool = ParticipantInvokeTool(
        loop_invoker,
        requires_approval=False,
    )
    provider = ScriptedProvider()
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[loop_tool])),
    )
    session = Session(
        id=SessionId("s1"),
        role="role-dev",
        cwd="/work",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="go",
        created_at=NOW,
    )
    result = await loop.run(
        ChatRequest(
            session=session,
            user_turn=turn,
            role=role,
            prompt="go",
        ),
        _ctx(metadata={"from_participant_id": "agent-main"}),
    )
    assert result.reply is not None and result.reply.text == "done"
    assert len(result.tool_steps) == 1
    step = result.tool_steps[0]
    assert step.tool_result.ok is True
    assert step.tool_result.output["queued"] is True
    assert step.tool_result.output["invocation_id"] == "inv-loop"
    assert step.tool_result.output["status"] == "queued"
    assert loop_invoker.calls[0].call_id == "loop-call"
    assert loop_invoker.calls[0].from_participant_id == "agent-main"


async def test_build_runtime_participant_invoker_registers_tool(tmp_path: Path) -> None:
    invoker = RecordingInvoker()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        participant_invoker=invoker,
        participant_invoke_requires_approval=False,
    )
    assert runtime.tool_registry is not None
    assert "agent.invoke" in runtime.tool_registry
    spec = runtime.tool_registry.get_spec("agent.invoke")
    assert spec.risk is ToolRisk.EXECUTE
    assert spec.scopes == ("agent.invoke",)
    assert spec.requires_approval is False
    assert runtime.tool_loop is not None

    default_runtime = await build_runtime(
        tmp_path / "ledger-default",
        tmp_path / "model-default",
        participant_invoker=RecordingInvoker(),
    )
    assert default_runtime.tool_registry is not None
    assert "agent.invoke" in default_runtime.tool_registry
    assert default_runtime.tool_registry.get_spec("agent.invoke").requires_approval is True
    assert RoleSpec(id="r", model="echo").id == "r"
