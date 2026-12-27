"""tau/psi: edit/regenerate use ToolLoop with injected user_input safe points."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    EchoTool,
    ModelManifest,
    Participant,
    ParticipantKind,
    ResponderReply,
    RoleSpec,
    StreamChunk,
    ToolCall,
    TurnAuthor,
    UserInputStep,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Capture:
    def __init__(self, reply: str = "initial answer") -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.prompts.append(request.prompt)
        return ResponderReply(text=self.reply)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.prompts.append(request.prompt)
        yield StreamChunk(text=self.reply)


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
        return self._replies.pop(0)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

    def count_tokens(self, text: str) -> int | None:
        return None


class QueueInputSource:
    def __init__(self, batches: list[list[UserInputStep]]) -> None:
        self._batches = list(batches)
        self.calls = 0

    async def pending_inputs(self) -> list[UserInputStep]:
        self.calls += 1
        if not self._batches:
            return []
        return self._batches.pop(0)


def _tool_loop(
    replies: list[ResponderReply],
    batches: list[list[UserInputStep]],
) -> tuple[ToolLoop, ScriptedProvider, QueueInputSource, ToolDispatcher]:
    provider = ScriptedProvider(replies)
    source = QueueInputSource(batches)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[EchoTool()]),
        approval_gate=None,
    )
    loop = ToolLoop(provider, dispatcher, input_source=source)
    return loop, provider, source, dispatcher


async def test_regenerate_uses_tool_loop_with_injected_user_input_and_steps(
    tmp_path: Path,
) -> None:
    # First runtime creates role/session/participant and initial turns without ToolLoop.
    capture = Capture("initial answer")
    setup_runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await setup_runtime.put_role(RoleSpec(id="role-assistant", model="echo"))
    await setup_runtime.put_role(
        RoleSpec(
            id="role-alice",
            model="echo",
            tools=("echo",),
            max_depth=2,
            persona="AlicePersona",
        )
    )
    session = await setup_runtime.create_session("role-assistant", cwd="/work")
    await setup_runtime.append_participant(
        session.id,
        Participant(
            participant_id="alice",
            session_id=session.id,
            kind=ParticipantKind.AGENT,
            display_name="Alice",
            role_id="role-alice",
        ),
    )
    first = await setup_runtime.send(session.id, "hello")
    assert first.agent_turn.text == "initial answer"
    second = await setup_runtime.send(session.id, "second message")

    injected_1 = UserInputStep(
        message_id="inj-1",
        inbox_id="inbox-1",
        text="first injected during regenerate",
    )
    injected_2 = UserInputStep(
        message_id="inj-2",
        inbox_id="inbox-2",
        text="second injected during regenerate",
    )
    loop, provider, source, _dispatcher = _tool_loop(
        [
            ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="call-echo",
                        name="echo",
                        arguments={"text": "tool hi"},
                    ),
                ),
            ),
            ResponderReply(text="regenerated final"),
        ],
        [[injected_1], [injected_2]],
    )
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        tool_loop=loop,
        responder=Capture("responder must not be used"),
    )
    result = await runtime.regenerate(
        session.id,
        second.agent_turn.id,
        participant_id="alice",
        exchange_id="ex-regen",
    )
    assert result.agent_turn.text == "regenerated final"
    assert result.agent_turn.author is TurnAuthor.AGENT
    assert result.agent_turn.owner == "shared"
    assert result.agent_turn.sender_participant_id == "alice"
    assert result.agent_turn.target_participant_id == "user"
    assert result.agent_turn.exchange_id == "ex-regen"
    assert await runtime.line_tip(session.id) == result.agent_turn.id
    assert result.tool_loop is not None
    assert source.calls == 2
    assert len(provider.requests) == 2

    first_request = provider.requests[0]
    assert str(first_request.role.id) == "role-alice"
    assert first_request.profile is not None
    assert first_request.profile.tools == ("echo",)
    assert first_request.profile.max_depth == 2
    assert "AlicePersona" in first_request.prompt
    assert [message.message_id for message in first_request.user_messages] == ["inj-1"]
    assert "first injected during regenerate" in first_request.prompt
    assert any(spec.name == "echo" for spec in first_request.tools)
    assert [turn.id for turn in first_request.history] == [
        first.user_turn.id,
        first.agent_turn.id,
    ]
    second_request = provider.requests[1]
    assert [message.message_id for message in second_request.user_messages] == [
        "inj-1",
        "inj-2",
    ]
    assert "second injected during regenerate" in second_request.prompt

    # ToolLoop trajectory is mixed: injected input, tool call, injected input.
    trajectory = [
        "input" if isinstance(step, UserInputStep) else step.tool_call.id
        for step in result.tool_loop.steps
    ]
    assert trajectory == [
        "input",
        "call-echo",
        "input",
    ]
    assert [step.message_id for step in result.tool_loop.user_inputs] == [
        "inj-1",
        "inj-2",
    ]
    assert [step.message_id for step in result.tool_loop.user_inputs] == [
        "inj-1",
        "inj-2",
    ]
    assert len(result.tool_steps) == 1
    assert result.tool_steps[0].tool_call.id == "call-echo"
    assert result.tool_steps[0].tool_result.ok is True
    assert result.tool_steps[0].tool_result.output == "echo: tool hi"

    # Mixed steps persisted in archive in safe-point/trajectory order.
    stored = await runtime.steps(session.id, turn_id=result.agent_turn.id)
    assert [
        "input" if isinstance(step, UserInputStep) else step.tool_call.id for step in stored
    ] == [
        "input",
        "call-echo",
        "input",
    ]
    stored_inputs = [step for step in stored if isinstance(step, UserInputStep)]
    assert [step.message_id for step in stored_inputs] == ["inj-1", "inj-2"]
    assert stored_inputs[0].session_id == session.id
    assert stored_inputs[0].turn_id == result.agent_turn.id
    assert stored_inputs[0].exchange_id == "ex-regen"


async def test_edit_uses_tool_loop_and_persists_mixed_steps(tmp_path: Path) -> None:
    capture = Capture("initial answer")
    setup_runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await setup_runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await setup_runtime.create_session("role-dev", cwd="/work")
    first = await setup_runtime.send(session.id, "hello")

    injected = UserInputStep(
        message_id="edit-inj",
        text="edit injected input",
    )
    loop, provider, source, _ = _tool_loop(
        [
            ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="edit-call",
                        name="echo",
                        arguments={"text": "edited tool"},
                    ),
                ),
            ),
            ResponderReply(text="edited final"),
        ],
        [[injected]],
    )
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        tool_loop=loop,
        responder=Capture("responder must not be used"),
    )
    result = await runtime.edit(session.id, first.user_turn.id, "edited message")
    assert result.user_turn.text == "edited message"
    assert result.agent_turn.text == "edited final"
    assert result.tool_loop is not None
    assert source.calls == 2
    assert any(spec.name == "echo" for spec in provider.requests[0].tools)
    assert [message.message_id for message in provider.requests[0].user_messages] == ["edit-inj"]
    assert await runtime.line_tip(session.id) == result.agent_turn.id
    stored = await runtime.steps(session.id, turn_id=result.agent_turn.id)
    assert any(isinstance(step, UserInputStep) and step.message_id == "edit-inj" for step in stored)
    tool_stored = [step for step in stored if not isinstance(step, UserInputStep)]
    assert any(step.tool_call.id == "edit-call" for step in tool_stored)


async def test_regenerate_without_tool_loop_keeps_legacy_responder_path(
    tmp_path: Path,
) -> None:
    capture = Capture("initial answer")
    setup_runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await setup_runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await setup_runtime.create_session("role-dev", cwd="/work")
    first = await setup_runtime.send(session.id, "hello")
    capture.reply = "legacy regenerated"
    result = await setup_runtime.regenerate(session.id, first.agent_turn.id)
    assert result.agent_turn.text == "legacy regenerated"
    assert result.agent_turn.sender_participant_id == "agent"
    assert result.agent_turn.target_participant_id is None
    assert result.agent_turn.exchange_id is None
    assert result.tool_loop is None
    assert result.tool_steps == ()
    assert await setup_runtime.steps(session.id, turn_id=result.agent_turn.id) == ()
    assert await setup_runtime.line_tip(session.id) == result.agent_turn.id
    assert "current user:\nhello" in capture.prompts[-1]
