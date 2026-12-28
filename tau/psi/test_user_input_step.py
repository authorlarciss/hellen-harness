"""tau/psi: immutable user_input step DTO/archive/API/roundtrip."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_storage.psi.contracts.alpha import BlobRef
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import (
    ArchiveSessionStore,
    ArchiveSessionStoreError,
)
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    InputStep,
    RoleSpec,
    Session,
    SessionId,
    StepInput,
    StepKind,
    ToolCall,
    ToolResult,
    ToolStep,
    Turn,
    TurnAuthor,
    TurnId,
    UserInputStatus,
    UserInputStep,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
BLOB = BlobRef(sha256="a" * 64, media_type="text/plain", size=5)


def _store(tmp_path: Path) -> ArchiveSessionStore:
    storage = StorageResolver().make_json_storage(tmp_path / "ledger")
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
    )
    return ArchiveSessionStore(engine, clock=lambda: NOW)


def _session() -> Session:
    return Session(
        id=SessionId("s-input"),
        role="role-dev",
        cwd="/work",
        created_at=NOW,
    )


def _turn(turn_id: str, *, parent_id: TurnId | None = None) -> Turn:
    return Turn(
        id=TurnId(turn_id),
        session_id=SessionId("s-input"),
        author=TurnAuthor.AGENT,
        text="agent step",
        created_at=NOW,
        parent_id=parent_id,
        frame_id="sha256:frame",
        branch=0,
    )


def _tool_step(call_id: str = "call-1") -> ToolStep:
    return ToolStep(
        iteration=1,
        tool_call=ToolCall(id=call_id, name="echo", arguments={"text": "hi"}),
        tool_result=ToolResult(
            call_id=call_id,
            name="echo",
            ok=True,
            output="echo: hi",
        ),
    )


async def _seed(tmp_path: Path) -> tuple[ArchiveSessionStore, Session, Turn]:
    store = _store(tmp_path)
    await store.ensure_schema()
    session = _session()
    await store.create_session(session)
    turn = _turn("t-agent")
    await store.append_turn(turn)
    return store, session, turn


def test_user_input_dto_validation_and_immutability() -> None:
    assert InputStep is UserInputStep
    assert StepInput is UserInputStep
    assert UserInputStatus.DELIVERED.value == "delivered"
    assert UserInputStatus.CANCELLED.value == "cancelled"
    assert StepKind.USER_INPUT.value == "user_input"
    assert _tool_step().kind is StepKind.TOOL_CALL

    text_step = UserInputStep(
        message_id="m1",
        inbox_id="i1",
        text="hello",
        session_id=SessionId("s-input"),
        turn_id=TurnId("t-agent"),
        exchange_id="ex-1",
    )
    assert text_step.kind is StepKind.USER_INPUT
    assert text_step.actor is Actor.USER
    assert text_step.status is UserInputStatus.DELIVERED
    assert text_step.iteration == 1
    with pytest.raises(FrozenInstanceError):
        text_step.text = "changed"  # type: ignore[misc]

    input_step = UserInputStep(
        message_id="m2",
        input={"text": "json", "items": [1, True, None]},
        status=UserInputStatus.CANCELLED,
        iteration=2,
    )
    assert input_step.input == {"text": "json", "items": [1, True, None]}
    assert input_step.actor is Actor.USER
    assert input_step.status is UserInputStatus.CANCELLED

    attachments_step = UserInputStep(
        message_id="m3",
        attachments=(BLOB,),
    )
    assert attachments_step.attachments == (BLOB,)
    assert attachments_step.text is None and attachments_step.input is None

    with pytest.raises(ValueError):
        UserInputStep(message_id="")
    with pytest.raises(ValueError):
        UserInputStep(message_id="m", text="hi", actor=Actor.AGENT)
    with pytest.raises(ValueError):
        UserInputStep(message_id="m", text="hi", status="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        UserInputStep(message_id="m")
    with pytest.raises(ValueError):
        UserInputStep(message_id="m", text="hi", input={"a": 1})
    with pytest.raises(ValueError):
        UserInputStep(message_id="m", input=b"bytes")
    with pytest.raises(ValueError):
        UserInputStep(message_id="m", input={1: "bad-key"})
    with pytest.raises(ValueError):
        UserInputStep(message_id="m", text="hi", iteration=0)
    with pytest.raises(ValueError):
        UserInputStep(message_id="m", text="hi", kind=StepKind.TOOL_CALL)
    with pytest.raises(ValueError):
        UserInputStep(message_id="m", text="hi", session_id=SessionId(" "))
    with pytest.raises(ValueError):
        UserInputStep(message_id="m", text="hi", attachments=("bad",))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ToolStep(
            iteration=1,
            tool_call=ToolCall(id="c", name="echo", arguments={}),
            tool_result=ToolResult(call_id="c", name="echo", ok=True, output="ok"),
            kind=StepKind.USER_INPUT,
        )


async def test_user_input_archive_roundtrip_reopen_ordering_and_legacy(
    tmp_path: Path,
) -> None:
    store, session, turn = await _seed(tmp_path)
    tool = _tool_step()
    text_input = UserInputStep(
        message_id="m-text",
        inbox_id="inbox-1",
        text="please check this",
        turn_id=turn.id,
        exchange_id="exchange-1",
    )
    json_input = UserInputStep(
        message_id="m-json",
        input={"payload": {"ok": True}, "n": 2},
        status=UserInputStatus.CANCELLED,
        turn_id=turn.id,
    )
    attachment_input = UserInputStep(
        message_id="m-attach",
        attachments=(BLOB,),
        turn_id=turn.id,
    )
    appended = await store.append_steps(
        session.id,
        turn.id,
        (tool, text_input, json_input, attachment_input),
        created_at=NOW,
        exchange_id="exchange-1",
    )
    assert isinstance(appended[0], ToolStep) and appended[0] == tool
    assert isinstance(appended[1], UserInputStep)
    assert appended[1].message_id == "m-text"
    assert appended[1].session_id == session.id
    assert appended[1].turn_id == turn.id
    assert appended[1].exchange_id == "exchange-1"

    steps = await store.list_steps(session.id, turn_id=turn.id)
    assert [type(step) for step in steps] == [
        ToolStep,
        UserInputStep,
        UserInputStep,
        UserInputStep,
    ]
    assert steps[0].kind is StepKind.TOOL_CALL
    assert isinstance(steps[1], UserInputStep)
    assert steps[1].message_id == "m-text"
    assert steps[1].inbox_id == "inbox-1"
    assert steps[1].text == "please check this"
    assert steps[1].actor is Actor.USER
    assert steps[1].status is UserInputStatus.DELIVERED
    assert steps[1].session_id == session.id
    assert steps[1].turn_id == turn.id
    assert steps[1].exchange_id == "exchange-1"
    assert isinstance(steps[2], UserInputStep)
    assert steps[2].input == {"payload": {"ok": True}, "n": 2}
    assert steps[2].status is UserInputStatus.CANCELLED
    assert isinstance(steps[3], UserInputStep)
    assert steps[3].attachments == (BLOB,)
    assert steps[3].text is None and steps[3].input is None

    user_inputs = await store.list_user_inputs(session.id, turn_id=turn.id)
    assert [item.message_id for item in user_inputs] == ["m-text", "m-json", "m-attach"]
    assert await store.list_user_inputs(SessionId("other")) == ()

    # Archive entity axes: user_input kind, actor, safe text/JSON input, attachments.
    entities = await store._step_entities(session.id)  # noqa: SLF001
    by_message = {
        e.facets["hellen.session.step_message_id"][0].value: e  # type: ignore[union-attr]
        for e in entities
        if "hellen.session.step_message_id" in e.facets
    }

    def facet_value(entity: object, axis: str) -> object:
        from hellen_axis.psi.contracts.alpha import Entity

        assert isinstance(entity, Entity)
        return entity.facets[axis][0].value  # type: ignore[union-attr]

    text_entity = by_message["m-text"]
    assert facet_value(text_entity, "hellen.session.step_kind") == "user_input"
    assert facet_value(text_entity, "hellen.session.step_actor") == "user"
    assert facet_value(text_entity, "hellen.session.step_input") == "please check this"
    assert facet_value(text_entity, "hellen.session.step_input_format") == "text"
    json_entity = by_message["m-json"]
    assert facet_value(json_entity, "hellen.session.step_input") == (
        '{"n": 2, "payload": {"ok": true}}'
    )
    assert facet_value(json_entity, "hellen.session.step_input_format") == "json"
    assert "hellen.session.step_attachments" in by_message["m-attach"].facets

    # JSON reopen preserves read API; runtime reopen sees same steps.
    reopened = _store(tmp_path)
    read_back = await reopened.list_steps(session.id, turn_id=turn.id)
    assert read_back == steps
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    runtime_steps = await runtime.steps(session.id, turn_id=turn.id)
    assert runtime_steps == steps
    runtime_inputs = await runtime.user_inputs(session.id, turn_id=turn.id)
    assert runtime_inputs == user_inputs


async def test_user_input_store_owner_invalid_and_duplicates(tmp_path: Path) -> None:
    store, session, turn = await _seed(tmp_path)
    unknown_session = SessionId("missing")
    unknown_turn = TurnId("missing-turn")
    step = UserInputStep(message_id="m1", text="hello", session_id=session.id, turn_id=turn.id)
    with pytest.raises(ArchiveSessionStoreError, match="owner session"):
        await store.append_user_input(unknown_session, turn.id, step)
    with pytest.raises(ArchiveSessionStoreError, match="owner turn"):
        await store.append_user_input(session.id, unknown_turn, step)
    wrong_session_step = UserInputStep(
        message_id="m2",
        text="hello",
        session_id=SessionId("other"),
        turn_id=turn.id,
    )
    with pytest.raises(ArchiveSessionStoreError, match="session_id"):
        await store.append_user_input(session.id, turn.id, wrong_session_step)
    wrong_turn_step = UserInputStep(
        message_id="m3",
        text="hello",
        session_id=session.id,
        turn_id=TurnId("other-turn"),
    )
    with pytest.raises(ArchiveSessionStoreError, match="turn_id"):
        await store.append_user_input(session.id, turn.id, wrong_turn_step)
    await store.append_steps(
        session.id,
        turn.id,
        (
            UserInputStep(
                message_id="m-ok",
                inbox_id="inbox-ok",
                text="hello",
                turn_id=turn.id,
            ),
        ),
    )
    with pytest.raises(ArchiveSessionStoreError, match="message_id"):
        await store.append_steps(
            session.id,
            turn.id,
            (UserInputStep(message_id="m-ok", text="dup", turn_id=turn.id),),
        )
    with pytest.raises(ArchiveSessionStoreError, match="inbox_id"):
        await store.append_steps(
            session.id,
            turn.id,
            (
                UserInputStep(
                    message_id="m-other",
                    inbox_id="inbox-ok",
                    text="dup",
                    turn_id=turn.id,
                ),
            ),
        )

    # Append via explicit store method with step carrying owner; no duplicate across
    # another turn is allowed because ownership scope is per-turn.
    second_turn = _turn("t-second", parent_id=turn.id)
    await store.append_turn(second_turn)
    second = await store.append_user_input(
        UserInputStep(
            message_id="m-ok",
            inbox_id="inbox-ok",
            text="same ids on another turn",
            session_id=session.id,
            turn_id=second_turn.id,
        )
    )
    assert second.turn_id == second_turn.id
    assert second.message_id == "m-ok"

    # Exchange conflict rejected.
    with pytest.raises(ValueError, match="exchange_id"):
        await store.append_steps(
            session.id,
            second_turn.id,
            (
                UserInputStep(
                    message_id="m-ex",
                    text="x",
                    exchange_id="ex-a",
                    turn_id=second_turn.id,
                ),
            ),
            exchange_id="ex-b",
        )


async def test_user_input_runtime_append_api_and_reopen(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    step = UserInputStep(
        message_id="m-runtime",
        inbox_id="inbox-runtime",
        text="injected",
        turn_id=result.agent_turn.id,
    )
    appended = await runtime.append_user_input(session.id, result.agent_turn.id, step)
    assert appended.message_id == "m-runtime"
    assert appended.turn_id == result.agent_turn.id
    assert await runtime.user_inputs(session.id, turn_id=result.agent_turn.id) == (appended,)
    assert any(
        isinstance(item, UserInputStep) and item.message_id == "m-runtime"
        for item in await runtime.steps(session.id, turn_id=result.agent_turn.id)
    )

    reopened = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    inputs = await reopened.user_inputs(session.id, turn_id=result.agent_turn.id)
    assert inputs == (appended,)
