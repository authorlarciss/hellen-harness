"""tau/psi: participant-selected send/stream/regenerate harness API."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId, TextValue
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    ContextSettings,
    DynOwner,
    Participant,
    ParticipantDisabledError,
    ParticipantKind,
    ParticipantNotAgentError,
    ParticipantNotFoundError,
    ParticipantStatus,
    Pin,
    PinAuthor,
    PinId,
    ResponderReply,
    RoleSpec,
    Session,
    SessionId,
    StreamChunk,
    StreamKind,
    Turn,
    TurnAuthor,
    TurnId,
    TurnKind,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Capture:
    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return ResponderReply(text=f"echo: {request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(text=f"echo: {request.user_turn.text}")


def _store_on(path: Path) -> ArchiveSessionStore:
    storage = StorageResolver().make_json_storage(path)
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
    )
    return ArchiveSessionStore(engine, clock=lambda: NOW)


async def _setup(
    tmp_path: Path,
) -> tuple[Any, Capture, Any, Session, str]:
    capture = Capture()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(
        RoleSpec(
            id="role-assistant",
            model="echo",
            tools=("echo",),
            max_depth=1,
            persona="SessionPersona",
        )
    )
    await runtime.put_role(
        RoleSpec(
            id="role-alice",
            model="echo",
            tools=("echo",),
            max_depth=2,
            persona="AlicePersona",
        )
    )
    await runtime.put_role(
        RoleSpec(
            id="role-profile",
            model="echo",
            tools=("echo",),
            max_depth=4,
            persona="ProfilePersona",
        )
    )
    session = await runtime.create_session("role-assistant", cwd="/work")
    await runtime.append_participant(
        session.id,
        Participant(
            participant_id="alice",
            session_id=session.id,
            kind=ParticipantKind.AGENT,
            display_name="Alice",
            role_id="role-alice",
        ),
    )
    await runtime.append_participant(
        session.id,
        Participant(
            participant_id="bob",
            session_id=session.id,
            kind=ParticipantKind.AGENT,
            display_name="Bob",
        ),
    )
    await runtime.append_participant(
        session.id,
        Participant(
            participant_id="human",
            session_id=session.id,
            kind=ParticipantKind.USER,
            display_name="Human",
        ),
    )
    await runtime.append_participant(
        session.id,
        Participant(
            participant_id="carol",
            session_id=session.id,
            kind=ParticipantKind.AGENT,
            display_name="Carol",
            profile_key="role-profile",
        ),
    )
    await runtime.update_participant_status(
        session.id,
        "bob",
        ParticipantStatus.DISABLED,
    )

    # Seed interleaved shared/private turns through archive storage.
    store = _store_on(tmp_path / "ledger")
    shared = Turn(
        id=TurnId("t-shared"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="shared note",
        created_at=NOW,
    )
    alice_private = Turn(
        id=TurnId("t-alice"),
        session_id=session.id,
        author=TurnAuthor.AGENT,
        text="alice private secret",
        created_at=NOW,
        parent_id=TurnId("t-shared"),
        frame_id="frame-alice",
        owner=DynOwner.participant("alice"),
        sender_participant_id="alice",
    )
    bob_private = Turn(
        id=TurnId("t-bob"),
        session_id=session.id,
        author=TurnAuthor.AGENT,
        text="bob private secret",
        created_at=NOW,
        parent_id=TurnId("t-alice"),
        frame_id="frame-bob",
        owner=DynOwner.participant("bob"),
        sender_participant_id="bob",
    )
    for turn in (shared, alice_private, bob_private):
        await store.append_turn(turn)

    # Reopen runtime on updated archive with a fresh capture provider.
    capture2 = Capture()
    reopened = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture2,
    )
    return reopened, capture2, store, session, "session"


async def test_selected_send_role_profile_context_exchange_alias_and_legacy(
    tmp_path: Path,
) -> None:
    runtime, capture, store, session, _ = await _setup(tmp_path)
    await runtime.set_context(
        session.id,
        ContextSettings(mode=ContextMode.DYNAMIC, raw_tail=0),
    )
    turns = await runtime.history(session.id)
    shared_id = next(turn.id for turn in turns if turn.id == TurnId("t-shared"))
    alice_id = next(turn.id for turn in turns if turn.id == TurnId("t-alice"))
    bob_id = next(turn.id for turn in turns if turn.id == TurnId("t-bob"))

    # Owner-scoped dyn: shared + alice for alice context, bob hidden.
    await runtime.write_summary(
        session.id,
        shared_id,
        "SHARED-DYN",
        owner="shared",
    )
    await runtime.write_summary(
        session.id,
        alice_id,
        "ALICE-DYN",
        owner="participant:alice",
    )
    await runtime.write_summary(
        session.id,
        bob_id,
        "BOB-DYN",
        owner="participant:bob",
    )

    result = await runtime.send(
        session.id,
        "hello alice",
        participant_id="alice",
    )
    user_turn = result.user_turn
    agent_turn = result.agent_turn
    assert user_turn.author is TurnAuthor.USER
    assert user_turn.kind is TurnKind.USER_MESSAGE
    assert user_turn.owner == "shared"
    assert user_turn.sender_participant_id == "user"
    assert user_turn.target_participant_id == "alice"
    assert user_turn.exchange_id
    assert agent_turn.author is TurnAuthor.AGENT
    assert agent_turn.kind is TurnKind.AGENT_RUN
    assert agent_turn.owner == "shared"
    assert agent_turn.sender_participant_id == "alice"
    assert agent_turn.target_participant_id == "user"
    assert agent_turn.exchange_id == user_turn.exchange_id

    request = capture.requests[-1]
    assert str(request.role.id) == "role-alice"
    assert request.profile is not None
    assert request.profile.tools == ("echo",)
    assert request.profile.max_depth == 2
    assert [turn.id for turn in request.history] == [shared_id, alice_id]
    assert request.user_turn.target_participant_id == "alice"
    assert request.user_turn.exchange_id == user_turn.exchange_id
    assert "AlicePersona" in request.prompt
    assert "SHARED-DYN" in request.prompt
    assert "ALICE-DYN" in request.prompt
    assert "BOB-DYN" not in request.prompt
    assert "shared note" not in request.prompt
    assert "alice private secret" not in request.prompt
    assert "bob private secret" not in request.prompt

    # target_participant_id alias selects same participant.
    alias = await runtime.send(
        session.id,
        "alias hello",
        target_participant_id="alice",
    )
    assert alias.agent_turn.sender_participant_id == "alice"
    assert alias.user_turn.target_participant_id == "alice"

    # profile_key resolves a role profile; participant role fallback uses session role.
    carol = await runtime.send(session.id, "profile key", participant_id="carol")
    assert carol.agent_turn.sender_participant_id == "carol"
    carol_request = capture.requests[-1]
    assert carol_request.profile is not None
    assert carol_request.profile.tools == ("echo",)
    assert carol_request.profile.max_depth == 4
    assert str(carol_request.role.id) == "role-assistant"
    assert "tools: echo" in carol_request.prompt
    assert "max_depth: 4" in carol_request.prompt

    # Legacy default path without selection is unchanged.
    legacy = await runtime.send(session.id, "legacy")
    assert legacy.user_turn.sender_participant_id == "user"
    assert legacy.user_turn.target_participant_id is None
    assert legacy.user_turn.exchange_id is None
    assert legacy.agent_turn.sender_participant_id == "agent"
    assert legacy.agent_turn.target_participant_id is None
    assert legacy.agent_turn.exchange_id is None
    assert str(capture.requests[-1].role.id) == "role-assistant"

    # Branch/line-tip is respected: tip shared causes history to be just shared.
    await runtime.set_line_tip(session.id, shared_id)
    await runtime.send(session.id, "branch hello", participant_id="alice")
    branch_request = capture.requests[-1]
    assert [turn.id for turn in branch_request.history] == [shared_id]
    assert branch_request.user_turn.parent_id == shared_id
    branch_agent = (await runtime.history(session.id))[-1]
    assert branch_agent.sender_participant_id == "alice"

    # Reopen keeps participant role/profile selection and disabled status.
    reopened = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=Capture(),
    )
    reopened_result = await reopened.send(
        session.id,
        "after reopen",
        participant_id="alice",
    )
    assert reopened_result.agent_turn.sender_participant_id == "alice"
    # Public participant API.
    participants = await reopened.participants(session.id)
    assert [item.participant_id for item in participants] == [
        "alice",
        "bob",
        "human",
        "carol",
    ]
    assert (await reopened.get_participant(session.id, "alice")).role_id == "role-alice"  # type: ignore[union-attr]
    with pytest.raises(ParticipantDisabledError) as disabled_error:
        await reopened.send(session.id, "disabled reopen", participant_id="bob")
    assert disabled_error.value.code == "participant_disabled"
    assert isinstance(store, ArchiveSessionStore)


async def test_selected_send_validation_and_stream_events(tmp_path: Path) -> None:
    runtime, capture, _store, session, _ = await _setup(tmp_path)
    await runtime.set_context(
        session.id,
        ContextSettings(mode=ContextMode.DYNAMIC, raw_tail=0),
    )
    with pytest.raises(ParticipantNotFoundError) as missing:
        await runtime.send(session.id, "missing", participant_id="nobody")
    assert missing.value.code == "participant_not_found"
    with pytest.raises(ParticipantDisabledError):
        await runtime.send(session.id, "disabled", participant_id="bob")
    with pytest.raises(ParticipantNotAgentError) as human:
        await runtime.send(session.id, "human", participant_id="human")
    assert human.value.code == "participant_not_agent"
    with pytest.raises(ValueError, match="differ"):
        await runtime.send(
            session.id,
            "mismatch",
            participant_id="alice",
            target_participant_id="carol",
        )
    with pytest.raises(ValueError, match="participant_id"):
        await runtime.send(session.id, "bad id", participant_id="bad id")
    with pytest.raises(ValueError, match="exchange_id requires participant_id"):
        await runtime.send(session.id, "no participant", exchange_id="ex-1")

    # Explicit exchange_id is reused for both turns.
    explicit = await runtime.send(
        session.id,
        "with exchange",
        participant_id="alice",
        exchange_id="ex-explicit",
    )
    assert explicit.user_turn.exchange_id == "ex-explicit"
    assert explicit.agent_turn.exchange_id == "ex-explicit"

    # Stream selected agent emits user/delta/done with participant fields.
    events = [
        event
        async for event in runtime.stream(
            session.id,
            "stream alice",
            participant_id="alice",
        )
    ]
    assert events[0].kind is StreamKind.USER
    assert events[-1].kind is StreamKind.DONE
    assert events[-1].turn is not None
    assert events[-1].turn.sender_participant_id == "alice"
    assert events[-1].turn.target_participant_id == "user"
    assert events[-1].turn.owner == "shared"
    assert events[0].turn is not None
    assert events[0].turn.sender_participant_id == "user"
    assert events[0].turn.target_participant_id == "alice"
    assert events[0].turn.exchange_id == events[-1].turn.exchange_id
    assert any(event.kind is StreamKind.DELTA for event in events)
    stream_request = capture.requests[-1]
    assert str(stream_request.role.id) == "role-alice"
    assert stream_request.user_turn.target_participant_id == "alice"

    with pytest.raises(ParticipantDisabledError):
        async for _event in runtime.stream(session.id, "bad stream", participant_id="bob"):
            pass

    # Regenerate with participant selection keeps alice role/sender and exchange.
    regenerated = await runtime.regenerate(
        session.id,
        events[-1].turn.id,
        participant_id="alice",
    )
    assert regenerated.agent_turn.id != events[-1].turn.id
    assert regenerated.agent_turn.sender_participant_id == "alice"
    assert regenerated.agent_turn.target_participant_id == "user"
    assert regenerated.agent_turn.owner == "shared"
    assert regenerated.agent_turn.exchange_id == events[0].turn.exchange_id
    assert str(capture.requests[-1].role.id) == "role-alice"
    assert [turn.id for turn in capture.requests[-1].history] == [
        turn.id
        for turn in await runtime.line(session.id)
        if turn.id not in {events[0].turn.id, events[-1].turn.id, regenerated.agent_turn.id}
    ]


def test_context_pins_owner_scope_shared_and_own_private() -> None:
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={"model": (TextValue(value="echo"),)},
    )
    session = Session(
        id=SessionId("s-pins"),
        role=str(role.address),
        cwd="/work",
        created_at=NOW,
    )
    history = (
        Turn(
            id=TurnId("t0"),
            session_id=session.id,
            author=TurnAuthor.USER,
            text="history",
            created_at=NOW,
        ),
    )
    current = Turn(
        id=TurnId("cur"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="next",
        created_at=NOW,
    )
    pins = (
        Pin(
            id=PinId("p-shared"),
            session_id=session.id,
            text="SHARED-PIN",
            created_at=NOW,
            author=PinAuthor.USER,
            owner=DynOwner.SHARED,
        ),
        Pin(
            id=PinId("p-alice"),
            session_id=session.id,
            text="ALICE-PIN",
            created_at=NOW,
            author=PinAuthor.AGENT,
            owner=DynOwner.participant("alice"),
        ),
        Pin(
            id=PinId("p-bob"),
            session_id=session.id,
            text="BOB-PIN",
            created_at=NOW,
            author=PinAuthor.AGENT,
            owner=DynOwner.participant("bob"),
        ),
    )
    shared_prompt = assemble_prompt(session, role, history, current, pins=pins, raw_tail=0)
    assert "SHARED-PIN" in shared_prompt
    assert "ALICE-PIN" not in shared_prompt
    assert "BOB-PIN" not in shared_prompt
    alice_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        pins=pins,
        raw_tail=0,
        owner="participant:alice",
    )
    assert "SHARED-PIN" in alice_prompt
    assert "ALICE-PIN" in alice_prompt
    assert "BOB-PIN" not in alice_prompt
    bob_prompt = assemble_prompt(
        session,
        role,
        history,
        current,
        pins=pins,
        raw_tail=0,
        owner="participant:bob",
    )
    assert "SHARED-PIN" in bob_prompt
    assert "BOB-PIN" in bob_prompt
    assert "ALICE-PIN" not in bob_prompt
