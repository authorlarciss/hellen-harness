"""tau/beta: prompt из роли, истории и текущего турна."""

from __future__ import annotations

from datetime import UTC, datetime

from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import CategoricalValue, Entity, EntityId, TextValue

from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.psi.contracts.alpha import (
    DynAuthor,
    DynId,
    DynTurn,
    Effect,
    EffectId,
    EffectKind,
    Pin,
    PinId,
    Session,
    SessionId,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.iota import frame_id

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def test_prompt_contains_role_history_and_current() -> None:
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={
            "model": (TextValue(value="echo"),),
            "persona": (TextValue(value="developer"),),
            "tool": (CategoricalValue(value="shell"),),
        },
    )
    session = Session(
        id=SessionId("s-1"),
        role=str(role.address),
        cwd="/work",
        created_at=NOW,
        role_rev=1,
    )
    history = (
        Turn(
            id=TurnId("t-1"),
            session_id=session.id,
            author=TurnAuthor.USER,
            text="first",
            created_at=NOW,
        ),
    )
    user = Turn(
        id=TurnId("t-2"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="current",
        created_at=NOW,
    )
    pins = (
        Pin(
            id=PinId("p-1"),
            session_id=session.id,
            text="remember this",
            created_at=NOW,
        ),
    )
    effects = (
        Effect(
            id=EffectId("e-1"),
            session_id=session.id,
            kind=EffectKind.WRITE,
            path="src/a.py",
            undo_ref="git:abc",
            created_at=NOW,
        ),
    )
    prompt = assemble_prompt(session, role, history, user, pins=pins, effects=effects)
    assert prompt.startswith("HELLEN CONTEXT v1")
    assert "developer" in prompt
    assert "user: first" in prompt
    summary = DynTurn(
        id=DynId("d-1"),
        session_id=session.id,
        static_turn_id=TurnId("t-1"),
        covers_from=1,
        covers_to=1,
        text="short first",
        author=DynAuthor.AGENT,
        created_at=NOW,
    )
    prompt = assemble_prompt(
        session,
        role,
        history,
        user,
        pins=pins,
        effects=effects,
        dyn=(summary,),
    )
    assert "user [summary]: short first" in prompt
    assert "user: first" not in prompt
    assert "pins:\n- remember this" in prompt
    assert "effects:\n- write src/a.py undo=git:abc" in prompt
    assert "current user:\ncurrent" in prompt

    first = frame_id(
        session_id="s-1",
        role=str(role.address),
        role_rev=1,
        user_turn_id="t-2",
        user_text="current",
        prompt=prompt,
    )
    second = frame_id(
        session_id="s-1",
        role=str(role.address),
        role_rev=1,
        user_turn_id="t-2",
        user_text="current",
        prompt=prompt,
    )
    assert first == second
    assert (
        frame_id(
            session_id="s-1",
            role=str(role.address),
            role_rev=1,
            user_turn_id="t-2",
            user_text="current",
            prompt=prompt + "!",
        )
        != first
    )
