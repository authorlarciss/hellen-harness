"""tau/beta: новый prompt path скрывает model и показывает role/profile."""

from __future__ import annotations

from datetime import UTC, datetime

from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import CategoricalValue, Entity, EntityId, TextValue
from hellen_ledger.psi.contracts.alpha import Session, SessionId, Turn, TurnAuthor, TurnId

from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.beta.public.identity import profile_from_entity, role_from_entity
from hellen_harness.psi.contracts.alpha import LarSettings, SessionProfile

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def test_prompt_hides_model_and_shows_role_profile() -> None:
    role_entity = Entity(
        id=EntityId("role-editor"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={
            "model": (TextValue(value="deepseek-secret"),),
            "persona": (TextValue(value="редактор"),),
            "tool": (CategoricalValue(value="archive.read"),),
        },
    )
    role = role_from_entity(role_entity)
    profile = profile_from_entity(role_entity)
    session = Session(
        id=SessionId("s1"),
        role="role-editor",
        cwd="/work",
        created_at=NOW,
    )
    user_turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="привет",
        created_at=NOW,
    )
    prompt = assemble_prompt(
        session,
        role_entity,
        (),
        user_turn,
        role_identity=role,
        profile=profile,
    )
    assert "HELLEN CONTEXT v2" in prompt
    assert "role-editor" in prompt
    assert "редактор" in prompt
    assert "archive.read" in prompt
    assert "deepseek" not in prompt
    assert "model:" not in prompt


def test_prompt_new_path_with_explicit_lar() -> None:
    role_entity = Entity(
        id=EntityId("r"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    role = role_from_entity(role_entity)
    role = role.__class__(
        id=role.id,
        lar=LarSettings(protocol="LAR", allowed_commands=("/info",)),
        persona=role.persona,
    )
    session = Session(id=SessionId("s"), role="r", cwd="/work", created_at=NOW)
    user_turn = Turn(
        id=TurnId("t"), session_id=session.id, author=TurnAuthor.USER, text="x", created_at=NOW
    )
    prompt = assemble_prompt(
        session,
        role_entity,
        (),
        user_turn,
        role_identity=role,
        profile=SessionProfile(tools=("t",)),
    )
    assert "LAR" in prompt
    assert "allowed" not in prompt  # commands don't leak as raw model config
