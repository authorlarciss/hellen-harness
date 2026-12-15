"""tau/alpha: role, profile и model binding разделены."""

from __future__ import annotations

from dataclasses import fields

import pytest

from hellen_harness.alpha.public.identity import (
    AgentRole,
    LarSettings,
    ModelBinding,
    SessionProfile,
)


def test_role_has_no_model_fields() -> None:
    names = {field.name for field in fields(AgentRole)}
    assert "model" not in names
    assert "provider" not in names
    assert "credential_ref" not in names


def test_role_lar_and_persona() -> None:
    role = AgentRole(
        id="role-editor",
        lar=LarSettings(protocol="LAR", allowed_commands=("/info", "/role")),
        persona="редактор книги",
        instructions="Не придумывай факты.",
    )
    assert role.lar.enabled
    assert role.lar.allowed_commands == ("/info", "/role")
    assert role.persona == "редактор книги"


def test_profile_is_technical_and_has_no_model() -> None:
    profile = SessionProfile(
        tools=("archive.read", "workspace.read"),
        capabilities=("archive.read",),
        context_limit=100_000,
        architecture="single-runtime",
        workspace_scope="book",
    )
    names = {field.name for field in fields(SessionProfile)}
    assert "model" not in names
    assert "provider" not in names
    assert profile.context_limit == 100_000


def test_model_binding_validation() -> None:
    binding = ModelBinding(provider="deepseek", model="deepseek-chat", params={"temperature": 0.2})
    assert binding.credential_ref is None
    with pytest.raises(ValueError):
        ModelBinding(provider="", model="x")
    with pytest.raises(ValueError):
        ModelBinding(provider="p", model="")
    with pytest.raises(ValueError):
        ModelBinding(provider="p", model="m", credential_ref="")


def test_role_profile_model_are_distinct() -> None:
    role = AgentRole(id="r")
    profile = SessionProfile(tools=("archive.read",))
    binding = ModelBinding(provider="p", model="m")
    assert role.id == "r"
    assert profile.tools == ("archive.read",)
    assert binding.model == "m"
