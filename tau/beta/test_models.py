"""tau/beta: hellen.model contract/registry/echo provider."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    EchoModelProvider,
    ModelBinding,
    ModelManifest,
    ModelProfile,
    ResponderReply,
    Session,
    SessionId,
    ToolCall,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import (
    MODEL_ENTRY_GROUP,
    ModelRegistry,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _request(text: str = "hello") -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    user_turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text=text,
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=user_turn, role=role, prompt=f"user: {text}")


class TestProvider:
    manifest = ModelManifest(
        provider_id="test",
        model="test-1",
        capabilities=("chat", "tools", "vision"),
        context_window=4096,
        max_output=512,
        tools=True,
        vision=True,
        usage=False,
        tokenizer=None,
    )

    async def complete(self, request: ChatRequest) -> ResponderReply:
        return ResponderReply(text="test: " + request.user_turn.text)

    def stream(self, request: ChatRequest) -> Any:
        async def gen() -> Any:
            reply = await self.complete(request)
            yield reply

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


@dataclass
class FakePoint:
    name: str
    group: str
    loaded: Any

    def load(self) -> Any:
        return self.loaded


def test_model_manifest_profile_and_binding_metadata() -> None:
    manifest = ModelManifest(
        provider_id="local",
        model="vision-1",
        capabilities=("chat", "tools", "vision"),
        context_window=8192,
        max_output=1024,
        tools=True,
        vision=True,
        usage=True,
        tokenizer="whitespace",
    )
    assert manifest.key == "local/vision-1"
    profile = manifest.profile
    assert isinstance(profile, ModelProfile)
    assert profile.provider == "local"
    assert profile.context_window == 8192
    binding = ModelBinding.from_manifest(manifest, params={"temperature": 0.2})
    assert binding.provider == "local"
    assert binding.model == "vision-1"
    assert binding.profile == profile
    with pytest.raises(ValueError):
        ModelBinding(provider="other", model="vision-1", profile=profile)
    with pytest.raises(ValueError):
        ModelManifest(provider_id="local", model="x", context_window=100, max_output=200)


def test_model_registry_builtin_and_discovery() -> None:
    source = TestProvider()
    registry = ModelRegistry(
        [FakePoint(name="remote", group=MODEL_ENTRY_GROUP, loaded=source)],
        builtins=[EchoModelProvider()],
    )
    assert [model.key for model in registry.models] == ["echo/echo-1", "test/test-1"]
    assert registry.get("echo").manifest.model == "echo-1"
    assert registry.get("echo", "echo-1").provider is not None
    assert registry.get("echo/echo-1").manifest.provider_id == "echo"
    assert registry.provider("test", "test-1") is source
    assert "test/test-1" in registry
    assert len(registry) == 2
    assert registry.rejected == ()


def test_model_registry_contract_gate_and_duplicates() -> None:
    future = ModelManifest(
        provider_id="future",
        model="f1",
        requires_contract=">=2,<3",
    )
    registry = ModelRegistry(
        [
            FakePoint(name="future", group=MODEL_ENTRY_GROUP, loaded=future),
            FakePoint(name="ignored", group="other", loaded=TestProvider()),
            FakePoint(name="dup", group=MODEL_ENTRY_GROUP, loaded=TestProvider()),
        ],
        builtins=[EchoModelProvider(), TestProvider()],
    )
    assert [model.key for model in registry.models] == ["echo/echo-1", "test/test-1"]
    reasons = {item.name: item.reason for item in registry.rejected}
    assert "requires contract" in reasons["future"]
    assert reasons["dup"] == "duplicate model"
    with pytest.raises(LookupError):
        registry.get("missing")


async def test_echo_model_provider() -> None:
    provider = EchoModelProvider()
    reply = await provider.complete(_request("hello"))
    assert reply.text == "echo: hello"
    assert reply.usage is not None
    assert reply.usage.prompt_tokens == 1
    assert reply.usage.completion_tokens == 2
    assert reply.usage.total_tokens == 3
    assert (await provider.respond(_request("hello"))).text == "echo: hello"
    chunks = [chunk async for chunk in provider.stream(_request("hello"))]
    assert len(chunks) == 1
    assert chunks[0].text == "echo: hello"
    assert provider.count_tokens("a b c") == 3
    assert provider.manifest.tools is False
    assert provider.manifest.vision is False
    assert provider.manifest.usage is True
    assert provider.manifest.tokenizer == "whitespace"


def test_tool_call_dto_reused() -> None:
    call = ToolCall(id="c1", name="echo", arguments={"text": "x"})
    assert call.call_id == "c1"
