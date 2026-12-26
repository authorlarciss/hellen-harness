"""tau/beta: opt-in ToolDescriptionGenerator tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.beta.public.models import ModelRegistry
from hellen_harness.beta.public.tool_description import (
    ToolDescriptionGenerator,
    redact_tool_arguments,
)
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    DescriptionSource,
    EchoTool,
    ModelManifest,
    ResponderReply,
    Session,
    SessionId,
    StreamChunk,
    TokenUsage,
    ToolCall,
    ToolResult,
    ToolRisk,
    ToolSpec,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class DescriptionProvider:
    manifest = ModelManifest(
        provider_id="desc",
        model="desc-1",
        capabilities=("chat", "usage"),
        context_window=4096,
        max_output=128,
        tools=False,
        usage=True,
    )

    def __init__(self, text: str = "generated caption", *, usage: TokenUsage | None = None) -> None:
        self.text = text
        self.usage = usage
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return ResponderReply(text=self.text, usage=self.usage)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, usage=reply.usage)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


class FailingDescriptionProvider(DescriptionProvider):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.calls += 1
        self.requests.append(request)
        raise RuntimeError("description provider boom")


class SlowDescriptionProvider(DescriptionProvider):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.calls += 1
        self.requests.append(request)
        await asyncio.sleep(0.1)
        return ResponderReply(text="late")


class ToolCallProvider:
    manifest = ModelManifest(
        provider_id="main",
        model="main-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
        usage=True,
    )

    def __init__(self, replies: list[ResponderReply]) -> None:
        self.replies = list(replies)

    async def complete(self, request: ChatRequest) -> ResponderReply:
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


class RecordingTool:
    def __init__(self) -> None:
        self.manifest = ToolSpec(
            name="record",
            description="Record values",
            risk=ToolRisk.READ,
        )
        self.arguments: list[dict[str, Any]] = []

    async def call(self, arguments: dict[str, Any], context: Any) -> ToolResult:
        self.arguments.append(dict(arguments))
        return ToolResult(ok=True, output="ok")


def _request() -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="hello",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt="hello")


def test_redact_tool_arguments_removes_secrets_blob_base64() -> None:
    redacted = redact_tool_arguments(
        {
            "path": "notes.txt",
            "api_key": "super-secret-key",
            "token": "abc",
            "blob_ref": "blob://" + "a" * 64,
            "image": "data:image/png;base64,AAAA" + "A" * 100,
            "base64": "A" * 100,
            "raw": b"binary-bytes",
            "long": "x" * 400,
            "nested": {"password": "pw", "ok": 1},
        }
    )
    assert redacted["path"] == "notes.txt"
    assert redacted["image"] == "<redacted>"
    assert redacted["raw"] == "<bytes:12>"
    assert len(redacted["long"]) < 400
    assert redacted["nested"]["ok"] == 1
    assert "api_key" not in redacted
    assert "blob_ref" not in redacted
    assert "base64" not in redacted
    assert "password" not in redacted["nested"]
    assert "super-secret-key" not in str(redacted)
    assert "blob://" not in str(redacted)
    assert "base64" not in str(redacted["image"])


async def test_generator_prompt_redaction_truncation_and_cache() -> None:
    provider = DescriptionProvider(
        text="a very long generated description that exceeds the limit",
        usage=TokenUsage(prompt_tokens=3, completion_tokens=4, total_tokens=7),
    )
    generator = ToolDescriptionGenerator(provider, max_chars=20, timeout=1)
    call = ToolCall(
        id="c1",
        name="workspace.write",
        arguments={
            "path": "notes.txt",
            "api_key": "hidden-secret",
            "init": "blob://" + "b" * 64,
            "image": "data:image/png;base64," + "A" * 100,
            "long": "z" * 400,
        },
    )
    spec = ToolSpec(name="workspace.write", description="Write a workspace file")
    description = await generator.generate(call, spec)
    assert description is not None
    assert len(description) <= 20
    assert generator.cache_size == 1
    assert generator.usage_total == TokenUsage(prompt_tokens=3, completion_tokens=4, total_tokens=7)
    assert generator.audit[-1].ok and generator.audit[-1].source is DescriptionSource.GENERATOR
    assert generator.audit[-1].usage is not None

    prompt = provider.requests[0].prompt
    assert "workspace.write" in prompt
    assert "Write a workspace file" in prompt
    assert "notes.txt" in prompt
    assert "20" in prompt
    assert "hidden-secret" not in prompt
    assert "blob://" not in prompt
    assert "data:image" not in prompt
    assert "A" * 50 not in prompt
    assert "z" * 200 not in prompt

    cached_call = ToolCall(id="c2", name="workspace.write", arguments=dict(call.arguments))
    cached = await generator.describe(cached_call, spec)
    assert cached == description
    assert len(provider.requests) == 1
    assert generator.audit[-1].cached is True

    other = ToolCall(id="c3", name="workspace.write", arguments={"path": "other.txt"})
    await generator.generate(other, spec)
    assert len(provider.requests) == 2


async def test_generator_via_model_registry_and_sinks() -> None:
    provider = DescriptionProvider(
        text="registry caption",
        usage=TokenUsage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
    )
    registry = ModelRegistry(builtins=[provider])
    audits: list[Any] = []
    usages: list[TokenUsage] = []
    generator = ToolDescriptionGenerator(
        registry,
        model="desc/desc-1",
        max_chars=40,
        timeout=1,
        audit_sink=audits.append,
        usage_sink=usages.append,
    )
    call = ToolCall(id="c1", name="echo", arguments={"text": "hi"})
    description = await generator.generate(call, EchoTool().manifest.specs[0])
    assert description == "registry caption"
    assert len(audits) == 1 and audits[0].tool_name == "echo"
    assert len(usages) == 1 and usages[0].total_tokens == 3


async def test_tool_loop_generator_only_when_agent_description_missing() -> None:
    desc_provider = DescriptionProvider(
        text="LLM caption",
        usage=TokenUsage(prompt_tokens=2, completion_tokens=3, total_tokens=5),
    )
    generator = ToolDescriptionGenerator(desc_provider, max_chars=60, timeout=1)
    main_provider = ToolCallProvider(
        [
            ResponderReply(
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="echo",
                        arguments={"text": "hi"},
                        description="agent supplied",
                    ),
                )
            ),
            ResponderReply(
                tool_calls=(ToolCall(id="c2", name="echo", arguments={"text": "auto"}),)
            ),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        main_provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
        description_generator=generator,
    )
    result = await loop.run(_request())
    assert result.text == "done"
    agent_step, generated_step = result.steps
    assert agent_step.description == "agent supplied"
    assert agent_step.description_source is DescriptionSource.AGENT
    assert generated_step.description == "LLM caption"
    assert generated_step.description_source is DescriptionSource.GENERATOR
    assert len(desc_provider.requests) == 1
    assert result.usage is not None and result.usage.total_tokens == 5
    assert generator.usage_total is not None and generator.usage_total.total_tokens == 5


async def test_generator_failure_and_timeout_never_fail_tool_call() -> None:
    tool = RecordingTool()
    failing = FailingDescriptionProvider()
    generator = ToolDescriptionGenerator(failing, timeout=1)
    main_provider = ToolCallProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="record", arguments={"v": 1}),)),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        main_provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        description_generator=generator,
    )
    result = await loop.run(_request())
    assert result.text == "done"
    assert tool.arguments == [{"v": 1}]
    assert result.steps[0].description == "Record values"
    assert result.steps[0].description_source is DescriptionSource.TOOL
    assert failing.calls == 1
    assert generator.audit[-1].ok is False

    slow = SlowDescriptionProvider()
    slow_generator = ToolDescriptionGenerator(slow, timeout=0.01)
    slow_provider = ToolCallProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="record", arguments={"v": 2}),)),
            ResponderReply(text="done"),
        ]
    )
    slow_loop = ToolLoop(
        slow_provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        description_generator=slow_generator,
    )
    slow_result = await slow_loop.run(_request())
    assert slow_result.text == "done"
    assert tool.arguments[-1] == {"v": 2}
    assert slow_result.steps[0].description_source is DescriptionSource.TOOL
    assert slow.calls == 1
    assert slow_generator.audit[-1].ok is False
    assert "Timeout" in (slow_generator.audit[-1].error or "")


async def test_stream_tool_loop_generator_usage_and_source() -> None:
    desc_provider = DescriptionProvider(
        text="stream caption",
        usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    generator = ToolDescriptionGenerator(desc_provider, max_chars=60, timeout=1)
    main_provider = ToolCallProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "hi"}),)),
            ResponderReply(text="stream done"),
        ]
    )
    loop = ToolLoop(
        main_provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
        description_generator=generator,
    )
    result = await loop.run_stream(_request())
    assert result.text == "stream done"
    assert result.steps[0].description == "stream caption"
    assert result.steps[0].description_source is DescriptionSource.GENERATOR
    assert result.usage is not None and result.usage.total_tokens == 2
