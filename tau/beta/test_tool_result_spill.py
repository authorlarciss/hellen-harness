"""tau/beta: spill_ref/artifact for truncated ToolLoop results."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.beta.public.tool_loop import ToolSpillRef, ToolSpillSink
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    EchoTool,
    ModelManifest,
    ResponderReply,
    Session,
    SessionId,
    StreamChunk,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolRisk,
    ToolSpec,
    ToolStep,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import (
    ToolDispatcher,
    ToolLoop,
    ToolRegistry,
)
from hellen_harness.psi.contracts.beta import (
    ToolSpillRef as ExportedToolSpillRef,
)
from hellen_harness.psi.contracts.beta import (
    ToolSpillSink as ExportedToolSpillSink,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class BigSuccessTool:
    manifest = ToolSpec(
        name="big_success",
        description="Returns a big successful result",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    def __init__(self) -> None:
        self.calls = 0
        self.full_output = {"payload": "x" * 5000, "small": "ok"}
        self.result = ToolResult(
            call_id="c1",
            name="big_success",
            ok=True,
            output=self.full_output,
        )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        self.calls += 1
        return self.result


class TokenProvider:
    manifest = ModelManifest(
        provider_id="main",
        model="main-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, replies: list[ResponderReply]) -> None:
        self.replies = list(replies)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(
                text=reply.text,
                usage=reply.usage,
                tool_calls=reply.tool_calls,
            )

        return gen()

    def count_tokens(self, text: str) -> int | None:
        del text
        return None


def _request() -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="run",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt="run")


def _replies(tool_name: str = "big_success") -> list[ResponderReply]:
    return [
        ResponderReply(tool_calls=(ToolCall(id="c1", name=tool_name, arguments={}),)),
        ResponderReply(text="done"),
    ]


def _estimator(text: str) -> int:
    return (len(text) + 3) // 4


def _assert_fits(copy: ToolResult, max_tokens: int) -> None:
    encoded = json.dumps(copy.output, ensure_ascii=False, sort_keys=True, default=str)
    json.loads(encoded)
    assert _estimator(encoded) <= max_tokens


async def test_spill_not_called_for_untruncated_output_and_no_sink_truncation() -> None:
    calls: list[Any] = []

    def sink(result: ToolResult) -> str:
        calls.append(result)
        return "blob://should-not-be-used"

    provider = TokenProvider(
        [
            ResponderReply(tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "hi"}),)),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
        max_result_tokens=400,
        spill_sink=sink,
    )
    result = await loop.run(_request())
    assert result.steps[0].tool_result.output == "echo: hi"
    assert provider.requests[1].tool_results[0].output == "echo: hi"
    assert calls == []

    # Without sink, truncated wrapper has no spill artifact fields.
    tool = BigSuccessTool()
    no_sink_provider = TokenProvider(_replies())
    no_sink_loop = ToolLoop(
        no_sink_provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=80,
    )
    no_sink_result = await no_sink_loop.run(_request())
    assert no_sink_result.steps[0].tool_result.output == tool.full_output
    truncated = no_sink_provider.requests[1].tool_results[0]
    assert truncated.output["truncated"] is True
    assert "preview" in truncated.output
    for key in ("spill_ref", "spill", "spill_error", "spill_failed"):
        assert key not in truncated.output
    _assert_fits(truncated, 80)

    # max_result_tokens=None also never calls sink.
    none_provider = TokenProvider(_replies())
    none_loop = ToolLoop(
        none_provider,
        ToolDispatcher(ToolRegistry(builtins=[BigSuccessTool()])),
        max_result_tokens=None,
        spill_sink=sink,
    )
    await none_loop.run(_request())
    assert calls == []
    assert none_provider.requests[1].tool_results[0].output["payload"] == "x" * 5000


async def test_spill_sink_sync_string_ref_full_step_preserved() -> None:
    received: list[ToolResult] = []

    def sink(result: ToolResult) -> str:
        received.append(result)
        return "blob://artifact-1"

    tool = BigSuccessTool()
    provider = TokenProvider(_replies())
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=100,
        spill_sink=sink,
    )
    result = await loop.run(_request())
    assert result.text == "done"
    assert tool.calls == 1
    assert len(received) == 1
    assert received[0].ok is True
    assert received[0].output == tool.full_output
    assert received[0].output["payload"] == "x" * 5000

    # Full ToolResult remains in the step; truncated copy only goes to model.
    step = result.steps[0]
    assert isinstance(step, ToolStep)
    assert step.tool_result.ok is True
    assert step.tool_result.output == tool.full_output
    assert step.tool_result.output["payload"] == "x" * 5000
    copy = provider.requests[1].tool_results[0]
    assert copy.output["truncated"] is True
    assert copy.output["spill_ref"] == "blob://artifact-1"
    assert copy.output["spill"] == "blob://artifact-1"
    assert "spill_error" not in copy.output
    assert "spill_failed" not in copy.output
    _assert_fits(copy, 100)


async def test_spill_sink_async_mapping_ref_in_stream() -> None:
    received: list[ToolResult] = []

    async def async_sink(result: ToolResult) -> dict[str, Any]:
        received.append(result)
        return {
            "ref": "artifact://stream-1",
            "sha256": "a" * 64,
            "media_type": "application/json",
        }

    tool = BigSuccessTool()
    provider = TokenProvider(_replies())
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=120,
        spill_provider=async_sink,
    )
    assert loop.spill_sink is async_sink
    assert loop.spill_provider is async_sink
    result = await loop.run_stream(_request())
    assert result.text == "done"
    assert len(received) == 1
    assert received[0].output == tool.full_output
    assert result.steps[0].tool_result.output == tool.full_output
    copy = provider.requests[1].tool_results[0]
    expected = {
        "ref": "artifact://stream-1",
        "sha256": "a" * 64,
        "media_type": "application/json",
    }
    assert copy.output["truncated"] is True
    assert copy.output["spill_ref"] == expected
    assert copy.output["spill"] == expected
    assert "spill_error" not in copy.output
    _assert_fits(copy, 120)


async def test_spill_sink_error_truncation_still_works_with_marker() -> None:
    class FailingSink:
        def __init__(self) -> None:
            self.calls = 0

        def spill(self, result: ToolResult) -> str:
            del result
            self.calls += 1
            raise RuntimeError("spill storage unavailable")

    sink = FailingSink()
    tool = BigSuccessTool()
    provider = TokenProvider(_replies())
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=90,
        spill_sink=sink,
    )
    result = await loop.run(_request())
    assert result.text == "done"
    assert sink.calls == 1
    assert result.steps[0].tool_result.output == tool.full_output
    copy = provider.requests[1].tool_results[0]
    assert copy.output["truncated"] is True
    assert "preview" in copy.output
    assert "spill_ref" not in copy.output
    assert "spill" not in copy.output
    assert copy.output["spill_failed"] is True
    assert "spill storage unavailable" in copy.output["spill_error"]
    _assert_fits(copy, 90)

    # Async exception / None result also degrades to marker without breaking.
    async def failing_async(result: ToolResult) -> str:
        del result
        raise OSError("async artifact store down")

    async_provider = TokenProvider(_replies())
    async_loop = ToolLoop(
        async_provider,
        ToolDispatcher(ToolRegistry(builtins=[BigSuccessTool()])),
        max_result_tokens=90,
        spill_sink=failing_async,
    )
    await async_loop.run_stream(_request())
    async_copy = async_provider.requests[1].tool_results[0]
    assert async_copy.output["truncated"] is True
    assert async_copy.output["spill_failed"] is True
    assert "async artifact store down" in async_copy.output["spill_error"]
    _assert_fits(async_copy, 90)

    async def none_sink(result: ToolResult) -> None:
        del result
        return None

    none_provider = TokenProvider(_replies())
    none_loop = ToolLoop(
        none_provider,
        ToolDispatcher(ToolRegistry(builtins=[BigSuccessTool()])),
        max_result_tokens=90,
        spill_sink=none_sink,
    )
    await none_loop.run(_request())
    none_copy = none_provider.requests[1].tool_results[0]
    assert none_copy.output["truncated"] is True
    assert none_copy.output["spill_failed"] is True
    assert "None" in none_copy.output["spill_error"]
    _assert_fits(none_copy, 90)


async def test_spill_sink_receives_full_output_variant_and_provider_export() -> None:
    outputs: list[Any] = []

    def output_sink(output: Any) -> str:
        outputs.append(output)
        return "artifact://output-only"

    provider = TokenProvider(_replies())
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[BigSuccessTool()])),
        max_result_tokens=100,
        spill_sink=output_sink,
    )
    await loop.run(_request())
    assert len(outputs) == 1
    assert outputs[0]["payload"] == "x" * 5000
    copy = provider.requests[1].tool_results[0]
    assert copy.output["spill_ref"] == "artifact://output-only"
    assert ExportedToolSpillRef is ToolSpillRef
    assert ExportedToolSpillSink is ToolSpillSink
    assert loop.spill_sink is output_sink
