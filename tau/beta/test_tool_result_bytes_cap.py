"""tau/beta: ToolSpec.max_result_bytes cap on model-facing ToolLoop copies."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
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
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class CappedTool:
    def __init__(
        self,
        name: str = "capped_tool",
        *,
        max_result_bytes: int | None = 128,
        output: Any = None,
    ) -> None:
        self.manifest = ToolSpec(
            name=name,
            description="tool with output bytes cap",
            input_schema={"type": "object"},
            risk=ToolRisk.READ,
            max_result_bytes=max_result_bytes,
        )
        self.output = output if output is not None else {"payload": "x" * 5000}
        self.calls = 0

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        self.calls += 1
        return ToolResult(call_id="c1", name=self.manifest.name, ok=True, output=self.output)


class Provider:
    manifest = ModelManifest(
        provider_id="main",
        model="main-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, tool_name: str = "capped_tool") -> None:
        self.replies = [
            ResponderReply(tool_calls=(ToolCall(id="c1", name=tool_name, arguments={}),)),
            ResponderReply(text="done"),
        ]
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


def _encoded_bytes(output: Any) -> int:
    return len(json.dumps(output, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))


async def test_bytes_only_cap_truncates_model_copy_and_preserves_full_step() -> None:
    tool = CappedTool(max_result_bytes=160)
    provider = Provider()
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=None,
    )
    result = await loop.run(_request())
    assert result.text == "done"
    assert result.steps[0].tool_result.output == tool.output
    assert len(result.steps[0].tool_result.output["payload"]) == 5000
    copy = provider.requests[1].tool_results[0]
    assert copy.output["truncated"] is True
    assert copy.output["original_bytes"] > 160
    assert "preview" in copy.output
    assert _encoded_bytes(copy.output) <= 160
    # No byte cap configured -> original_chars token wrapper behavior unchanged
    assert "spill_ref" not in copy.output

    # Short output under bytes cap is untouched.
    short_provider = Provider()
    short_tool = CappedTool(max_result_bytes=160, output={"short": "ok"})
    short_loop = ToolLoop(
        short_provider,
        ToolDispatcher(ToolRegistry(builtins=[short_tool])),
        max_result_tokens=None,
    )
    await short_loop.run(_request())
    short_copy = short_provider.requests[1].tool_results[0]
    assert short_copy.output == {"short": "ok"}


async def test_bytes_only_cap_stream_calls_spill_once_and_preserves_step() -> None:
    received: list[ToolResult] = []

    def sink(result: ToolResult) -> str:
        received.append(result)
        return "blob://bytes-spill"

    tool = CappedTool(max_result_bytes=180)
    provider = Provider()
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=None,
        spill_sink=sink,
    )
    result = await loop.run_stream(_request())
    assert result.text == "done"
    assert result.steps[0].tool_result.output == tool.output
    assert len(received) == 1
    assert received[0].output == tool.output
    copy = provider.requests[1].tool_results[0]
    assert copy.output["truncated"] is True
    assert "original_bytes" in copy.output
    assert copy.output["spill_ref"] == "blob://bytes-spill"
    assert copy.output["spill"] == "blob://bytes-spill"
    assert _encoded_bytes(copy.output) <= 180


async def test_both_token_and_bytes_caps_both_constraints_and_spill_ref() -> None:
    received: list[ToolResult] = []

    async def sink(result: ToolResult) -> dict[str, Any]:
        received.append(result)
        return {"ref": "artifact://both"}

    tool = CappedTool(max_result_bytes=240)
    provider = Provider()
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        max_result_tokens=120,
        spill_sink=sink,
    )
    result = await loop.run(_request())
    assert result.steps[0].tool_result.output == tool.output
    copy = provider.requests[1].tool_results[0]
    assert copy.output["truncated"] is True
    assert "original_bytes" in copy.output
    assert "original_chars" in copy.output
    assert copy.output["spill_ref"] == {"ref": "artifact://both"}
    assert _encoded_bytes(copy.output) <= 240
    encoded = json.dumps(copy.output, ensure_ascii=False, sort_keys=True, default=str)
    # Wrapper itself stays within token cap too.
    assert (len(encoded) + 3) // 4 <= 120
    assert len(received) == 1
    assert received[0].output == tool.output

    # Bytes cap tighter than token cap: both wrappers satisfy byte cap.
    tight_tool = CappedTool(max_result_bytes=140)
    tight_provider = Provider()
    tight_loop = ToolLoop(
        tight_provider,
        ToolDispatcher(ToolRegistry(builtins=[tight_tool])),
        max_result_tokens=200,
    )
    await tight_loop.run(_request())
    tight_copy = tight_provider.requests[1].tool_results[0]
    assert tight_copy.output["truncated"] is True
    assert tight_copy.output["original_bytes"] > 140
    assert _encoded_bytes(tight_copy.output) <= 140
    assert "original_chars" in tight_copy.output


async def test_bytes_cap_short_output_sink_not_called_and_token_only_unchanged() -> None:
    calls: list[ToolResult] = []

    def sink(result: ToolResult) -> str:
        calls.append(result)
        return "blob://unused"

    provider = Provider("short_tool")
    short_tool = CappedTool(
        name="short_tool",
        max_result_bytes=500,
        output={"short": "ok"},
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[short_tool])),
        max_result_tokens=500,
        spill_sink=sink,
    )
    await loop.run(_request())
    assert calls == []
    assert provider.requests[1].tool_results[0].output == {"short": "ok"}

    # Token-only cap still yields original_chars wrapper and no original_bytes.
    token_tool = CappedTool(max_result_bytes=None)
    token_provider = Provider()
    token_loop = ToolLoop(
        token_provider,
        ToolDispatcher(ToolRegistry(builtins=[token_tool])),
        max_result_tokens=80,
    )
    await token_loop.run(_request())
    token_copy = token_provider.requests[1].tool_results[0]
    assert token_copy.output["truncated"] is True
    assert "original_chars" in token_copy.output
    assert "original_bytes" not in token_copy.output
    assert (len(json.dumps(token_copy.output)) + 3) // 4 <= 80
