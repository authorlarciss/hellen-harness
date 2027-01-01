"""tau/beta: ToolLoop context_metadata merge, precedence and no-mutation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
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
from hellen_harness.psi.contracts.beta import ToolLoop, ToolRegistry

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
    return ChatRequest(
        session=session,
        user_turn=user_turn,
        role=role,
        prompt=f"user: {text}",
    )


class CaptureTool:
    manifest = ToolSpec(
        name="capture",
        description="Capture ToolContext metadata",
        input_schema={"type": "object"},
        risk=ToolRisk.READ,
    )

    def __init__(self) -> None:
        self.contexts: list[ToolContext] = []

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments
        self.contexts.append(context)
        return ToolResult(ok=True, output="captured")


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="scripted-metadata",
        model="scripted-metadata-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
        usage=False,
    )

    def __init__(self, replies: list[ResponderReply]) -> None:
        self._replies = list(replies)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if not self._replies:
            raise AssertionError("scripted provider ran out of replies")
        return self._replies.pop(0)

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


def _call_reply() -> ResponderReply:
    return ResponderReply(
        text="",
        tool_calls=(ToolCall(id="c1", name="capture", arguments={}),),
    )


async def test_tool_loop_context_metadata_merges_with_per_request_override() -> None:
    base = {"from_base": "base", "shared": "base", "keep": 1}
    base_snapshot = dict(base)
    caller_metadata = {"shared": "request", "request_only": 42}
    caller_snapshot = dict(caller_metadata)
    tool = CaptureTool()
    provider = ScriptedProvider([_call_reply(), ResponderReply(text="done")])
    loop = ToolLoop(
        provider,
        ToolRegistry(builtins=[tool]),
        context_metadata=base,
    )

    # Property exposes a copy; mutating it does not affect the loop.
    exposed = loop.context_metadata
    assert exposed == base
    if isinstance(exposed, dict):
        exposed["mutated"] = True
    assert loop.context_metadata == base
    assert loop.context_metadata is not exposed

    request_context = ToolContext(scopes=frozenset(), metadata=caller_metadata)
    result = await loop.run(_request(), request_context)
    assert result.text == "done"
    assert len(tool.contexts) == 1
    seen = tool.contexts[0]
    assert seen.metadata == {
        "from_base": "base",
        "shared": "request",
        "keep": 1,
        "request_only": 42,
    }
    # Input context, caller metadata dict, base mapping and property are untouched.
    assert request_context.metadata == caller_snapshot
    assert caller_metadata == caller_snapshot
    assert base == base_snapshot
    assert loop.context_metadata == base_snapshot
    assert seen.metadata is not request_context.metadata
    assert seen is not request_context


async def test_tool_loop_context_metadata_no_profile_early_path_merges_and_no_mutation() -> None:
    tool = CaptureTool()
    loop = ToolLoop(
        ScriptedProvider([_call_reply(), ResponderReply(text="ok")]),
        ToolRegistry(builtins=[tool]),
        context_metadata={
            "engine": object(),
            "shared": "base",
        },
    )
    request = _request()
    assert request.user_turn is not None
    context = ToolContext(
        scopes=frozenset(),
        turn_id=request.user_turn.id,
        metadata={"shared": "request"},
    )
    original_metadata = context.metadata
    merged_context = loop._context_for_request(request, context)  # noqa: SLF001
    assert merged_context is not context
    assert merged_context.turn_id == request.user_turn.id
    assert merged_context.metadata["shared"] == "request"
    assert "engine" in merged_context.metadata
    assert context.metadata == {"shared": "request"}
    assert context.metadata is original_metadata
    assert original_metadata == {"shared": "request"}


async def test_tool_loop_context_metadata_stream_path_and_none_base() -> None:
    tool = CaptureTool()
    loop = ToolLoop(
        ScriptedProvider([_call_reply(), ResponderReply(text="streamed")]),
        ToolRegistry(builtins=[tool]),
        context_metadata={"stream_base": True},
    )
    result = await loop.run_stream(
        _request(),
        ToolContext(scopes=frozenset(), metadata={"per_request": "yes"}),
    )
    assert result.text == "streamed"
    assert len(tool.contexts) == 1
    assert tool.contexts[0].metadata == {"stream_base": True, "per_request": "yes"}

    # Without base metadata, per-request metadata is preserved unchanged.
    tool2 = CaptureTool()
    loop2 = ToolLoop(
        ScriptedProvider([_call_reply(), ResponderReply(text="ok")]),
        ToolRegistry(builtins=[tool2]),
    )
    assert loop2.context_metadata == {}
    ctx = ToolContext(scopes=frozenset(), metadata={"only_request": 1})
    result2 = await loop2.run(_request(), ctx)
    assert result2.text == "ok"
    assert tool2.contexts[0].metadata == {"only_request": 1}
    assert ctx.metadata == {"only_request": 1}


def test_tool_loop_context_metadata_validation_and_input_copy() -> None:
    tool = ToolRegistry(builtins=[CaptureTool()])
    loop = ToolLoop(
        ScriptedProvider([]),
        tool,
        context_metadata={"k": 1},
    )
    assert loop.context_metadata == {"k": 1}
    with pytest.raises(ValueError, match="context_metadata must be a mapping"):
        ToolLoop(
            ScriptedProvider([]),
            tool,
            context_metadata=[("k", 1)],  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="non-empty strings"):
        ToolLoop(
            ScriptedProvider([]),
            tool,
            context_metadata={"": 1},
        )
    # Input mapping is copied at construction time.
    source = {"k": "initial"}
    copied = ToolLoop(ScriptedProvider([]), tool, context_metadata=source)
    source["k"] = "mutated"
    source["new"] = "value"
    assert copied.context_metadata == {"k": "initial"}
