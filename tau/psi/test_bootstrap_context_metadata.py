"""tau/psi: build_runtime injects archive engine/storage into ToolLoop metadata."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_agora.psi.contracts.delta import StorageAdapter
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.psi.bootstrap import build_runtime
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
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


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


class CaptureArchiveContextTool:
    manifest = ToolSpec(
        name="capture_bootstrap_context",
        description="Capture context metadata injected by bootstrap",
        input_schema={"type": "object"},
        risk=ToolRisk.READ,
    )

    def __init__(self) -> None:
        self.contexts: list[ToolContext] = []

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments
        self.contexts.append(context)
        return ToolResult(ok=True, output={"seen_engine": "archive_engine" in context.metadata})


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="bootstrap-metadata",
        model="bootstrap-metadata-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self) -> None:
        self.replies = [
            ResponderReply(
                tool_calls=(ToolCall(id="c1", name="capture_bootstrap_context", arguments={}),),
            ),
            ResponderReply(text="done"),
        ]

    async def complete(self, request: ChatRequest) -> ResponderReply:
        del request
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


async def test_build_runtime_passes_archive_engine_and_storage_metadata(
    tmp_path: Path,
) -> None:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        tool_registry=ToolRegistry(builtins=[EchoTool()]),
    )
    assert runtime.tool_loop is not None
    metadata = runtime.tool_loop.context_metadata
    assert "archive_engine" in metadata
    assert "archive_storage" in metadata
    engine = metadata["archive_engine"]
    assert isinstance(engine, ArchiveEngine)
    assert metadata["archive_storage"] is engine.storage
    # Property returns a copy; mutating it must not alter the loop.
    if isinstance(metadata, dict):
        metadata["archive_engine"] = None
    assert runtime.tool_loop.context_metadata["archive_engine"] is engine


async def test_build_runtime_uses_explicit_archive_engine_in_metadata(
    tmp_path: Path,
) -> None:
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(StorageResolver().make_memory_storage()),
    )
    runtime = await build_runtime(
        tmp_path / "ledger-explicit",
        tmp_path / "model-explicit",
        archive_engine=engine,
        tool_registry=ToolRegistry(builtins=[EchoTool()]),
    )
    assert runtime.tool_loop is not None
    metadata = runtime.tool_loop.context_metadata
    assert metadata["archive_engine"] is engine
    assert metadata["archive_storage"] is engine.storage


async def test_build_runtime_tool_loop_receives_archive_engine_via_tool_context(
    tmp_path: Path,
) -> None:
    tool = CaptureArchiveContextTool()
    provider = ScriptedProvider()
    runtime = await build_runtime(
        tmp_path / "ledger-loop",
        tmp_path / "model-loop",
        model_provider=provider,
        tool_registry=ToolRegistry(builtins=[tool]),
    )
    assert runtime.tool_loop is not None
    result = await runtime.tool_loop.run(
        _request(),
        ToolContext(
            scopes=frozenset({"archive.read"}),
            metadata={"participant_id": "p1"},
        ),
    )
    assert result.text == "done"
    assert len(tool.contexts) == 1
    seen = tool.contexts[0].metadata
    assert isinstance(seen["archive_engine"], ArchiveEngine)
    assert seen["archive_storage"] is seen["archive_engine"].storage
    assert seen["participant_id"] == "p1"
