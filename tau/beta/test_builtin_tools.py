"""tau/beta: production builtin archive/workspace tools."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.beta.public.builtin_tools import ArchiveTool, WorkspaceTool
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ChatRequest,
    ModelManifest,
    PolicyDeniedError,
    ResponderReply,
    Session,
    SessionId,
    ToolCall,
    ToolContext,
    ToolPolicyDecision,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _archive_engine() -> ArchiveEngine:
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    return ArchiveEngine(registry, StorageAdapter(StorageResolver().make_memory_storage()))


async def _session_engine() -> tuple[ArchiveEngine, Session]:
    engine = _archive_engine()
    store = ArchiveSessionStore(engine, clock=lambda: NOW)
    await store.ensure_schema()
    session = Session(
        id=SessionId("s-archive"),
        role="role-dev",
        cwd="/work",
        project="book",
        created_at=NOW,
    )
    await store.create_session(session)
    return engine, session


class AllowGate:
    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        return True


class DenyPolicy:
    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        return ToolPolicyDecision(allowed=False, reason="denied")


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="scripted",
        model="scripted-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, replies: list[ResponderReply]) -> None:
        self._replies = list(replies)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return self._replies.pop(0)

    def stream(self, request: ChatRequest) -> Any:
        async def gen() -> Any:
            yield await self.complete(request)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


def _request() -> ChatRequest:
    from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
    from hellen_axis.psi.contracts.alpha import Entity, EntityId

    from hellen_harness.psi.contracts.alpha import Turn, TurnAuthor, TurnId

    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="use tools",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt="use tools")


async def test_archive_tool_get_list_search_and_scopes() -> None:
    engine, session = await _session_engine()
    registry = ToolRegistry(builtins=[ArchiveTool(engine)])
    dispatcher = ToolDispatcher(registry)
    ctx = ToolContext(scopes=frozenset({"archive.read"}))

    got = await dispatcher.execute(
        ToolCall(id="a1", name="archive", arguments={"op": "get", "id": str(session.id)}),
        ctx,
    )
    assert got.ok is True
    assert isinstance(got.output, dict)
    assert got.output["id"] == str(session.id)
    assert got.output["kind"] == "hellen.session.session"

    listed = await dispatcher.execute(
        ToolCall(
            id="a2",
            name="archive",
            arguments={"op": "list", "kind": "hellen.session.session"},
        ),
        ctx,
    )
    assert listed.ok is True
    assert listed.output["count"] == 1
    assert listed.output["ids"] == [str(session.id)]

    searched = await dispatcher.execute(
        ToolCall(
            id="a3",
            name="archive",
            arguments={
                "op": "search",
                "kind": "hellen.session.session",
                "axis": "hellen.session.session_role",
                "value": "role-dev",
            },
        ),
        ctx,
    )
    assert searched.ok is True
    assert searched.output["ids"] == [str(session.id)]

    # engine can also be passed through ToolContext metadata/constructor.
    meta_tool = ToolDispatcher(ToolRegistry(builtins=[ArchiveTool()]))
    meta = await meta_tool.execute(
        ToolCall(id="a4", name="archive", arguments={"op": "list"}),
        ToolContext(scopes=frozenset({"archive.read"}), metadata={"archive_engine": engine}),
    )
    assert meta.ok is True and meta.output["count"] == 1

    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(id="a5", name="archive", arguments={"op": "list"}),
            ToolContext(scopes=frozenset()),
        )


async def test_archive_tool_in_tool_loop() -> None:
    engine, session = await _session_engine()
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="archive",
                        arguments={"op": "search", "kind": "hellen.session.session"},
                    ),
                ),
            ),
            ResponderReply(text="archive loaded"),
        ]
    )
    loop = ToolLoop(provider, ToolDispatcher(ToolRegistry(builtins=[ArchiveTool(engine)])))
    result = await loop.run(
        _request(),
        ToolContext(scopes=frozenset({"archive.read"})),
    )
    assert result.text == "archive loaded"
    assert result.steps[0].tool_result.output["ids"] == [str(session.id)]


async def test_workspace_tool_dispatch_read_write_approval(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "hello.txt").write_text("hello", encoding="utf-8")
    registry = ToolRegistry(builtins=[WorkspaceTool(root=root)])
    dispatcher = ToolDispatcher(registry, approval_gate=AllowGate())
    scopes = frozenset({"workspace.read", "workspace.write"})

    read = await dispatcher.execute(
        ToolCall(id="w1", name="workspace.read", arguments={"path": "hello.txt"}),
        ToolContext(scopes=frozenset({"workspace.read"})),
    )
    assert read.ok is True
    assert read.output == "hello"

    written = await dispatcher.execute(
        ToolCall(
            id="w2",
            name="workspace.write",
            arguments={"path": "nested/out.txt", "content": "written"},
        ),
        ToolContext(scopes=frozenset({"workspace.write"})),
    )
    assert written.ok is True
    assert (root / "nested" / "out.txt").read_text(encoding="utf-8") == "written"

    no_approval = ToolDispatcher(registry)
    with pytest.raises(ApprovalRequiredError):
        await no_approval.execute(
            ToolCall(
                id="w3",
                name="workspace.write",
                arguments={"path": "no.txt", "content": "no"},
            ),
            ToolContext(scopes=frozenset({"workspace.write"})),
        )
    assert not (root / "no.txt").exists()

    with pytest.raises(PolicyDeniedError):
        await no_approval.execute(
            ToolCall(id="w4", name="workspace.read", arguments={"path": "hello.txt"}),
            ToolContext(scopes=frozenset({"workspace.write"})),
        )

    denied = ToolDispatcher(registry, policy=DenyPolicy())
    with pytest.raises(PolicyDeniedError):
        await denied.execute(
            ToolCall(id="w5", name="workspace.read", arguments={"path": "hello.txt"}),
            ToolContext(scopes=frozenset({"workspace.read"})),
        )

    escaped = await dispatcher.execute(
        ToolCall(
            id="w6",
            name="workspace.write",
            arguments={"path": "../escape.txt", "content": "nope"},
        ),
        ToolContext(scopes=scopes),
    )
    assert escaped.ok is False
    assert "escapes workspace root" in (escaped.error or "")
    assert not (tmp_path / "escape.txt").exists()


async def test_workspace_tool_context_cwd_and_tool_loop(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "input.txt").write_text("from-cwd", encoding="utf-8")
    registry = ToolRegistry(builtins=[WorkspaceTool()])
    dispatcher = ToolDispatcher(registry, approval_gate=AllowGate())
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(id="c1", name="workspace.read", arguments={"path": "input.txt"}),
                ),
            ),
            ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="c2",
                        name="workspace.write",
                        arguments={"path": "out.txt", "content": "looped"},
                    ),
                ),
            ),
            ResponderReply(text="workspace done"),
        ]
    )
    loop = ToolLoop(provider, dispatcher)
    result = await loop.run(
        _request(),
        ToolContext(
            cwd=str(root),
            scopes=frozenset({"workspace.read", "workspace.write"}),
        ),
    )
    assert result.text == "workspace done"
    assert result.steps[0].tool_result.output == "from-cwd"
    assert (root / "out.txt").read_text(encoding="utf-8") == "looped"
