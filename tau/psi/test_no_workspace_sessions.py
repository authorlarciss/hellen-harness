"""tau/psi: no-workspace sessions (cwd=None), approvals, archive persistence, tools."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.alpha import (
    ArchiveActor,
    ArchiveScope,
    ArchiveTypeManifest,
    CommandContext,
)
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import (
    CategoricalValue,
    Entity,
    EntityId,
    TextValue,
)
from hellen_storage.psi.contracts.alpha import IStorageEngine
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.beta.public.approval_gate import HarnessApprovalGate
from hellen_harness.beta.public.approvals import KIND_APPROVAL, ApprovalRepository
from hellen_harness.beta.public.archive_sessions import (
    ArchiveSessionStore,
)
from hellen_harness.beta.public.builtin_tools import ShellExecTool, WorkspaceTool
from hellen_harness.beta.public.context import assemble_prompt
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    AgentKind,
    AgentRecordData,
    Approval,
    ApprovalRequiredError,
    ApprovalStatus,
    ContextMode,
    PolicyDeniedError,
    PolicySpec,
    RoleSpec,
    Session,
    SessionId,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolResult,
    ToolRisk,
    ToolSpec,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _storage(backend: str, tmp_path: Path) -> IStorageEngine:
    if backend == "memory":
        return StorageResolver().make_memory_storage()
    return StorageResolver().make_json_storage(tmp_path / "storage")


def _engine(storage: IStorageEngine) -> ArchiveEngine:
    registry = ArchiveTypeRegistry(builtins=[_manifest()])
    return ArchiveEngine(registry, StorageAdapter(storage))


def _manifest() -> ArchiveTypeManifest:
    from hellen_harness.alpha.public.archive_type import manifest

    return manifest()


def _store(storage: IStorageEngine) -> tuple[ArchiveSessionStore, ArchiveEngine]:
    engine = _engine(storage)
    return ArchiveSessionStore(engine, clock=lambda: NOW), engine


def _session(
    session_id: str,
    *,
    cwd: str | None,
    created_at: datetime = NOW,
) -> Session:
    return Session(
        id=SessionId(session_id),
        role="role-dev",
        cwd=cwd,
        project="p",
        created_at=created_at,
    )


class _ApprovalDemoTool:
    manifest = ToolManifest(
        name="demo.approval",
        description="approval demo tool",
        version="1",
        tools=(
            ToolSpec(
                name="demo.approval",
                description="requires approval",
                input_schema={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                risk=ToolRisk.WRITE,
                requires_approval=True,
                scopes=("demo",),
            ),
        ),
    )

    async def call(self, call: ToolCall, context: ToolContext) -> ToolResult:
        del context
        return ToolResult(call_id=call.id, name=call.name, ok=True, output="ok")


def test_session_and_approval_cwd_none_validation() -> None:
    session = _session("s-1", cwd=None)
    assert session.cwd is None
    assert _session("s-2", cwd="/work").cwd == "/work"
    for bad_cwd in ("", "   ", 123):
        with pytest.raises(ValueError):
            Session(
                id=SessionId("s-bad"),
                role="role-dev",
                cwd=bad_cwd,  # type: ignore[arg-type]
                created_at=NOW,
            )

    approval = Approval(
        id="a-1",
        role="role-dev",
        actor=Actor.USER,
        cwd=None,
        project=None,
        context_mode=ContextMode.DYNAMIC,
        status=ApprovalStatus.PENDING,
        requested_at=NOW,
    )
    assert approval.cwd is None
    for bad_cwd in ("", "  ", 123):
        with pytest.raises(ValueError):
            Approval(
                id="a-bad",
                role="role-dev",
                actor=Actor.USER,
                cwd=bad_cwd,  # type: ignore[arg-type]
                project=None,
                context_mode=ContextMode.DYNAMIC,
                status=ApprovalStatus.PENDING,
                requested_at=NOW,
            )

    record = AgentRecordData(
        agent_id="agent-1",
        session_id=SessionId("s-1"),
        parent_session_id=SessionId("s-parent"),
        role_id="role-dev",
        kind=AgentKind.SUBAGENT,
        cwd=None,
    )
    assert record.cwd is None


async def test_runtime_no_cwd_session_send_history_and_regenerate(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo", persona="dev"))
    session = await runtime.create_session("role-dev")
    assert session.cwd is None
    assert session.role.endswith("role-dev")

    result = await runtime.send(session.id, "hello")
    assert result.user_turn.text == "hello"
    assert result.agent_turn.text == "echo: hello"
    turns = await runtime.history(session.id)
    assert [turn.text for turn in turns] == ["hello", "echo: hello"]

    regenerated = await runtime.regenerate(session.id, result.agent_turn.id)
    assert regenerated.agent_turn.text == "echo: hello"
    turns_after = await runtime.history(session.id)
    assert len(turns_after) >= 3

    explicit = await runtime.create_session("role-dev", cwd=None)
    assert explicit.cwd is None
    with pytest.raises(ValueError):
        await runtime.create_session("role-dev", cwd="")
    with pytest.raises(ValueError):
        await runtime.create_session("role-dev", cwd="   ")


async def test_no_cwd_role_approval_flow_and_mismatch(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    await runtime.put_policy(
        PolicySpec(
            id="approval",
            role="hellen://axis/entity/role-dev",
            actor=Actor.USER,
            requires_approval=True,
        )
    )
    with pytest.raises(ApprovalRequiredError) as required:
        await runtime.create_session("role-dev", project="p")
    approval_id = required.value.approval_id
    assert approval_id is not None
    pending = await runtime.approvals.get(approval_id)
    assert pending is not None
    assert pending.cwd is None
    assert pending.project == "p"
    await runtime.approve(approval_id)
    session = await runtime.create_session("role-dev", project="p", approval_id=approval_id)
    assert session.cwd is None
    consumed = await runtime.approvals.get(approval_id)
    assert consumed is not None and consumed.status is ApprovalStatus.CONSUMED
    sent = await runtime.send(session.id, "hello")
    assert sent.agent_turn.text == "echo: hello"

    # Approval requested for cwd=None does not authorize a workspace session.
    with pytest.raises(ApprovalRequiredError) as second:
        await runtime.create_session("role-dev", cwd=None, project="p")
    approval2 = second.value.approval_id
    assert approval2 is not None
    await runtime.approve(approval2)
    with pytest.raises(PolicyDeniedError):
        await runtime.create_session(
            "role-dev",
            cwd="/work",
            project="p",
            approval_id=approval2,
        )


async def test_approval_repository_cwd_none_payload_query_and_legacy_decode() -> None:
    storage = _storage("memory", Path("/tmp/noop"))
    approvals = ApprovalRepository(storage, clock=lambda: NOW)
    await approvals.ensure_schema()

    first = await approvals.request(
        role="role-dev",
        actor=Actor.USER,
        cwd=None,
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    second = await approvals.request(
        role="role-dev",
        actor=Actor.USER,
        cwd=None,
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    assert first.id == second.id
    assert first.cwd is None
    entity = await storage.get(EntityId(first.id))
    assert entity is not None
    assert "cwd" not in entity.facets

    work = await approvals.request(
        role="role-dev",
        actor=Actor.USER,
        cwd="/work",
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    assert work.id != first.id
    assert work.cwd == "/work"
    work_entity = await storage.get(EntityId(work.id))
    assert work_entity is not None
    assert work_entity.facets["cwd"] == (TextValue(value="/work"),)

    found_none = await approvals.find_pending(
        role="role-dev",
        actor=Actor.USER,
        cwd=None,
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    assert found_none is not None and found_none.id == first.id
    found_work = await approvals.find_pending(
        role="role-dev",
        actor=Actor.USER,
        cwd="/work",
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    assert found_work is not None and found_work.id == work.id

    approved = await approvals.approve(first.id)
    assert approved.cwd is None
    consumed = await approvals.consume(first.id)
    assert consumed.cwd is None
    with pytest.raises(ValueError):
        await approvals.request(
            role="role-dev",
            actor=Actor.USER,
            cwd="",
            project="p",
            context_mode=ContextMode.DYNAMIC,
        )
    with pytest.raises(ValueError):
        await approvals.find_pending(
            role="role-dev",
            actor=Actor.USER,
            cwd="   ",
            project="p",
            context_mode=ContextMode.DYNAMIC,
        )

    # Legacy approval entity missing cwd facet decodes as cwd=None.
    legacy = Entity(
        id=EntityId("legacy-approval"),
        kind=KIND_APPROVAL,
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={
            "role": (TextValue(value="role-dev"),),
            "actor": (CategoricalValue(value="user"),),
            "status": (CategoricalValue(value="pending"),),
            "context_mode": (CategoricalValue(value="dynamic"),),
            "requested_at": (TextValue(value=NOW.isoformat()),),
        },
        archive_id="legacy",
    )
    errors = await storage.upsert(legacy, expected_rev=None)
    assert errors == []
    decoded = await approvals.get("legacy-approval")
    assert decoded is not None
    assert decoded.cwd is None
    found_legacy = await approvals.find_pending(
        role="role-dev",
        actor=Actor.USER,
        cwd=None,
        project=None,
        context_mode=ContextMode.DYNAMIC,
    )
    assert found_legacy is not None and found_legacy.cwd is None


async def test_tool_approval_gate_with_cwd_none_and_workspace_shell_fail_closed() -> None:
    storage = _storage("memory", Path("/tmp/noop"))
    approvals = ApprovalRepository(storage, clock=lambda: NOW)
    await approvals.ensure_schema()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[_ApprovalDemoTool()]),
        approval_gate=HarnessApprovalGate(approvals),
    )
    context = ToolContext(
        actor=Actor.USER,
        scopes=frozenset({"demo"}),
        role="role-dev",
        cwd=None,
        project="p",
        context_mode=ContextMode.DYNAMIC,
    )
    call = ToolCall(id="d1", name="demo.approval", arguments={})
    with pytest.raises(ApprovalRequiredError) as required:
        await dispatcher.execute(call, context)
    approval_id = required.value.approval_id
    assert approval_id is not None
    pending = await approvals.get(approval_id)
    assert pending is not None and pending.cwd is None
    await approvals.approve(approval_id)
    result = await dispatcher.execute(
        call,
        ToolContext(
            actor=Actor.USER,
            scopes=frozenset({"demo"}),
            role="role-dev",
            cwd=None,
            project="p",
            context_mode=ContextMode.DYNAMIC,
            approval_id=approval_id,
        ),
    )
    assert result.ok is True and result.output == "ok"
    consumed = await approvals.get(approval_id)
    assert consumed is not None and consumed.status is ApprovalStatus.CONSUMED

    # ToolContext validates cwd None vs empty.
    assert ToolContext(cwd=None).cwd is None
    with pytest.raises(ValueError):
        ToolContext(cwd="")

    # Rootless workspace/shell tools fail closed when context has no workspace cwd.
    with pytest.raises(ValueError, match="requires root constructor or ToolContext cwd"):
        await WorkspaceTool().call(
            ToolCall(id="ws-1", name="workspace.read", arguments={"path": "x"}),
            ToolContext(scopes=frozenset({"workspace.read"}), cwd=None),
        )
    with pytest.raises(ValueError, match="requires root constructor or ToolContext cwd"):
        await ShellExecTool(root=None, sandbox=None).call(
            {"command": "echo hi"},
            ToolContext(scopes=frozenset({"shell.exec"}), cwd=None),
        )


@pytest.mark.parametrize("backend", ["memory", "json"])
async def test_archive_session_store_no_cwd_persist_and_missing_facet(
    backend: str,
    tmp_path: Path,
) -> None:
    storage = _storage(backend, tmp_path)
    store, engine = _store(storage)
    await store.ensure_schema()
    created = await store.create_session(_session("s-nocwd", cwd=None))
    assert created.cwd is None
    entity = await engine.get(EntityId("s-nocwd"))
    assert entity is not None
    assert "hellen.session.session_cwd" not in entity.facets
    workspace = await store.create_session(_session("s-work", cwd="/work"))
    assert workspace.cwd == "/work"
    work_entity = await engine.get(EntityId("s-work"))
    assert work_entity is not None
    assert work_entity.facets["hellen.session.session_cwd"] == (TextValue(value="/work"),)

    legacy = Entity(
        id=EntityId("s-legacy-nocwd"),
        kind=Kind("hellen.session.session"),
        provenance=Provenance(actor=Actor.USER, source="harness", at=NOW),
        facets={
            "hellen.session.session_role": (TextValue(value="role-legacy"),),
            "hellen.session.session_context_mode": (CategoricalValue(value="dynamic"),),
            "hellen.session.session_created_at": (_date_value(NOW),),
            "hellen.session.session_updated_at": (_date_value(NOW),),
        },
        archive_id="legacy",
    )
    await engine.put(legacy, _writer(), expected_rev=0)
    loaded_legacy = await store.get_session(SessionId("s-legacy-nocwd"))
    assert loaded_legacy is not None
    assert loaded_legacy.cwd is None
    assert loaded_legacy.role == "role-legacy"

    if backend == "json":
        reopened_store, _reopened = _store(_storage("json", tmp_path))
        await reopened_store.ensure_schema()
        assert (await reopened_store.get_session(SessionId("s-nocwd"))).cwd is None  # type: ignore[union-attr]
        assert (await reopened_store.get_session(SessionId("s-work"))).cwd == "/work"  # type: ignore[union-attr]
        assert (await reopened_store.get_session(SessionId("s-legacy-nocwd"))).cwd is None  # type: ignore[union-attr]


def _date_value(value: datetime) -> Any:
    from hellen_axis.psi.contracts.alpha import DateValue

    return DateValue(value=int(value.timestamp() * 1000))


def _writer() -> CommandContext:
    return CommandContext(
        actor=ArchiveActor.USER,
        scopes=frozenset(
            {
                ArchiveScope.READ,
                ArchiveScope.WRITE,
                ArchiveScope.APPEND,
                ArchiveScope.DELETE,
            }
        ),
    )


async def test_context_prompt_without_cwd_and_agent_store_no_cwd(tmp_path: Path) -> None:
    session = _session("s-prompt", cwd=None)
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={
            "model": (TextValue(value="echo"),),
            "persona": (TextValue(value="developer"),),
        },
    )
    turn = Turn(
        id=TurnId("t-1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="current",
        created_at=NOW,
    )
    prompt = assemble_prompt(session, role, (), turn)
    assert "cwd: -" in prompt
    assert "current user:\ncurrent" in prompt

    storage = _storage("json", tmp_path)
    store, engine = _store(storage)
    await store.ensure_schema()
    await store.create_session(_session("s-prompt", cwd=None))
    await store.create_session(_session("s-agent", cwd=None))
    await engine.sync_manifests()
    from hellen_harness.beta.public.agent_store import AgentStore

    agent_store = AgentStore(engine, clock=lambda: NOW)
    await agent_store.ensure_schema()
    record = AgentRecordData(
        agent_id="agent-nocwd",
        session_id=SessionId("s-agent"),
        parent_session_id=SessionId("s-prompt"),
        role_id="role-dev",
        kind=AgentKind.SUBAGENT,
        cwd=None,
    )
    saved = await agent_store.save_agent(record)
    assert saved.cwd is None
    agent_entity = await engine.get(EntityId("agent_agent-nocwd"))
    assert agent_entity is not None
    assert "hellen.session.agent_cwd" not in agent_entity.facets
    reopened_store = AgentStore(_engine(_storage("json", tmp_path)), clock=lambda: NOW)
    await reopened_store.ensure_schema()
    reopened = await reopened_store.get_agent("agent-nocwd")
    assert reopened is not None and reopened.cwd is None
