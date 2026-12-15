"""tau/beta: AgentStore checkpoints in archive.type agent (memory/JSON)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_storage.psi.contracts.alpha import IStorageEngine
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.agent_store import AgentStore
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.psi.contracts.alpha import (
    AgentKind,
    AgentRecordData,
    AgentResult,
    AgentStatus,
    ReviewFinding,
    ReviewReport,
    Session,
    SessionId,
    SessionProfile,
    TokenUsage,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class MutableClock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now


def _engine(storage: IStorageEngine) -> ArchiveEngine:
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    return ArchiveEngine(registry, StorageAdapter(storage))


def _storage(backend: str, tmp_path: Path) -> IStorageEngine:
    resolver = StorageResolver()
    if backend == "memory":
        return resolver.make_memory_storage()
    return resolver.make_json_storage(tmp_path / "sessions")


async def _prepare(backend: str, tmp_path: Path) -> tuple[ArchiveEngine, AgentStore, MutableClock]:
    engine = _engine(_storage(backend, tmp_path))
    sessions = ArchiveSessionStore(engine, clock=lambda: NOW)
    await sessions.ensure_schema()
    await sessions.create_session(
        Session(
            id=SessionId("s-parent"),
            role="role-dev",
            cwd="/work",
            created_at=NOW,
        )
    )
    await sessions.create_session(
        Session(
            id=SessionId("s-agent"),
            role="role-dev",
            cwd="/work",
            parent_session=SessionId("s-parent"),
            created_at=NOW,
        )
    )
    clock = MutableClock()
    store = AgentStore(engine, clock=clock)
    await store.ensure_schema()
    return engine, store, clock


def _record(status: AgentStatus = AgentStatus.RUNNING) -> AgentRecordData:
    return AgentRecordData(
        agent_id="agent-1",
        session_id=SessionId("s-agent"),
        parent_session_id=SessionId("s-parent"),
        role_id="role-dev",
        kind=AgentKind.LONG_LIVED,
        profile=SessionProfile(
            tools=("archive.read",),
            capabilities=("chat",),
            context_limit=8192,
            architecture="single-runtime",
            workspace_scope="book",
        ),
        project="book",
        cwd="/work",
        timeout_sec=30.0,
        status=status,
        result=AgentResult(
            agent_id="agent-1",
            session_id=SessionId("s-agent"),
            status=AgentStatus.DONE,
            text="done",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
        ),
        report=ReviewReport(
            agent_id="agent-1",
            session_id=SessionId("s-agent"),
            status=AgentStatus.DONE,
            text="review",
            findings=(ReviewFinding(message="note", severity="info", location="file"),),
        ),
        inbox=({"agent_id": "agent-1", "status": "done", "text": "done"},),
    )


@pytest.mark.parametrize("backend", ["memory", "json"])
async def test_agent_store_roundtrip(backend: str, tmp_path: Path) -> None:
    engine, store, clock = await _prepare(backend, tmp_path)
    saved = await store.save_agent(_record())
    assert saved.created_at == NOW
    assert saved.updated_at == NOW
    loaded = await store.get_agent("agent-1")
    assert loaded == saved
    assert [item.agent_id for item in await store.list_agents()] == ["agent-1"]
    assert len(await store.list_agents(parent_session_id=SessionId("s-parent"))) == 1
    assert len(await store.list_agents(project="book")) == 1
    assert await store.list_agents(project="other") == ()

    clock.now = NOW + timedelta(seconds=5)
    updated = await store.save_agent(
        AgentRecordData(
            agent_id=saved.agent_id,
            session_id=saved.session_id,
            parent_session_id=saved.parent_session_id,
            role_id=saved.role_id,
            kind=saved.kind,
            profile=saved.profile,
            project=saved.project,
            cwd=saved.cwd,
            timeout_sec=saved.timeout_sec,
            status=AgentStatus.STOPPED,
            result=saved.result,
            report=saved.report,
            inbox=saved.inbox,
        )
    )
    assert updated.created_at == NOW
    assert updated.updated_at == NOW + timedelta(seconds=5)
    assert (await store.get_agent("agent-1")).status is AgentStatus.STOPPED  # type: ignore[union-attr]

    if backend == "json":
        reopened = AgentStore(_engine(_storage("json", tmp_path)), clock=clock)
        await reopened.ensure_schema()
        assert await reopened.get_agent("agent-1") == updated
        assert await reopened.list_agents() == (updated,)
