"""tau/psi: parent_session, subagent/long-lived/reviewer orchestration."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hellen_harness.delta.public import IResponder
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    AgentKind,
    AgentStatus,
    ChatRequest,
    PolicyDeniedError,
    ResponderReply,
    ReviewRequest,
    RoleSpec,
    SessionProfile,
    StreamChunk,
)
from hellen_harness.psi.core import AgentRuntime

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class GateResponder:
    """Блокирует только child-task, чтобы проверить независимость parent."""

    def __init__(self) -> None:
        self.child_started = asyncio.Event()
        self.release_child = asyncio.Event()

    async def respond(self, request: ChatRequest) -> ResponderReply:
        if request.user_turn.text == "child-task":
            self.child_started.set()
            await self.release_child.wait()
            return ResponderReply(text="child-done")
        return ResponderReply(text=f"echo: {request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(text="ok")


async def _runtime_with_roles(tmp_path: Path, responder: IResponder | None = None) -> AgentRuntime:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=responder,
    )
    await runtime.put_role(
        RoleSpec(
            id="role-parent",
            model="echo",
            tools=("archive.read", "workspace.read"),
            persona="lead",
        )
    )
    await runtime.put_role(
        RoleSpec(
            id="role-child",
            model="echo",
            tools=("archive.read",),
            persona="worker",
        )
    )
    return runtime


async def test_parent_session_is_persisted(tmp_path: Path) -> None:
    runtime = await _runtime_with_roles(tmp_path)
    parent = await runtime.create_session("role-parent", cwd="/work", project="book")
    child = await runtime.create_session(
        "role-child",
        cwd="/work",
        project="book",
        parent_session=parent.id,
    )
    assert child.parent_session == parent.id
    sessions = {session.id: session for session in await runtime.list_sessions()}
    assert sessions[child.id].parent_session == parent.id


async def test_spawn_context_is_isolated(tmp_path: Path) -> None:
    runtime = await _runtime_with_roles(tmp_path)
    parent = await runtime.create_session("role-parent", cwd="/work")
    await runtime.send(parent.id, "parent-secret")
    result = await runtime.spawn_agent(parent.id, "role-child", "child-task")
    assert result.status is AgentStatus.DONE
    assert result.text == "echo: child-task"
    assert result.session_id != parent.id

    child_history = await runtime.history(result.session_id)
    assert all("parent-secret" not in turn.text for turn in child_history)
    parent_history = await runtime.history(parent.id)
    assert any("parent-secret" in turn.text for turn in parent_history)

    sessions = {session.id: session for session in await runtime.list_sessions()}
    assert sessions[result.session_id].parent_session == parent.id


async def test_start_fast_wait_send_stop_and_parent_not_blocked(tmp_path: Path) -> None:
    responder = GateResponder()
    runtime = await _runtime_with_roles(tmp_path, responder=responder)
    parent = await runtime.create_session("role-parent", cwd="/work")

    handle = await runtime.start_agent(parent.id, "role-child", "child-task")
    assert handle.kind is AgentKind.LONG_LIVED
    assert handle.parent_session_id == parent.id
    assert handle.profile is not None
    await asyncio.wait_for(responder.child_started.wait(), timeout=2.0)
    assert runtime.agent_status(handle.agent_id) is AgentStatus.RUNNING

    # Parent has its own session/lease and can continue while child is busy.
    parent_result = await runtime.send(parent.id, "parent-task")
    assert parent_result.agent_turn.text == "echo: parent-task"
    assert runtime.agent_status(handle.agent_id) is AgentStatus.RUNNING

    timed_out = await runtime.wait_agent(handle.agent_id, timeout_s=0.01)
    assert timed_out is None
    responder.release_child.set()
    result = await runtime.wait_agent(handle.agent_id, timeout_s=2.0)
    assert result is not None
    assert result.status is AgentStatus.DONE
    assert result.text == "child-done"

    next_result = await runtime.send_agent(handle.agent_id, "next-task")
    assert next_result.status is AgentStatus.DONE
    assert next_result.text == "echo: next-task"


async def test_stop_cancels_long_lived(tmp_path: Path) -> None:
    responder = GateResponder()
    runtime = await _runtime_with_roles(tmp_path, responder=responder)
    parent = await runtime.create_session("role-parent", cwd="/work")
    handle = await runtime.start_agent(parent.id, "role-child", "child-task")
    await asyncio.wait_for(responder.child_started.wait(), timeout=2.0)
    assert await runtime.stop_agent(handle.agent_id) is AgentStatus.STOPPED
    assert runtime.agent_status(handle.agent_id) is AgentStatus.STOPPED
    await runtime.send(parent.id, "parent-after-stop")


async def test_review_report(tmp_path: Path) -> None:
    runtime = await _runtime_with_roles(tmp_path)
    parent = await runtime.create_session("role-parent", cwd="/work")
    report = await runtime.review_agent(
        ReviewRequest(
            parent_session_id=parent.id,
            role_id="role-child",
            target="diff: module x",
            checklist=("no cycles",),
        )
    )
    assert report.status is AgentStatus.DONE
    assert report.agent_id
    assert report.session_id != parent.id
    assert "Review target" in report.text
    assert report.findings == ()


async def test_scope_subset_is_enforced(tmp_path: Path) -> None:
    runtime = await _runtime_with_roles(tmp_path)
    await runtime.put_role(
        RoleSpec(
            id="role-too-wide",
            model="echo",
            tools=("archive.read", "shell"),
        )
    )
    parent = await runtime.create_session("role-parent", cwd="/work")
    with pytest.raises(PolicyDeniedError):
        await runtime.spawn_agent(parent.id, "role-too-wide", "x")

    allowed = await runtime.spawn_agent(
        parent.id,
        "role-too-wide",
        "x",
        profile=SessionProfile(tools=("archive.read",)),
    )
    assert allowed.status is AgentStatus.DONE
