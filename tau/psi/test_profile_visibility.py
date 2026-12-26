"""tau/psi: profile-aware tool visibility, depth limits and JSON reopen."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.beta.public.builtin_tools import WorkspaceTool
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    AgentStatus,
    ChatRequest,
    ModelManifest,
    PolicyDeniedError,
    ResponderReply,
    RoleSpec,
    Session,
    SessionId,
    SessionProfile,
    ToolCall,
    ToolContext,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class CaptureModelProvider:
    manifest = ModelManifest(
        provider_id="capture",
        model="capture-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, replies: list[ResponderReply] | None = None) -> None:
        self.replies = list(replies or [])
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        if self.replies:
            return self.replies.pop(0)
        return ResponderReply(text=f"reply: {request.user_turn.text}")

    def stream(self, request: ChatRequest) -> Any:
        async def gen() -> Any:
            yield await self.complete(request)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


def _request(profile: SessionProfile | None) -> ChatRequest:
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
    return ChatRequest(
        session=session,
        user_turn=turn,
        role=role,
        prompt="hello",
        profile=profile,
    )


async def test_session_profile_fallback_and_json_reopen(tmp_path: Path) -> None:
    root = tmp_path / "reopen"
    first = await build_runtime(root / "ledger", root / "model")
    await first.put_role(
        RoleSpec(
            id="role-parent",
            model="echo",
            tools=("archive.read", "workspace.read"),
            max_depth=2,
        )
    )
    session = await first.create_session("role-parent", cwd="/work")
    assert session.profile is not None
    assert session.profile.tools == ("archive.read", "workspace.read")
    assert session.profile.max_depth == 2

    second = await build_runtime(root / "ledger", root / "model")
    reopened = next(item for item in await second.list_sessions() if item.id == session.id)
    assert reopened.profile == session.profile


async def test_session_service_filters_request_tools_by_profile(tmp_path: Path) -> None:
    provider = CaptureModelProvider()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=provider,
    )
    await runtime.put_role(
        RoleSpec(
            id="role-parent",
            model="echo",
            tools=("archive.read", "workspace.read"),
        )
    )
    session = await runtime.create_session("role-parent", cwd="/work")
    await runtime.send(session.id, "hello")
    request = provider.requests[-1]
    assert request.profile is not None
    assert request.profile.tools == ("archive.read", "workspace.read")
    names = {spec.name for spec in request.tools}
    assert "archive" in names
    assert "workspace.read" in names
    assert "workspace.write" not in names
    assert "echo" not in names


async def test_tool_loop_blocks_hidden_tool_execution(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    provider = CaptureModelProvider(
        [
            ResponderReply(
                tool_calls=(
                    ToolCall(
                        id="call-hidden",
                        name="workspace.write",
                        arguments={"path": "hidden.txt", "content": "x"},
                    ),
                )
            ),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[WorkspaceTool(root=root)])),
    )
    with pytest.raises(PolicyDeniedError, match="not visible"):
        await loop.run(
            _request(SessionProfile(tools=("workspace.read",))),
            ToolContext(scopes=frozenset({"workspace.write", "workspace.read"})),
        )
    assert not (root / "hidden.txt").exists()
    assert {spec.name for spec in provider.requests[0].tools} == {
        "workspace.read",
        "workspace.list",
        "workspace.glob",
        "workspace.grep",
    }


async def test_spawn_narrows_child_profile_and_enforces_depth(tmp_path: Path) -> None:
    provider = CaptureModelProvider()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=provider,
    )
    await runtime.put_role(
        RoleSpec(
            id="role-parent",
            model="echo",
            tools=("archive.read", "workspace.read"),
        )
    )
    await runtime.put_role(RoleSpec(id="role-child", model="echo", tools=("archive.read",)))
    parent = await runtime.create_session(
        "role-parent",
        cwd="/work",
        profile=SessionProfile(tools=("archive.read", "workspace.read"), max_depth=1),
    )
    child = await runtime.spawn_agent(
        parent.id,
        "role-child",
        "task",
        profile=SessionProfile(tools=("archive.read",), max_depth=5),
    )
    assert child.status is AgentStatus.DONE
    child_session = next(
        item for item in await runtime.list_sessions() if item.id == child.session_id
    )
    assert child_session.profile is not None
    assert child_session.profile.tools == ("archive.read",)
    assert child_session.profile.max_depth == 1
    child_request = provider.requests[-1]
    assert child_request.profile is not None
    assert child_request.profile.tools == ("archive.read",)
    assert {spec.name for spec in child_request.tools} == {"archive"}

    with pytest.raises(PolicyDeniedError, match="max_depth"):
        await runtime.spawn_agent(child.session_id, "role-child", "grandchild")


async def test_runtime_cap_limits_agent_depth_and_profile_persists(tmp_path: Path) -> None:
    root = tmp_path / "capped"
    runtime = await build_runtime(
        root / "ledger",
        root / "model",
        max_agent_depth=1,
    )
    await runtime.put_role(RoleSpec(id="role-parent", model="echo", tools=("archive.read",)))
    await runtime.put_role(RoleSpec(id="role-child", model="echo", tools=("archive.read",)))
    parent = await runtime.create_session("role-parent", cwd="/work")
    child = await runtime.spawn_agent(parent.id, "role-child", "task")
    assert child.status is AgentStatus.DONE
    child_session = next(
        item for item in await runtime.list_sessions() if item.id == child.session_id
    )
    assert child_session.profile is not None
    assert child_session.profile.max_depth == 1
    with pytest.raises(PolicyDeniedError, match="max_agent_depth"):
        await runtime.spawn_agent(child.session_id, "role-child", "too-deep")

    reopened = await build_runtime(root / "ledger", root / "model", max_agent_depth=1)
    loaded = next(item for item in await reopened.list_sessions() if item.id == child.session_id)
    assert loaded.profile == child_session.profile
