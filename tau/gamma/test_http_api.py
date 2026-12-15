"""tau/gamma: HTTP-контракт рантайма без сокета."""

from __future__ import annotations

from pathlib import Path

from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.gamma.public.http_api import AgentApi, accepts_api
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import PolicySpec, RoleSpec


async def test_routes_and_message(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    api = AgentApi(runtime)

    health = await api.handle("GET", "/api/v1/agent/health", "")
    assert health.status == 200 and health.body["status"] == "ok"

    created = await api.handle(
        "POST",
        "/api/v1/agent/sessions",
        "",
        {"role": "role-dev", "cwd": "/new", "project": "p"},
    )
    assert created.status == 201
    assert created.body["session"]["role"].endswith("/role-dev")
    assert created.body["session"]["role_rev"] == 1

    sessions = await api.handle("GET", "/api/v1/agent/sessions", "")
    assert sessions.status == 200
    assert len(sessions.body["sessions"]) == 2
    assert sessions.body["sessions"][0]["id"] == str(session.id)

    bad = await api.handle("POST", "/api/v1/agent/sessions", "", {"role": "role-dev"})
    assert bad.status == 400

    turns = await api.handle("GET", f"/api/v1/agent/sessions/{session.id}/turns", "")
    assert turns.status == 200 and turns.body["turns"] == []

    roles = await api.handle("GET", "/api/v1/agent/roles", "")
    assert roles.status == 200 and roles.body["roles"][0]["id"] == "role-dev"

    message = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/messages",
        "",
        {"text": "hello"},
    )
    assert message.status == 200
    assert message.body["agent"]["text"] == "echo: hello"
    assert message.body["frame_id"].startswith("sha256:")

    missing = await api.handle("POST", "/api/v1/agent/sessions/missing/messages", "", {"text": "x"})
    assert missing.status == 404
    bad = await api.handle(
        "POST", f"/api/v1/agent/sessions/{session.id}/messages", "", {"text": ""}
    )
    assert bad.status == 400


async def test_policy_denied_maps_to_403(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    await runtime.put_policy(
        PolicySpec(
            id="deny",
            role="hellen://axis/entity/role-dev",
            actor=Actor.USER,
            allow=False,
        )
    )
    api = AgentApi(runtime)
    response = await api.handle(
        "POST", f"/api/v1/agent/sessions/{session.id}/messages", "", {"text": "x"}
    )
    assert response.status == 403
    assert response.body["error"]["code"] == "policy_denied"

    assert accepts_api("1")
    assert not accepts_api(None)


async def test_approval_flow(tmp_path: Path) -> None:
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
    api = AgentApi(runtime)

    blocked = await api.handle(
        "POST",
        "/api/v1/agent/sessions",
        "",
        {"role": "role-dev", "cwd": "/work"},
    )
    assert blocked.status == 409
    approval_id = blocked.body["error"]["approval_id"]
    assert approval_id

    pending = await api.handle("GET", "/api/v1/agent/approvals", "")
    assert pending.status == 200
    assert pending.body["approvals"][0]["status"] == "pending"

    approved = await api.handle("POST", f"/api/v1/agent/approvals/{approval_id}/approve", "")
    assert approved.status == 200
    assert approved.body["approval"]["status"] == "approved"

    created = await api.handle(
        "POST",
        "/api/v1/agent/sessions",
        "",
        {"role": "role-dev", "cwd": "/work", "approval_id": approval_id},
    )
    assert created.status == 201
    consumed = await api.handle("GET", "/api/v1/agent/approvals", "")
    assert consumed.body["approvals"][0]["status"] == "consumed"


async def test_summary_routes(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    api = AgentApi(runtime)
    message = await api.handle(
        "POST", f"/api/v1/agent/sessions/{session.id}/messages", "", {"text": "hello"}
    )
    turn_id = message.body["user"]["id"]

    written = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/turns/{turn_id}/summary",
        "",
        {"text": "short hello"},
    )
    assert written.status == 200
    assert written.body["summary"]["text"] == "short hello"

    listed = await api.handle("GET", f"/api/v1/agent/sessions/{session.id}/summaries", "")
    assert listed.status == 200
    assert any(item["text"] == "short hello" for item in listed.body["summaries"])

    bad = await api.handle(
        "POST", f"/api/v1/agent/sessions/{session.id}/turns/missing/summary", "", {"text": "x"}
    )
    assert bad.status == 404


async def test_context_settings_routes(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    api = AgentApi(runtime)

    current = await api.handle("GET", f"/api/v1/agent/sessions/{session.id}/context", "")
    assert current.status == 200
    assert current.body["context"] == {"mode": "dynamic", "raw_tail": 6}

    saved = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/context",
        "",
        {"mode": "static", "raw_tail": 2},
    )
    assert saved.status == 200
    assert saved.body["context"] == {"mode": "static", "raw_tail": 2}

    bad = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/context",
        "",
        {"mode": "nope"},
    )
    assert bad.status == 400


async def test_line_edit_regenerate_routes(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    api = AgentApi(runtime)

    sent = await api.handle(
        "POST", f"/api/v1/agent/sessions/{session.id}/messages", "", {"text": "one"}
    )
    user_id = sent.body["user"]["id"]
    agent_id = sent.body["agent"]["id"]

    current = await api.handle("GET", f"/api/v1/agent/sessions/{session.id}/line", "")
    assert current.status == 200
    assert current.body["tip"] == agent_id
    assert current.body["turns"] == [user_id, agent_id]

    regenerated = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/turns/{agent_id}/regenerate",
        "",
        {},
    )
    assert regenerated.status == 200
    assert regenerated.body["user"]["id"] == user_id

    edited = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/turns/{user_id}/edit",
        "",
        {"text": "edited"},
    )
    assert edited.status == 200
    assert edited.body["user"]["text"] == "edited"

    old_tip = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/line",
        "",
        {"tip": agent_id},
    )
    assert old_tip.status == 200
    replay = await api.handle("GET", f"/api/v1/agent/sessions/{session.id}/line", "")
    assert replay.body["turns"] == [user_id, agent_id]


async def test_range_summary_routes(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    api = AgentApi(runtime)
    sent = await api.handle(
        "POST", f"/api/v1/agent/sessions/{session.id}/messages", "", {"text": "one"}
    )
    user_id = sent.body["user"]["id"]
    agent_id = sent.body["agent"]["id"]

    created = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/range-summaries",
        "",
        {"turns": [user_id, agent_id], "ratio": 0.5},
    )
    assert created.status == 200
    assert created.body["summary"]["turns"] == [user_id, agent_id]

    listed = await api.handle("GET", f"/api/v1/agent/sessions/{session.id}/range-summaries", "")
    assert listed.status == 200
    assert listed.body["summaries"][0]["id"] == created.body["summary"]["id"]

    bad = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/range-summaries",
        "",
        {"turns": [user_id], "ratio": 2},
    )
    assert bad.status == 400
