"""tau/gamma: HTTP send approval_id flow for tool approval."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hellen_harness.gamma.public.http_api import APPROVAL_REQUIRED_STATUS, AgentApi
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    RoleSpec,
    ToolCall,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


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


async def test_http_send_approval_id_flow(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    provider = ScriptedProvider(
        [
            ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="workspace.write",
                        arguments={"path": "http.txt", "content": "http"},
                    ),
                ),
            ),
            ResponderReply(
                text="",
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="workspace.write",
                        arguments={"path": "http.txt", "content": "http"},
                    ),
                ),
            ),
            ResponderReply(text="http written"),
        ]
    )
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        model_provider=provider,
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo", tools=("workspace.write",)))
    session = await runtime.create_session("role-dev", cwd=str(root), project="p")
    api = AgentApi(runtime)
    path = f"/api/v1/agent/sessions/{session.id}/messages"

    blocked = await api.handle("POST", path, "", {"text": "write"})
    assert blocked.status == APPROVAL_REQUIRED_STATUS == 409
    assert blocked.body["error"]["code"] == "approval_required"
    approval_id = blocked.body["error"]["approval_id"]
    assert approval_id
    assert blocked.body["approval_id"] == approval_id
    assert blocked.body["status"] == "approval_required"
    assert not (root / "http.txt").exists()

    pending = await api.handle("GET", "/api/v1/agent/approvals", "")
    assert pending.status == 200
    assert pending.body["approvals"][0]["id"] == approval_id
    assert pending.body["approvals"][0]["status"] == "pending"

    approved = await api.handle("POST", f"/api/v1/agent/approvals/{approval_id}/approve", "")
    assert approved.status == 200
    assert approved.body["approval"]["status"] == "approved"

    retried = await api.handle(
        "POST",
        path,
        "",
        {"text": "write", "approval_id": approval_id},
    )
    assert retried.status == 200
    assert retried.body["agent"]["text"] == "http written"
    assert (root / "http.txt").read_text(encoding="utf-8") == "http"

    consumed = await api.handle("GET", "/api/v1/agent/approvals", "")
    statuses = {item["id"]: item["status"] for item in consumed.body["approvals"]}
    assert statuses[approval_id] == "consumed"

    bad = await api.handle("POST", path, "", {"text": "x", "approval_id": ""})
    assert bad.status == 400
    assert bad.body["error"]["code"] == "bad_request"
