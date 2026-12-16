"""tau/gamma: attachment refs in HTTP message/turn API."""

from __future__ import annotations

from pathlib import Path

from hellen_harness.gamma.public.http_api import AgentApi
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import RoleSpec


async def test_http_message_attachments(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    api = AgentApi(runtime)
    sha = "a" * 64
    response = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/messages",
        "",
        {
            "text": "look",
            "attachments": [
                {"sha256": sha, "media_type": "image/png", "size": 42},
            ],
        },
    )
    assert response.status == 200
    assert response.body["user"]["attachments"] == [
        {
            "sha256": sha,
            "media_type": "image/png",
            "size": 42,
            "uri": f"blob://{sha}",
        }
    ]
    turns = await api.handle("GET", f"/api/v1/agent/sessions/{session.id}/turns", "")
    assert turns.status == 200
    assert turns.body["turns"][0]["attachments"][0]["sha256"] == sha

    bad = await api.handle(
        "POST",
        f"/api/v1/agent/sessions/{session.id}/messages",
        "",
        {"text": "look", "attachments": "nope"},
    )
    assert bad.status == 400
