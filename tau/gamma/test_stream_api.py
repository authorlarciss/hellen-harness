"""tau/gamma: SSE-события AgentApi."""

from __future__ import annotations

from pathlib import Path

from hellen_harness.gamma.public.http_api import AgentApi
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import RoleSpec


async def test_api_stream_events(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    api = AgentApi(runtime)

    events = [event async for event in api.stream(str(session.id), {"text": "hello"})]
    assert events[0]["type"] == "user"
    assert "".join(event.get("text", "") for event in events if event["type"] == "delta") == (
        "echo: hello"
    )
    assert events[-1]["type"] == "done"
    assert events[-1]["frame_id"].startswith("sha256:")


async def test_api_stream_bad_body(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    api = AgentApi(runtime)
    events = [event async for event in api.stream("missing", {"text": ""})]
    assert events == [{"type": "error", "code": "bad_request", "message": "text required"}]
