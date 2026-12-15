"""tau/psi: потоковый чат-цикл."""

from __future__ import annotations

from pathlib import Path

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import RoleSpec, StreamKind


async def test_stream_events_and_history(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")

    events = [event async for event in runtime.stream(session.id, "hello")]
    assert events[0].kind is StreamKind.USER
    chunks = "".join(event.text or "" for event in events if event.kind is StreamKind.DELTA)
    assert chunks == "echo: hello"
    assert events[-1].kind is StreamKind.DONE
    assert events[-1].frame_id is not None

    turns = await runtime.history(session.id)
    assert [turn.author for turn in turns] == ["user", "agent"]
