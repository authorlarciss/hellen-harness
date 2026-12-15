"""tau/psi: default bootstrap persists sessions/turns via archive JSON root."""

from __future__ import annotations

from pathlib import Path

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import RoleSpec


async def test_default_runtime_reopens_archive_json(tmp_path: Path) -> None:
    sessions_root = tmp_path / "sessions"
    model_root = tmp_path / "model"
    first = await build_runtime(sessions_root, model_root)
    await first.put_role(RoleSpec(id="role-dev", model="echo", persona="dev"))
    session = await first.create_session("role-dev", cwd="/work", project="book")
    result = await first.send(session.id, "hello")
    assert result.agent_turn.text == "echo: hello"
    summary = await first.summarize_range(
        session.id,
        (result.user_turn.id, result.agent_turn.id),
        0.5,
    )
    await first.sessions.write_summary(session.id, result.agent_turn.id, "short")
    assert (await first.summaries(session.id))[0].text == "short"

    second = await build_runtime(sessions_root, model_root)
    assert [item.id for item in await second.list_sessions()] == [session.id]
    turns = await second.history(session.id)
    assert [turn.text for turn in turns] == ["hello", "echo: hello"]
    assert [item.id for item in await second.range_summaries(session.id)] == [summary.id]
    assert (await second.summaries(session.id))[0].text == "short"
    after = await second.send(session.id, "again")
    assert after.agent_turn.text == "echo: again"
