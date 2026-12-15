"""tau/delta: CommandResponder — внешний процесс с JSON stdin/stdout."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

from hellen_harness.delta._internal.command import CommandResponder
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import ResponderError, RoleSpec


def script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "responder.py"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


async def test_command_responder_gets_prompt(tmp_path: Path) -> None:
    path = script(
        tmp_path,
        """
        import json, sys
        data = json.load(sys.stdin)
        print(json.dumps({"text": "first:" + data["prompt"].splitlines()[0]}))
        """,
    )
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=CommandResponder((sys.executable, str(path))),
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo", persona="dev"))
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert result.agent_turn.text == "first:HELLEN CONTEXT v1"


async def test_command_responder_failure(tmp_path: Path) -> None:
    path = script(
        tmp_path,
        """
        import sys
        print("bad", file=sys.stderr)
        sys.exit(2)
        """,
    )
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=CommandResponder((sys.executable, str(path))),
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    session = await runtime.create_session("role-dev", cwd="/work")
    with pytest.raises(ResponderError):
        await runtime.send(session.id, "hello")
    turns = await runtime.history(session.id)
    assert len(turns) == 1 and turns[0].author == "user"
