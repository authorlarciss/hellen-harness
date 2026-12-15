"""tau/psi: CLI-поток через композиционный корень."""

from __future__ import annotations

from pathlib import Path

import pytest

from hellen_harness.psi.bootstrap import run


def args(tmp_path: Path, *rest: str) -> list[str]:
    return [
        "--ledger-root",
        str(tmp_path / "ledger"),
        "--model-root",
        str(tmp_path / "model"),
        *rest,
    ]


def test_cli_role_session_chat(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(args(tmp_path, "role", "add", "--id", "role-dev", "--model", "echo")) == 0
    assert "role-dev" in capsys.readouterr().out

    assert run(args(tmp_path, "session", "create", "--role", "role-dev", "--cwd", "/work")) == 0
    session_id = capsys.readouterr().out.split("\t")[0]

    assert run(args(tmp_path, "chat", "--session", session_id, "hello")) == 0
    output = capsys.readouterr().out
    assert "user: hello" in output
    assert "agent: echo: hello" in output
    assert "frame: sha256:" in output

    assert run(args(tmp_path, "history", "--session", session_id)) == 0
    history = capsys.readouterr().out
    assert history.count("user\t") == 1
    assert history.count("agent\t") == 1


def test_cli_approval_flow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(args(tmp_path, "role", "add", "--id", "role-dev", "--model", "echo")) == 0
    assert (
        run(
            args(
                tmp_path,
                "policy",
                "add",
                "--id",
                "approval",
                "--role",
                "hellen://axis/entity/role-dev",
                "--requires-approval",
            )
        )
        == 0
    )
    assert run(args(tmp_path, "session", "create", "--role", "role-dev", "--cwd", "/work")) == 3
    approval_id = capsys.readouterr().err.strip().split("\t")[1]
    assert approval_id.startswith("approval_")

    assert run(args(tmp_path, "approval", "approve", "--id", approval_id)) == 0
    assert (
        run(
            args(
                tmp_path,
                "session",
                "create",
                "--role",
                "role-dev",
                "--cwd",
                "/work",
                "--approval",
                approval_id,
            )
        )
        == 0
    )


def test_cli_summary_flow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(args(tmp_path, "role", "add", "--id", "role-dev", "--model", "echo")) == 0
    capsys.readouterr()
    assert run(args(tmp_path, "session", "create", "--role", "role-dev", "--cwd", "/work")) == 0
    session_id = capsys.readouterr().out.split("\t")[0]
    assert run(args(tmp_path, "chat", "--session", session_id, "hello")) == 0
    capsys.readouterr()
    assert run(args(tmp_path, "history", "--session", session_id)) == 0
    turn_id = capsys.readouterr().out.splitlines()[0].split("\t")[1]
    assert (
        run(
            args(
                tmp_path,
                "summary",
                "write",
                "--session",
                session_id,
                "--turn",
                turn_id,
                "--text",
                "short",
            )
        )
        == 0
    )
    assert "short" in capsys.readouterr().out
    assert run(args(tmp_path, "summary", "list", "--session", session_id)) == 0
    assert "short" in capsys.readouterr().out


def test_cli_context_flow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(args(tmp_path, "role", "add", "--id", "role-dev", "--model", "echo")) == 0
    capsys.readouterr()
    assert run(args(tmp_path, "session", "create", "--role", "role-dev", "--cwd", "/work")) == 0
    session_id = capsys.readouterr().out.split("\t")[0]
    assert run(args(tmp_path, "context", "get", "--session", session_id)) == 0
    assert "dynamic" in capsys.readouterr().out
    assert (
        run(
            args(
                tmp_path,
                "context",
                "set",
                "--session",
                session_id,
                "--mode",
                "static",
                "--raw-tail",
                "2",
            )
        )
        == 0
    )
    assert "static\t2" in capsys.readouterr().out


def test_cli_line_edit_regenerate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(args(tmp_path, "role", "add", "--id", "role-dev", "--model", "echo")) == 0
    capsys.readouterr()
    assert run(args(tmp_path, "session", "create", "--role", "role-dev", "--cwd", "/work")) == 0
    session_id = capsys.readouterr().out.split("\t")[0]
    assert run(args(tmp_path, "chat", "--session", session_id, "one")) == 0
    capsys.readouterr()
    assert run(args(tmp_path, "history", "--session", session_id)) == 0
    lines = capsys.readouterr().out.splitlines()
    user_id = lines[0].split("\t")[1]
    agent_id = lines[1].split("\t")[1]

    assert run(args(tmp_path, "line", "get", "--session", session_id)) == 0
    assert agent_id in capsys.readouterr().out

    assert (
        run(
            args(
                tmp_path,
                "regenerate",
                "--session",
                session_id,
                "--turn",
                agent_id,
            )
        )
        == 0
    )
    capsys.readouterr()
    assert (
        run(
            args(
                tmp_path,
                "edit",
                "--session",
                session_id,
                "--turn",
                user_id,
                "--text",
                "edited",
            )
        )
        == 0
    )
    capsys.readouterr()
    assert (
        run(
            args(
                tmp_path,
                "line",
                "set",
                "--session",
                session_id,
                "--tip",
                agent_id,
            )
        )
        == 0
    )
    assert agent_id in capsys.readouterr().out
