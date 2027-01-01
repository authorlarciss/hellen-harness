"""tau/beta: product PTY helper, separate control fd, resize/termios."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.builtin_tools import ShellExecTool
from hellen_harness.beta.public.sandbox import (
    PTY_HELPER_PATH,
    BwrapSandbox,
    SandboxCommand,
    SandboxMode,
    SandboxResult,
    SandboxRlimits,
    minimal_sandbox_env,
)
from hellen_harness.beta.public.shell_jobs import (
    JobManager,
    ShellJobStatus,
    ShellJobsTool,
)
from hellen_harness.psi.contracts.alpha import SessionId, ToolCall, ToolContext
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


def _context(root: Path, *, session: str = "s-pty-helper") -> ToolContext:
    return ToolContext(
        scopes=frozenset({"shell.jobs", "shell.exec"}),
        session_id=SessionId(session),
        cwd=str(root),
        metadata={},
    )


async def _execute(
    tool: Any,
    name: str,
    arguments: dict[str, Any],
    context: ToolContext,
) -> Any:
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate(),
    )
    return await dispatcher.execute(
        ToolCall(id="pty-helper-call", name=name, arguments=arguments),
        context,
    )


async def _wait_status(
    tool: ShellJobsTool,
    context: ToolContext,
    job_id: str,
    status: ShellJobStatus,
    *,
    timeout: float = 4.0,
) -> Any:
    session = context.session_id or SessionId("default")
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = tool.manager.get(session, "shared", job_id)
        if job is not None and job.status is status:
            return job
        await asyncio.sleep(0.02)
    job = tool.manager.get(session, "shared", job_id)
    raise AssertionError(f"job {job_id} did not reach {status}: {job}")


async def _wait_stdout(
    tool: ShellJobsTool,
    context: ToolContext,
    job_id: str,
    needle: str,
    *,
    timeout: float = 4.0,
) -> Any:
    session = context.session_id or SessionId("default")
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = tool.manager.get(session, "shared", job_id)
        if job is not None and needle in job.stdout:
            return job
        await asyncio.sleep(0.02)
    job = tool.manager.get(session, "shared", job_id)
    raise AssertionError(f"job {job_id} stdout missing {needle!r}: {job}")


def _marker_processes(marker: str) -> list[int]:
    found: list[int] = []
    marker_bytes = marker.encode()
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for child in proc.iterdir():
        if not child.name.isdigit():
            continue
        try:
            cmdline = (child / "cmdline").read_bytes()
        except OSError:
            continue
        if marker_bytes in cmdline:
            found.append(int(child.name))
    return found


async def _wait_marker_gone(marker: str, *, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if not _marker_processes(marker):
            return
        await asyncio.sleep(0.03)
    raise AssertionError(f"marker processes still alive: {_marker_processes(marker)}")


def _fake_exe(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _which(python3: str | None, script: Path | None) -> Any:
    mapping = {
        "bwrap": "/usr/bin/bwrap",
        "bash": "/bin/bash",
        "prlimit": "/usr/bin/prlimit",
    }
    if python3 is not None:
        mapping["python3"] = python3
    if script is not None:
        mapping["script"] = str(script)
    return lambda name: mapping.get(name)


def _req(
    root: Path,
    *,
    pty: bool = True,
    command: str = "test -t 1 && echo tty; stty size",
    rows: int | None = 24,
    cols: int | None = 80,
    raw: bool = False,
    mode: SandboxMode | None = None,
) -> SandboxCommand:
    return SandboxCommand(
        command=command,
        cwd=root,
        root=root,
        env=minimal_sandbox_env(),
        timeout_s=5.0,
        max_output_bytes=8192,
        pty=pty,
        pty_rows=rows,
        pty_cols=cols,
        pty_raw=raw,
        mode=mode,
    )


def test_bwrap_helper_backend_command_fallback_and_metadata(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    fake_script = _fake_exe(tmp_path, "fake-script")
    helper_sandbox = BwrapSandbox(
        which=_which("/usr/bin/python3", fake_script),
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
        rlimits=SandboxRlimits(),
    )
    assert helper_sandbox.pty_backend == "helper"
    assert helper_sandbox.pty_helper_available is True
    assert helper_sandbox.pty_script_available is True
    metadata = helper_sandbox.pty_metadata
    assert metadata["backend"] == "helper"
    assert metadata["fallback"] is False
    assert metadata["available"] is True
    assert metadata["degraded"] is False
    assert metadata["helper_inside"] == "/run/hellen-pty-helper.py"
    assert metadata["python3"] == "/usr/bin/python3"

    argv = helper_sandbox.build_command(
        _req(root, rows=24, cols=80, raw=True, command="echo quoted 'x' \"y\""),
        control_fd=7,
    )
    assert "/run/hellen-pty-helper.py" in argv
    assert "--ro-bind" in argv
    helper_bind = argv.index("/run/hellen-pty-helper.py")
    assert argv[helper_bind - 2 : helper_bind + 1] == [
        "--ro-bind",
        str(PTY_HELPER_PATH),
        "/run/hellen-pty-helper.py",
    ]
    assert "--control-fd" in argv
    assert argv[argv.index("--control-fd") + 1] == "7"
    assert argv[argv.index("--rows") + 1] == "24"
    assert argv[argv.index("--cols") + 1] == "80"
    assert "--raw" in argv
    assert str(fake_script) not in argv
    assert "-qefc" not in argv
    invocation = len(argv) - 1 - argv[::-1].index("/run/hellen-pty-helper.py")
    invocation_tail = argv[invocation - 1 :]
    assert invocation_tail[:4] == [
        "/usr/bin/python3",
        "/run/hellen-pty-helper.py",
        "--control-fd",
        "7",
    ]
    assert invocation_tail[-5:] == [
        "/bin/bash",
        "--noprofile",
        "--norc",
        "-c",
        "echo quoted 'x' \"y\"",
    ]
    helper_sandbox.close()

    script_fallback = BwrapSandbox(
        which=_which("/usr/bin/python3", fake_script),
        pty_helper=tmp_path / "missing-pty-helper.py",
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
        rlimits=SandboxRlimits(),
    )
    assert script_fallback.pty_backend == "script"
    fallback_meta = script_fallback.pty_metadata
    assert fallback_meta["backend"] == "script"
    assert fallback_meta["fallback"] is True
    assert fallback_meta["available"] is True
    assert fallback_meta["degraded"] is False
    assert fallback_meta["helper_available"] is False
    assert script_fallback.pty_script_available is True
    assert any("fallback" in item and "script" in item for item in fallback_meta["warnings"])
    script_argv = script_fallback.build_command(
        _req(root, rows=20, cols=60, raw=True), control_fd=8
    )
    assert str(fake_script) in script_argv
    assert "-qefc" in script_argv
    assert "--control-fd" not in script_argv
    assert "/run/hellen-pty-helper.py" not in script_argv
    inner = script_argv[script_argv.index("-qefc") + 1]
    assert inner.startswith("stty rows 20 cols 60 && stty raw -echo && exec ")
    script_fallback.close()

    none = BwrapSandbox(
        which=lambda name: {
            "bwrap": "/usr/bin/bwrap",
            "bash": "/bin/bash",
            "prlimit": "/usr/bin/prlimit",
        }.get(name),
        pty_helper=tmp_path / "missing-pty-helper.py",
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
        rlimits=SandboxRlimits(),
    )
    assert none.pty_backend == "none"
    none_meta = none.pty_metadata
    assert none_meta["available"] is False
    assert none_meta["degraded"] is True
    assert none_meta["helper_available"] is False
    assert none_meta["script_available"] is False
    assert any("neither pty helper" in item for item in none_meta["warnings"])
    degraded_argv = none.build_command(_req(root))
    assert degraded_argv[-5:] == [
        "/bin/bash",
        "--noprofile",
        "--norc",
        "-c",
        "test -t 1 && echo tty; stty size",
    ]
    none.close()

    danger = BwrapSandbox(
        which=_which("/usr/bin/python3", None),
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
        rlimits=SandboxRlimits(),
        mode=SandboxMode.DANGER_FULL_ACCESS,
        allow_danger_full_access=True,
    )
    danger_argv = danger.build_command(
        _req(root, rows=12, cols=34, mode=SandboxMode.DANGER_FULL_ACCESS),
        control_fd=9,
    )
    assert danger_argv[:2] == ["/usr/bin/python3", str(PTY_HELPER_PATH)]
    assert "--control-fd" in danger_argv
    assert danger_argv[danger_argv.index("--control-fd") + 1] == "9"
    assert "--rows" in danger_argv
    assert "--rows" in danger_argv and danger_argv[danger_argv.index("--rows") + 1] == "12"
    danger.close()


def test_real_bwrap_helper_pty_tty_initial_geometry_raw_landlock_seccomp(
    tmp_path: Path,
) -> None:
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox(landlock="required", rlimits=SandboxRlimits())
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable: {sandbox.last_probe_error}")
    try:
        assert sandbox.pty_backend == "helper"
        assert sandbox.landlock_enabled is True
        assert sandbox.seccomp_enabled is True
        result = asyncio.run(
            sandbox.run(
                _req(
                    root,
                    command=(
                        "test -t 0 && test -t 1 && test -t 2 && "
                        "tty; stty size; echo ok > out.txt && cat out.txt"
                    ),
                    rows=24,
                    cols=80,
                )
            )
        )
        if result.exit_code != 0 and "sandbox" in result.stderr.lower():
            pytest.skip(f"bwrap not usable: {result.stderr}")
        assert result.exit_code == 0, result.stderr
        assert "/dev/pts/" in result.stdout
        assert "24 80" in result.stdout
        assert "ok" in result.stdout
        assert (root / "out.txt").read_text(encoding="utf-8").strip() == "ok"

        raw = asyncio.run(sandbox.run(_req(root, command="stty -a", rows=30, cols=90, raw=True)))
        assert raw.exit_code == 0, raw.stderr
        assert "-icanon" in raw.stdout
        assert "-echo" in raw.stdout
        assert "rows 30" in raw.stdout
        assert "columns 90" in raw.stdout
    finally:
        sandbox.close()


def test_real_bwrap_control_fd_ping_resize_termios_and_invalid_fds(
    tmp_path: Path,
) -> None:
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox(landlock="required", rlimits=SandboxRlimits())
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable: {sandbox.last_probe_error}")
    try:
        assert sandbox.pty_backend == "helper"
        parent, child = socket.socketpair()
        chunks: list[str] = []

        async def scenario() -> SandboxResult:
            return await sandbox.run_stream(
                _req(
                    root,
                    command="stty size; sleep 0.8; stty size; stty -a",
                ),
                on_output=lambda _stream, text: chunks.append(text),
                control_fd=child.fileno(),
            )

        async def main() -> None:
            task = asyncio.create_task(scenario())
            deadline = asyncio.get_running_loop().time() + 2.0
            while asyncio.get_running_loop().time() < deadline and "24 80" not in "".join(chunks):
                await asyncio.sleep(0.02)
            assert "24 80" in "".join(chunks)
            parent.settimeout(2.0)
            parent.sendall(b'{"op":"ping"}\n')
            ping = json.loads(parent.recv(4096).decode().strip())
            assert ping == {"ok": True, "op": "ping", "pong": True}
            parent.sendall(b'{"op":"resize","rows":40,"cols":120}\n')
            resized = json.loads(parent.recv(4096).decode().strip())
            assert resized == {
                "ok": True,
                "op": "resize",
                "rows": 40,
                "cols": 120,
            }
            parent.sendall(b'{"op":"termios","raw":true,"echo":false,"canonical":false}\n')
            termios = json.loads(parent.recv(4096).decode().strip())
            assert termios["ok"] is True
            assert termios["is_raw"] is True
            result = await task
            assert result.exit_code == 0, result.stderr
            stdout = "".join(chunks)
            assert "24 80" in stdout
            assert "40 120" in stdout
            assert "-icanon" in stdout
            assert "-echo" in stdout

        asyncio.run(main())
        parent.close()
        child.close()

        parent2, child2 = socket.socketpair()
        try:

            async def bad_control() -> None:
                await sandbox.run_stream(
                    _req(root, command="sleep 1"),
                    on_output=lambda _s, _t: None,
                    control_fd=999999,
                )

            with pytest.raises(ValueError, match="control_fd"):
                asyncio.run(bad_control())

            async def closed_control() -> None:
                read_fd, write_fd = os.pipe()
                os.close(read_fd)
                os.close(write_fd)
                await sandbox.run_stream(
                    _req(root, command="sleep 1"),
                    on_output=lambda _s, _t: None,
                    control_fd=read_fd,
                )

            with pytest.raises(ValueError, match="control_fd"):
                asyncio.run(closed_control())

            async def non_pty_control() -> None:
                await sandbox.run_stream(
                    _req(root, pty=False, command="sleep 1", rows=None, cols=None),
                    on_output=lambda _s, _t: None,
                    control_fd=parent2.fileno(),
                )

            with pytest.raises(ValueError, match="requires pty=True"):
                asyncio.run(non_pty_control())
        finally:
            for sock in (parent2, child2):
                with contextlib.suppress(OSError):
                    sock.close()
    finally:
        sandbox.close()


async def test_real_bwrap_job_manager_resize_termios_cat_eof_and_tools(
    tmp_path: Path,
) -> None:
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox(landlock="required", rlimits=SandboxRlimits())
    if not sandbox.available() or not sandbox.probe() or sandbox.pty_backend != "helper":
        sandbox.close()
        pytest.skip("bwrap/pty helper unavailable")
    tool = ShellJobsTool(sandbox=sandbox, root=root)
    ctx = _context(root)
    names = {spec.name for spec in tool.manifest.specs}
    assert {"shell.job_resize", "shell.job_termios"} <= names
    try:
        started = await _execute(
            tool,
            "shell.job_start",
            {
                "command": "stty size; sleep 0.7; stty size",
                "pty": True,
                "pty_rows": 24,
                "pty_cols": 80,
                "timeout": 5,
            },
            ctx,
        )
        assert started.ok is True
        assert started.output["pty_backend"] == "helper"
        job_id = started.output["job_id"]
        await _wait_stdout(tool, ctx, job_id, "24 80")
        resized = await _execute(
            tool,
            "shell.job_resize",
            {"job_id": job_id, "rows": 40, "cols": 120},
            ctx,
        )
        assert resized.ok is True, resized.error
        assert resized.output["pty_rows"] == 40
        assert resized.output["pty_cols"] == 120
        completed = await _wait_status(tool, ctx, job_id, ShellJobStatus.COMPLETED)
        assert completed.pty_backend == "helper"
        assert completed.pty_rows == 40
        assert completed.pty_cols == 120
        assert completed.stdout.count("24 80") >= 1
        assert "40 120" in completed.stdout

        termios_started = await _execute(
            tool,
            "shell.job_start",
            {
                "command": "stty -a; sleep 0.6; stty -a",
                "pty": True,
                "timeout": 5,
            },
            ctx,
        )
        assert termios_started.ok is True
        termios_id = termios_started.output["job_id"]
        await _wait_status(tool, ctx, termios_id, ShellJobStatus.RUNNING)
        await asyncio.sleep(0.1)
        changed = await _execute(
            tool,
            "shell.job_termios",
            {
                "job_id": termios_id,
                "raw": True,
                "echo": False,
                "canonical": False,
            },
            ctx,
        )
        assert changed.ok is True, changed.error
        assert changed.output["pty_raw"] is True
        termios_done = await _wait_status(tool, ctx, termios_id, ShellJobStatus.COMPLETED)
        assert "-icanon" in termios_done.stdout
        assert "-echo" in termios_done.stdout
        assert termios_done.pty_raw is True

        cat_started = await _execute(
            tool,
            "shell.job_start",
            {
                "command": "cat",
                "pty": True,
                "pty_rows": 24,
                "pty_cols": 80,
                "interactive_stdin": True,
                "timeout": 5,
            },
            ctx,
        )
        assert cat_started.ok is True
        cat_id = cat_started.output["job_id"]
        await _wait_status(tool, ctx, cat_id, ShellJobStatus.RUNNING)
        await asyncio.sleep(0.1)
        assert (
            await _execute(
                tool,
                "shell.job_input",
                {"job_id": cat_id, "data": "helper-hello\n", "eof": True},
                ctx,
            )
        ).ok is True
        cat_done = await _wait_status(tool, ctx, cat_id, ShellJobStatus.COMPLETED)
        assert cat_done.exit_code == 0, cat_done.stderr
        assert "helper-hello" in cat_done.stdout
        assert cat_done.stdin_open is False

        # Tool validation/ownership/control closed after completion.
        for bad in (
            {"job_id": cat_id, "rows": 0, "cols": 80},
            {"job_id": cat_id, "rows": 24, "cols": 1001},
            {"job_id": cat_id, "rows": True, "cols": 80},
        ):
            result = await _execute(tool, "shell.job_resize", bad, ctx)
            assert result.ok is False
            assert result.error_code == "invalid_arguments"
        missing = await _execute(
            tool,
            "shell.job_resize",
            {"job_id": "job_missing", "rows": 24, "cols": 80},
            ctx,
        )
        assert missing.ok is False
        assert missing.error_code == "not_found"
        closed = await _execute(
            tool,
            "shell.job_resize",
            {"job_id": cat_id, "rows": 30, "cols": 90},
            ctx,
        )
        assert closed.ok is False
        assert closed.error_code == "invalid_arguments"
        termios_empty = await _execute(
            tool,
            "shell.job_termios",
            {"job_id": cat_id},
            ctx,
        )
        assert termios_empty.ok is False
        assert termios_empty.error_code == "invalid_arguments"
        wrong_owner = await tool.manager.resize("wrong-session", "shared", cat_id, 30, 90)
        assert wrong_owner is None
        direct_closed = False
        try:
            await tool.manager.resize(cat_id, 30, 90)
        except ValueError:
            direct_closed = True
        assert direct_closed is True
    finally:
        await tool.close()


async def test_real_bwrap_job_timeout_kill_cleanup_and_script_fallback(
    tmp_path: Path,
) -> None:
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox(landlock="required", rlimits=SandboxRlimits())
    if not sandbox.available() or not sandbox.probe() or sandbox.pty_backend != "helper":
        sandbox.close()
        pytest.skip("bwrap/pty helper unavailable")
    manager = JobManager(root, sandbox=sandbox)
    try:
        timeout_marker = f"pty-timeout-marker-{os.getpid()}-{id(manager)}"
        timed = await manager.start(
            "s",
            "shared",
            f"bash -c 'sleep 10' {timeout_marker}",
            pty=True,
            pty_rows=24,
            pty_cols=80,
            timeout_s=1.0,
        )
        for _ in range(100):
            if _marker_processes(timeout_marker):
                break
            await asyncio.sleep(0.02)
        deadline = asyncio.get_running_loop().time() + 4.0
        final = manager.get("s", "shared", timed.id)
        while (
            final is not None
            and final.status is ShellJobStatus.RUNNING
            and asyncio.get_running_loop().time() < deadline
        ):
            await asyncio.sleep(0.02)
            final = manager.get("s", "shared", timed.id)
        assert final is not None
        assert final.status is ShellJobStatus.FAILED
        assert final.timed_out is True
        assert final.stdin_open is False
        await _wait_marker_gone(timeout_marker)

        kill_marker = f"pty-kill-marker-{os.getpid()}-{id(manager)}"
        killed_start = await manager.start(
            "s",
            "shared",
            f"bash -c 'sleep 10' {kill_marker}",
            pty=True,
            pty_rows=24,
            pty_cols=80,
            interactive_stdin=True,
            timeout_s=10,
        )
        for _ in range(100):
            if _marker_processes(kill_marker):
                break
            await asyncio.sleep(0.02)
        assert _marker_processes(kill_marker)
        killed = await manager.kill("s", "shared", killed_start.id)
        assert killed is not None
        assert killed.status is ShellJobStatus.KILLED
        assert killed.stdin_open is False
        await _wait_marker_gone(kill_marker)
        resize_closed = False
        try:
            await manager.resize("s", "shared", killed_start.id, 30, 90)
        except ValueError:
            resize_closed = True
        assert resize_closed is True
    finally:
        await manager.close()
        sandbox.close()

    # Real script fallback when the helper is unavailable but script exists.
    script_sandbox = BwrapSandbox(
        pty_helper=tmp_path / "missing-pty-helper.py",
        landlock="required",
        rlimits=SandboxRlimits(),
    )
    if not script_sandbox.available() or not script_sandbox.probe():
        script_sandbox.close()
        pytest.skip(f"bwrap unavailable for script fallback: {script_sandbox.last_probe_error}")
    if script_sandbox.pty_backend != "script":
        script_sandbox.close()
        pytest.skip("util-linux script unavailable for fallback")
    try:
        assert script_sandbox.pty_metadata["fallback"] is True
        res = await script_sandbox.run(
            _req(root, rows=20, cols=60, command="test -t 1 && echo tty; stty size")
        )
        assert res.exit_code == 0, res.stderr
        assert "tty" in res.stdout
        assert "20 60" in res.stdout
    finally:
        script_sandbox.close()


def test_pty_helper_direct_invalid_control_fd_and_args(tmp_path: Path) -> None:
    helper = str(PTY_HELPER_PATH)
    completed = subprocess.run(
        [sys.executable, helper, "--control-fd", "9999", "--", "/bin/true"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 2
    assert "control-fd" in completed.stderr

    bad_rows = subprocess.run(
        [sys.executable, helper, "--rows", "0", "--", "/bin/true"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_rows.returncode == 2
    assert "rows" in bad_rows.stderr

    missing_command = subprocess.run(
        [sys.executable, helper, "--rows", "24"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_command.returncode == 2
    assert "command" in missing_command.stderr


def test_shell_exec_pty_metadata_reports_helper_backend_effective(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    sandbox = BwrapSandbox(landlock="required", seccomp=False, rlimits=SandboxRlimits())
    if not sandbox.available() or not sandbox.probe() or sandbox.pty_backend != "helper":
        sandbox.close()
        pytest.skip("bwrap/pty helper unavailable")
    tool = ShellExecTool(root, sandbox=sandbox)
    try:
        result = asyncio.run(
            _execute(
                tool,
                "shell.exec",
                {
                    "command": "test -t 1 && stty size",
                    "pty": True,
                    "pty_rows": 22,
                    "pty_cols": 77,
                    "timeout": 5,
                },
                _context(root),
            )
        )
        assert result.ok is True, result.error
        assert "22 77" in result.output["stdout"]
        assert result.output["pty_requested"] is True
        assert result.output["pty_effective"] is True
        assert result.output["pty_degraded"] is False
        assert result.output["pty_rows"] == 22
        assert result.output["pty_cols"] == 77
    finally:
        sandbox.close()
