"""tau/beta: initial PTY geometry/raw options for sandbox shell tools."""

from __future__ import annotations

import asyncio
import shlex
import shutil
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.builtin_tools import ShellExecTool
from hellen_harness.beta.public.sandbox import (
    BwrapSandbox,
    SandboxBackend,
    SandboxCommand,
    SandboxMode,
    SandboxResult,
    SandboxRlimits,
    minimal_sandbox_env,
)
from hellen_harness.beta.public.shell_jobs import (
    ShellJobStatus,
    ShellJobsTool,
)
from hellen_harness.psi.contracts.alpha import SessionId, ToolCall, ToolContext
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


class FakeSandbox(SandboxBackend):
    def __init__(self, result: SandboxResult | None = None) -> None:
        self._result = result or SandboxResult(exit_code=0, stdout="ok")
        self.calls: list[SandboxCommand] = []

    def available(self) -> bool:
        return True

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.calls.append(request)
        return self._result


class FakeStreamingSandbox:
    supports_job_streaming = True

    def __init__(self) -> None:
        self.requests: list[SandboxCommand] = []
        self.queues: list[asyncio.Queue[str | None] | None] = []

    def available(self) -> bool:
        return True

    async def run_stream(
        self,
        request: SandboxCommand,
        *,
        on_output: Any,
        stdin_queue: asyncio.Queue[str | None] | None = None,
    ) -> SandboxResult:
        self.requests.append(request)
        self.queues.append(stdin_queue)
        if stdin_queue is None:
            return SandboxResult(exit_code=0, stdout="")
        while True:
            item = await stdin_queue.get()
            if item is None:
                break
            on_output("stdout", str(item))
        return SandboxResult(exit_code=0, stdout="")

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.requests.append(request)
        return SandboxResult(exit_code=0, stdout="non-stream")


def _context(root: Path, *, session: str = "s-pty-opts") -> ToolContext:
    return ToolContext(
        scopes=frozenset({"shell.exec", "shell.jobs"}),
        session_id=SessionId(session),
        cwd=str(root),
        metadata={},
    )


def _dispatcher(tool: Any) -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate(),
    )


async def _execute(
    tool: Any,
    name: str,
    arguments: dict[str, Any],
    context: ToolContext,
) -> Any:
    return await _dispatcher(tool).execute(
        ToolCall(id="pty-opt", name=name, arguments=arguments),
        context,
    )


async def _wait_status(
    tool: ShellJobsTool,
    context: ToolContext,
    job_id: str,
    status: ShellJobStatus,
    *,
    timeout: float = 3.0,
) -> Any:
    session = context.session_id or SessionId("default")
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = tool.manager.get(session, "shared", job_id)
        if job is not None and job.status is status:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} did not reach {status}")


async def _wait_stdout(
    tool: ShellJobsTool,
    context: ToolContext,
    job_id: str,
    needle: str,
    *,
    timeout: float = 3.0,
) -> Any:
    session = context.session_id or SessionId("default")
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = tool.manager.get(session, "shared", job_id)
        if job is not None and needle in job.stdout:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(f"job {job_id} stdout missing {needle!r}")


def _fake_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake-script"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    script.chmod(0o755)
    return script


def _which_with(script: Path) -> Any:
    mapping = {
        "bwrap": "/usr/bin/bwrap",
        "bash": "/bin/bash",
        "prlimit": "/usr/bin/prlimit",
        "python3": "/usr/bin/python3",
        "script": str(script),
    }
    return lambda name: mapping.get(name)


def _command(
    root: Path,
    *,
    pty: bool = True,
    rows: int | None = None,
    cols: int | None = None,
    raw: bool = False,
    command: str = "echo ok",
    mode: SandboxMode | None = None,
) -> SandboxCommand:
    return SandboxCommand(
        command=command,
        cwd=root,
        root=root,
        env=minimal_sandbox_env(),
        timeout_s=5.0,
        max_output_bytes=4096,
        pty=pty,
        pty_rows=rows,
        pty_cols=cols,
        pty_raw=raw,
        mode=mode,
    )


def test_sandbox_command_pty_geometry_and_raw_validation() -> None:
    root = Path("/tmp")
    valid = _command(root, rows=1, cols=1000, raw=True)
    assert (valid.pty_rows, valid.pty_cols, valid.pty_raw) == (1, 1000, True)
    assert _command(root, rows=24).pty_cols is None
    assert _command(root, cols=80).pty_rows is None

    for kwargs in (
        {"pty": False, "rows": 24},
        {"pty": False, "cols": 80},
        {"pty": False, "raw": True},
        {"pty": True, "rows": 0},
        {"pty": True, "rows": 1001},
        {"pty": True, "rows": -1},
        {"pty": True, "rows": True},
        {"pty": True, "rows": 24.5},
        {"pty": True, "cols": 0},
        {"pty": True, "cols": 1001},
        {"pty": True, "cols": False},
        {"pty": True, "raw": "yes"},
    ):
        values: dict[str, Any] = {
            "pty": True,
            "rows": None,
            "cols": None,
            "raw": False,
        }
        values.update(kwargs)
        with pytest.raises(ValueError):
            _command(
                root,
                pty=values["pty"],
                rows=values["rows"],
                cols=values["cols"],
                raw=values["raw"],
            )


def test_bwrap_pty_wrapper_applies_stty_geometry_raw_and_quoting(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    fake_script = _fake_script(tmp_path)
    sandbox = BwrapSandbox(
        which=_which_with(fake_script),
        pty_helper=tmp_path / "missing-pty-helper.py",
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
        rlimits=SandboxRlimits(),
    )
    quoted_command = "printf '%s\\n' \"a b\""
    plain = _command(
        root,
        rows=24,
        cols=80,
        command=quoted_command,
    )
    argv = sandbox.build_command(plain)
    script_index = argv.index(str(fake_script))
    inner = argv[script_index + 2]
    base = shlex.join(["/bin/bash", "--noprofile", "--norc", "-c", quoted_command])
    assert inner == "stty rows 24 cols 80 && exec " + base
    assert "a b" in inner

    raw_argv = sandbox.build_command(_command(root, rows=24, cols=80, raw=True))
    raw_script_index = raw_argv.index(str(fake_script))
    raw_inner = raw_argv[raw_script_index + 2]
    assert raw_inner.startswith("stty rows 24 cols 80 && stty raw -echo && exec ")
    assert raw_argv[raw_script_index + 3] == "/dev/null"

    cols_only = sandbox.build_command(_command(root, cols=80))
    cols_inner = cols_only[cols_only.index(str(fake_script)) + 2]
    assert cols_inner.startswith("stty cols 80 && exec ")

    raw_only = sandbox.build_command(_command(root, raw=True))
    raw_only_inner = raw_only[raw_only.index(str(fake_script)) + 2]
    assert raw_only_inner.startswith("stty raw -echo && exec ")

    # No options keeps previous exact wrapper (no stty).
    no_opts = sandbox.build_command(_command(root))
    no_opts_inner = no_opts[no_opts.index(str(fake_script)) + 2]
    assert no_opts_inner == shlex.join(["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"])

    # Landlock + rlimits and danger mode preserve stty setup.
    landlock = BwrapSandbox(
        which=_which_with(fake_script),
        pty_helper=tmp_path / "missing-pty-helper.py",
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
        landlock=True,
        landlock_checker=True,
    )
    ll_argv = landlock.build_command(_command(root, rows=30, cols=90, raw=True))
    assert ll_argv.count("--write-path") == 2
    helper_sep = [i for i, item in enumerate(ll_argv) if item == "--"][1]
    helper_args = ll_argv[:helper_sep]
    assert "--write-file" in helper_args
    ll_inner = ll_argv[ll_argv.index(str(fake_script)) + 2]
    assert ll_inner.startswith("stty rows 30 cols 90 && stty raw -echo && exec ")
    landlock.close()

    with_rlimits = BwrapSandbox(
        which=_which_with(fake_script),
        pty_helper=tmp_path / "missing-pty-helper.py",
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
    )
    rl_argv = with_rlimits.build_command(_command(root, rows=10, cols=20))
    assert rl_argv.index("/usr/bin/prlimit") < rl_argv.index(str(fake_script))
    with_rlimits.close()

    danger = BwrapSandbox(
        which=_which_with(fake_script),
        pty_helper=tmp_path / "missing-pty-helper.py",
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
        rlimits=SandboxRlimits(),
        mode=SandboxMode.DANGER_FULL_ACCESS,
        allow_danger_full_access=True,
    )
    danger_argv = danger.build_command(
        _command(
            root,
            rows=12,
            cols=34,
            raw=True,
            mode=SandboxMode.DANGER_FULL_ACCESS,
        )
    )
    assert danger_argv[0] == str(fake_script)
    assert danger_argv[2].startswith("stty rows 12 cols 34 && stty raw -echo && exec ")
    danger.close()
    sandbox.close()


async def test_shell_exec_pty_options_schema_args_metadata_and_validation(
    tmp_path: Path,
) -> None:
    schema = ShellExecTool.manifest.specs[0].input_schema
    assert schema["properties"]["pty_rows"]["type"] == "integer"
    assert schema["properties"]["pty_rows"]["minimum"] == 1
    assert schema["properties"]["pty_rows"]["maximum"] == 1000
    assert schema["properties"]["pty_cols"]["type"] == "integer"
    assert schema["properties"]["pty_raw"]["type"] == "boolean"

    sandbox = FakeSandbox()
    tool = ShellExecTool(tmp_path, sandbox=sandbox)
    result = await _execute(
        tool,
        "shell.exec",
        {
            "command": "stty size",
            "pty": True,
            "pty_rows": 24,
            "pty_cols": 80,
            "pty_raw": True,
        },
        _context(tmp_path),
    )
    assert result.ok is True
    request = sandbox.calls[-1]
    assert (request.pty, request.pty_rows, request.pty_cols, request.pty_raw) == (
        True,
        24,
        80,
        True,
    )
    assert result.output["pty_requested"] is True
    assert result.output["pty_rows"] == 24
    assert result.output["pty_cols"] == 80
    assert result.output["pty_raw"] is True

    default_options = await _execute(
        tool,
        "shell.exec",
        {"command": "echo ok", "pty": True},
        _context(tmp_path),
    )
    assert default_options.output["pty_rows"] is None
    assert default_options.output["pty_cols"] is None
    assert default_options.output["pty_raw"] is False
    assert sandbox.calls[-1].pty_rows is None
    assert sandbox.calls[-1].pty_raw is False

    calls_before = len(sandbox.calls)
    invalid = (
        {"command": "x", "pty_rows": 24},
        {"command": "x", "pty_cols": 80},
        {"command": "x", "pty_raw": True},
        {"command": "x", "pty": True, "pty_rows": 0},
        {"command": "x", "pty": True, "pty_rows": 1001},
        {"command": "x", "pty": True, "pty_rows": True},
        {"command": "x", "pty": True, "pty_cols": -1},
        {"command": "x", "pty": True, "pty_raw": "yes"},
    )
    for arguments in invalid:
        direct_error = False
        try:
            await tool.call(arguments, _context(tmp_path))
        except ValueError:
            direct_error = True
        except Exception:
            pass
        result_error = await _execute(tool, "shell.exec", arguments, _context(tmp_path))
        assert result_error.ok is False
        assert result_error.error_code in {"invalid_arguments", "handler_error"}
        if "pty_raw" in arguments and arguments["pty_raw"] == "yes":
            assert direct_error is True
        if "pty_rows" in arguments and arguments["pty_rows"] in (0, 1001, True):
            assert direct_error is True
        if "pty_cols" in arguments and arguments["pty_cols"] == -1:
            assert direct_error is True
        if not arguments.get("pty", False) and any(
            key in arguments for key in ("pty_rows", "pty_cols", "pty_raw")
        ):
            assert direct_error is True
    assert len(sandbox.calls) == calls_before

    # Timeout output still carries safe geometry metadata.
    timeout_tool = ShellExecTool(
        tmp_path,
        sandbox=FakeSandbox(SandboxResult(exit_code=None, timed_out=True, stdout="partial")),
    )
    timed = await _execute(
        timeout_tool,
        "shell.exec",
        {
            "command": "ignored",
            "pty": True,
            "pty_rows": 20,
            "pty_cols": 60,
            "timeout": 0.1,
        },
        _context(tmp_path),
    )
    assert timed.ok is False
    assert timed.error_code == "timeout"
    assert timed.output["pty_rows"] == 20
    assert timed.output["pty_cols"] == 60
    assert timed.output["pty_raw"] is False


async def test_shell_job_pty_options_metadata_interactive_and_validation(
    tmp_path: Path,
) -> None:
    sandbox = FakeStreamingSandbox()
    tool = ShellJobsTool(sandbox=sandbox, root=tmp_path)
    start_schema = next(
        spec for spec in tool.manifest.specs if spec.name == "shell.job_start"
    ).input_schema
    assert start_schema["properties"]["pty_rows"]["minimum"] == 1
    assert start_schema["properties"]["pty_rows"]["maximum"] == 1000
    assert start_schema["properties"]["pty_cols"]["type"] == "integer"
    assert start_schema["properties"]["pty_raw"]["type"] == "boolean"
    ctx = _context(tmp_path)
    started = await _execute(
        tool,
        "shell.job_start",
        {
            "command": "cat",
            "pty": True,
            "pty_rows": 24,
            "pty_cols": 80,
            "pty_raw": True,
            "interactive_stdin": True,
            "timeout": 5,
        },
        ctx,
    )
    assert started.ok is True
    assert started.output["pty"] is True
    assert started.output["pty_rows"] == 24
    assert started.output["pty_cols"] == 80
    assert started.output["pty_raw"] is True
    job_id = started.output["job_id"]
    await _wait_status(tool, ctx, job_id, ShellJobStatus.RUNNING)
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline and not sandbox.requests:
        await asyncio.sleep(0.01)
    request = sandbox.requests[0]
    assert (request.pty, request.pty_rows, request.pty_cols, request.pty_raw) == (
        True,
        24,
        80,
        True,
    )
    assert (
        await _execute(tool, "shell.job_input", {"job_id": job_id, "data": "x\n"}, ctx)
    ).ok is True
    await _wait_stdout(tool, ctx, job_id, "x\n")
    assert (
        await _execute(
            tool,
            "shell.job_input",
            {"job_id": job_id, "eof": True},
            ctx,
        )
    ).ok is True
    completed = await _wait_status(tool, ctx, job_id, ShellJobStatus.COMPLETED)
    assert completed.pty_rows == 24
    assert completed.pty_cols == 80
    assert completed.pty_raw is True
    assert completed.to_dict()["pty_rows"] == 24
    assert completed.to_dict()["pty_raw"] is True

    invalid = (
        {"command": "x", "pty_rows": 24},
        {"command": "x", "pty_raw": True},
        {"command": "x", "pty": True, "pty_rows": 0},
        {"command": "x", "pty": True, "pty_rows": 1001},
        {"command": "x", "pty": True, "pty_cols": True},
        {"command": "x", "pty": True, "pty_raw": "yes"},
    )
    for arguments in invalid:
        result = await _execute(tool, "shell.job_start", arguments, ctx)
        assert result.ok is False
        assert result.error_code == "invalid_arguments"
        with pytest.raises(ValueError):
            await tool.manager.start(
                "s1",
                "shared",
                "x",
                pty=arguments.get("pty", False),  # type: ignore[arg-type]
                pty_rows=arguments.get("pty_rows"),  # type: ignore[arg-type]
                pty_cols=arguments.get("pty_cols"),  # type: ignore[arg-type]
                pty_raw=arguments.get("pty_raw", False),  # type: ignore[arg-type]
            )
    await tool.close()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_real_bwrap_pty_geometry_raw_quote_and_interactive_smoke(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox(
        landlock="required",
        seccomp=False,
        rlimits=SandboxRlimits(),
    )
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable: {sandbox.last_probe_error}")
    if not sandbox.pty_available:
        pytest.skip("util-linux script unavailable")
    tool = ShellExecTool(root, sandbox=sandbox)
    try:
        sized = await _execute(
            tool,
            "shell.exec",
            {
                "command": "stty size",
                "pty": True,
                "pty_rows": 24,
                "pty_cols": 80,
                "timeout": 5,
            },
            _context(root),
        )
        if sized.error_code == "sandbox_unavailable":
            pytest.skip(f"bwrap not usable: {sized.error}")
        assert sized.ok is True, sized.error
        assert sized.output["stdout"].strip() == "24 80"
        assert sized.output["pty_rows"] == 24
        assert sized.output["pty_cols"] == 80
        assert sized.output["pty_raw"] is False

        raw_result = await _execute(
            tool,
            "shell.exec",
            {
                "command": "stty size; stty -a",
                "pty": True,
                "pty_rows": 33,
                "pty_cols": 111,
                "pty_raw": True,
                "timeout": 5,
            },
            _context(root),
        )
        assert raw_result.ok is True, raw_result.error
        raw_stdout = raw_result.output["stdout"]
        assert "33 111" in raw_stdout
        assert "-icanon" in raw_stdout
        assert "-echo" in raw_stdout
        assert raw_result.output["pty_raw"] is True

        quoted = await _execute(
            tool,
            "shell.exec",
            {
                "command": "printf '%s\\n' \"a b\"",
                "pty": True,
                "pty_rows": 20,
                "pty_cols": 70,
                "timeout": 5,
            },
            _context(root),
        )
        assert quoted.ok is True, quoted.error
        assert "a b" in quoted.output["stdout"]

        timed = await _execute(
            tool,
            "shell.exec",
            {
                "command": "sleep 5",
                "pty": True,
                "pty_rows": 20,
                "pty_cols": 70,
                "pty_raw": True,
                "timeout": 0.25,
            },
            _context(root),
        )
        assert timed.ok is False
        assert timed.error_code == "timeout"
        assert timed.output["pty_rows"] == 20
        assert timed.output["pty_cols"] == 70
        assert timed.output["pty_raw"] is True
    finally:
        sandbox.close()

    # Interactive job with geometry+raw.
    sandbox2 = BwrapSandbox(
        landlock="required",
        seccomp=False,
        rlimits=SandboxRlimits(),
    )
    if not sandbox2.available() or not sandbox2.probe() or not sandbox2.pty_available:
        sandbox2.close()
        pytest.skip("bwrap/script unavailable for interactive PTY job")
    jobs = ShellJobsTool(sandbox=sandbox2, root=root)
    ctx = _context(root, session="real-pty-opts")
    try:
        started = await _execute(
            jobs,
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
        assert started.ok is True
        job_id = started.output["job_id"]
        await _wait_status(jobs, ctx, job_id, ShellJobStatus.RUNNING)
        assert (
            await _execute(
                jobs,
                "shell.job_input",
                {"job_id": job_id, "data": "raw-привет\n", "eof": True},
                ctx,
            )
        ).ok is True
        completed = await _wait_status(jobs, ctx, job_id, ShellJobStatus.COMPLETED)
        assert completed.exit_code == 0, completed.stderr
        assert "raw-привет" in completed.stdout
        assert completed.pty_rows == 24
        assert completed.pty_cols == 80
        assert completed.pty_raw is False
        assert completed.stdin_open is False
    finally:
        await jobs.close()
