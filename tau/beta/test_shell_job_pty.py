"""tau/beta: basic PTY mode for sandbox shell jobs (util-linux script)."""

from __future__ import annotations

import asyncio
import shlex
import shutil
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.sandbox import (
    BwrapSandbox,
    SandboxCommand,
    SandboxMode,
    SandboxResult,
    SandboxRlimits,
    minimal_sandbox_env,
)
from hellen_harness.beta.public.shell_jobs import (
    JobManager,
    ShellJob,
    ShellJobStatus,
    ShellJobsTool,
)
from hellen_harness.psi.contracts.alpha import DynOwner, SessionId, ToolCall, ToolContext
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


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
            if request.stdin is not None:
                on_output("stdout", request.stdin)
            return SandboxResult(exit_code=0, stdout="")
        chunks: list[str] = []
        while True:
            item = await stdin_queue.get()
            if item is None:
                break
            chunks.append(item)
            on_output("stdout", item)
        return SandboxResult(exit_code=0, stdout="")

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.requests.append(request)
        return SandboxResult(exit_code=0, stdout="non-stream")


def _context(root: Path, *, session: str = "s-pty") -> ToolContext:
    return ToolContext(
        scopes=frozenset({"shell.jobs"}),
        session_id=SessionId(session),
        cwd=str(root),
        metadata={},
    )


def _dispatcher(tool: ShellJobsTool) -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate(),
    )


async def _execute(
    tool: ShellJobsTool,
    name: str,
    arguments: dict[str, Any],
    context: ToolContext,
) -> Any:
    return await _dispatcher(tool).execute(
        ToolCall(id="pty-call", name=name, arguments=arguments),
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
    raise AssertionError(f"job {job_id} stdout did not contain {needle!r}")


def _request(
    root: Path,
    *,
    pty: bool = False,
    command: str = "echo ok",
    mode: SandboxMode | None = None,
    stdin: str | None = None,
) -> SandboxCommand:
    return SandboxCommand(
        command=command,
        cwd=root,
        root=root,
        env=minimal_sandbox_env(),
        timeout_s=5.0,
        max_output_bytes=4096,
        mode=mode,
        stdin=stdin,
        pty=pty,
    )


def _fake_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake-script"
    script.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    script.chmod(0o755)
    return script


def _which_with(script: Path | None, *, python3: str = "/usr/bin/python3") -> Any:
    mapping: dict[str, str] = {
        "bwrap": "/usr/bin/bwrap",
        "bash": "/bin/bash",
        "prlimit": "/usr/bin/prlimit",
        "python3": python3,
    }
    if script is not None:
        mapping["script"] = str(script)

    def which(name: str) -> str | None:
        return mapping.get(name)

    return which


def _which_no_script(executable: str) -> Any:
    mapping = {
        executable: executable,
        "bash": "/bin/bash",
    }

    def which(name: str) -> str | None:
        return mapping.get(name)

    return which


def test_sandbox_command_pty_validation_and_default_false() -> None:
    root = Path("/tmp")
    assert _request(root).pty is False
    assert _request(root, pty=True).pty is True
    with pytest.raises(ValueError):
        _request(root, pty="yes")  # type: ignore[arg-type]


def test_bwrap_build_command_pty_wraps_script_and_preserves_landlock_rlimits(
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
    assert sandbox.pty_available is True
    assert sandbox.pty_degraded is False
    plain = sandbox.build_command(_request(root))
    assert str(fake_script) not in plain
    assert "-qefc" not in plain
    assert plain[-5:] == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]

    pty_argv = sandbox.build_command(_request(root, pty=True, command="test -t 1"))
    script_index = pty_argv.index(str(fake_script))
    assert pty_argv[script_index + 1 : script_index + 3] == ["-qefc", pty_argv[script_index + 2]]
    inner = pty_argv[script_index + 2]
    assert inner == shlex.join(["/bin/bash", "--noprofile", "--norc", "-c", "test -t 1"])
    assert pty_argv[script_index + 3 : script_index + 5] == ["/dev/null", "--"] or (
        pty_argv[script_index + 3] == "/dev/null"
    )
    assert pty_argv[-1] == "/dev/null"
    assert pty_argv[0] == "/usr/bin/bwrap"
    assert "--ro-bind" in pty_argv and "--proc" in pty_argv
    assert sandbox.pty_metadata["available"] is True
    assert sandbox.pty_metadata["degraded"] is False
    assert sandbox.hardening_metadata["pty"]["available"] is True
    sandbox.close()

    landlock = BwrapSandbox(
        which=_which_with(fake_script),
        pty_helper=tmp_path / "missing-pty-helper.py",
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
        rlimits=SandboxRlimits(),
        landlock=True,
        landlock_checker=True,
    )
    ll_argv = landlock.build_command(_request(root, pty=True, command="echo pty"))
    helper_sep = [i for i, item in enumerate(ll_argv) if item == "--"][1]
    helper_args = ll_argv[:helper_sep]
    assert helper_args.count("--write-path") == 2
    assert "--write-file" in helper_args
    null_file = helper_args.index("--write-file")
    assert helper_args[null_file + 1] == "/dev/null"
    pts_file = helper_args.index("--write-file", null_file + 1)
    assert helper_args[pts_file + 1] == "/dev/pts"
    assert landlock.landlock_metadata["allowed_write_paths"] == [str(root.resolve()), "/tmp"]
    assert landlock.landlock_metadata["allowed_write_files"] == [
        "/dev/null",
        "/dev/pts",
        "/dev/ptmx",
    ]
    assert str(fake_script) in ll_argv[helper_sep + 1 :]
    landlock.close()

    with_rlimits = BwrapSandbox(
        which=_which_with(fake_script),
        pty_helper=tmp_path / "missing-pty-helper.py",
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
    )
    rl_argv = with_rlimits.build_command(_request(root, pty=True))
    assert rl_argv.index("/usr/bin/prlimit") < rl_argv.index(str(fake_script))
    assert rl_argv[-1] == "/dev/null"
    with_rlimits.close()


def test_bwrap_build_command_pty_danger_and_missing_script_fallback(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    fake_script = _fake_script(tmp_path)
    danger = BwrapSandbox(
        which=_which_with(fake_script),
        pty_helper=tmp_path / "missing-pty-helper.py",
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
        rlimits=SandboxRlimits(),
        mode=SandboxMode.DANGER_FULL_ACCESS,
        allow_danger_full_access=True,
    )
    plain_danger = danger.build_command(_request(root, mode=SandboxMode.DANGER_FULL_ACCESS))
    assert plain_danger == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]
    pty_danger = danger.build_command(
        _request(root, pty=True, mode=SandboxMode.DANGER_FULL_ACCESS, command="echo danger-pty")
    )
    assert pty_danger[0] == str(fake_script)
    assert pty_danger[1] == "-qefc"
    assert pty_danger[-1] == "/dev/null"
    assert "echo danger-pty" in pty_danger[2]
    danger.close()

    missing = BwrapSandbox(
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
    argv = missing.build_command(_request(root, pty=True))
    assert "-qefc" not in argv
    assert argv[-5:] == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]
    assert missing.pty_available is False
    assert missing.pty_degraded is True
    assert any("pty" in warning for warning in missing.pty_warnings)
    assert any("pty" in warning for warning in missing.hardening_warnings)
    assert missing.hardening_metadata["pty"]["degraded"] is True
    assert missing.pty_metadata["available"] is False
    missing.close()


async def test_bwrap_script_missing_job_fallback_runs_without_pty(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    bwrap_script = tmp_path / "fake-bwrap"
    bwrap_script.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        '  *" /bin/true "*) exit 0;;\n'
        "esac\n"
        'for arg in "$@"; do last="$arg"; done\n'
        'exec /bin/bash -c "$last"\n',
        encoding="utf-8",
    )
    bwrap_script.chmod(0o755)
    sandbox = BwrapSandbox(
        executable=str(bwrap_script),
        which=_which_no_script(str(bwrap_script)),
        seccomp=False,
        rlimits=SandboxRlimits(),
        landlock="off",
    )
    assert sandbox.probe() is True
    tool = ShellJobsTool(sandbox=sandbox, root=root)
    ctx = _context(root, session="fallback")
    try:
        started = await _execute(
            tool,
            "shell.job_start",
            {
                "command": "test -t 1 && echo tty || echo no-tty",
                "pty": True,
                "timeout": 5,
            },
            ctx,
        )
        assert started.ok is True
        assert started.output["pty"] is True
        completed = await _wait_status(
            tool, ctx, started.output["job_id"], ShellJobStatus.COMPLETED
        )
        assert completed.exit_code == 0
        assert completed.stdout.strip() == "no-tty"
        assert completed.pty is True
        assert tool.manager._sandbox is sandbox  # noqa: SLF001
    finally:
        await tool.close()


async def test_job_manager_tool_pty_metadata_interactive_and_validation(
    tmp_path: Path,
) -> None:
    sandbox = FakeStreamingSandbox()
    manager = JobManager(tmp_path, sandbox=sandbox)
    default_job = await manager.start("s1", "shared", "printf default")
    assert default_job.pty is False
    assert default_job.to_dict()["pty"] is False
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline and not sandbox.requests:
        await asyncio.sleep(0.01)
    assert sandbox.requests[0].pty is False
    await manager.close()

    sandbox2 = FakeStreamingSandbox()
    tool = ShellJobsTool(sandbox=sandbox2, root=tmp_path)
    specs = {spec.name: spec for spec in tool.manifest.specs}
    assert specs["shell.job_start"].input_schema["properties"]["pty"]["type"] == "boolean"
    ctx = _context(tmp_path)
    started = await _execute(
        tool,
        "shell.job_start",
        {
            "command": "cat",
            "pty": True,
            "interactive_stdin": True,
            "timeout": 5,
        },
        ctx,
    )
    assert started.ok is True
    assert started.output["pty"] is True
    assert started.output["has_stdin"] is True
    assert started.output["stdin_open"] is True
    job_id = started.output["job_id"]
    await _wait_status(tool, ctx, job_id, ShellJobStatus.RUNNING)
    # Wait for streaming task to register request/queue.
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline and not sandbox2.queues:
        await asyncio.sleep(0.01)
    assert sandbox2.requests[0].pty is True
    assert sandbox2.requests[0].stdin is None
    assert sandbox2.queues[0] is not None
    assert (
        await _execute(tool, "shell.job_input", {"job_id": job_id, "data": "pty-in\n"}, ctx)
    ).ok is True
    await _wait_stdout(tool, ctx, job_id, "pty-in\n")
    closed = await _execute(
        tool,
        "shell.job_input",
        {"job_id": job_id, "data": "bye\n", "eof": True},
        ctx,
    )
    assert closed.ok is True
    assert closed.output["stdin_open"] is False
    assert closed.output["pty"] is True
    completed = await _wait_status(tool, ctx, job_id, ShellJobStatus.COMPLETED)
    assert completed.pty is True
    assert completed.to_dict()["pty"] is True
    assert completed.stdout == "pty-in\nbye\n"

    for bad in ("yes", 1, ["true"]):
        result = await _execute(
            tool,
            "shell.job_start",
            {"command": "echo x", "pty": bad},
            ctx,
        )
        assert result.ok is False
        assert result.error_code == "invalid_arguments"
    with pytest.raises(ValueError):
        await tool.manager.start("s1", "shared", "echo x", pty="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ShellJob(
            id="job_x",
            session_id=SessionId("s1"),
            owner=DynOwner.SHARED,
            command="x",
            cwd="/tmp",
            status=ShellJobStatus.COMPLETED,
            pty="yes",  # type: ignore[arg-type]
        )
    await tool.close()


async def test_job_manager_pty_timeout_and_kill_cleanup(tmp_path: Path) -> None:
    stream_sandbox = FakeStreamingSandbox()
    timeout_manager = JobManager(tmp_path, sandbox=stream_sandbox)
    timed = await timeout_manager.start(
        "s1",
        "shared",
        "cat",
        pty=True,
        interactive_stdin=True,
        timeout_s=0.15,
    )
    assert timed.pty is True
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline:
        job = timeout_manager.get("s1", "shared", timed.id)
        if job is not None and job.status is ShellJobStatus.FAILED:
            break
        await asyncio.sleep(0.02)
    final = timeout_manager.get("s1", "shared", timed.id)
    assert final is not None
    assert final.pty is True
    assert final.timed_out is True
    assert final.stdin_open is False
    assert stream_sandbox.requests[0].pty is True
    await timeout_manager.close()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_real_bwrap_pty_smoke_if_available(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox(landlock="required", seccomp=False, rlimits=SandboxRlimits())
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable: {sandbox.last_probe_error}")
    if not sandbox.pty_available:
        pytest.skip("util-linux script unavailable")
    try:
        pty_result = await sandbox.run(
            _request(
                root,
                pty=True,
                command="test -t 1 && echo tty || echo no-tty",
            )
        )
        assert pty_result.exit_code == 0, pty_result.stderr
        assert "tty\r\n" in pty_result.stdout
        assert "no-tty" not in pty_result.stdout
        plain_result = await sandbox.run(
            _request(
                root,
                pty=False,
                command="test -t 1 && echo tty || echo no-tty",
            )
        )
        assert plain_result.exit_code == 0, plain_result.stderr
        assert "no-tty" in plain_result.stdout
        # Workspace writes still allowed under Landlock with PTY.
        write_result = await sandbox.run(
            _request(root, pty=True, command="echo written > out.txt && cat out.txt")
        )
        assert write_result.exit_code == 0, write_result.stderr
        assert "written" in write_result.stdout
        assert (root / "out.txt").read_text(encoding="utf-8").strip() == "written"
        # One-shot stdin with PTY.
        one_shot = await sandbox.run(_request(root, pty=True, command="cat", stdin="hello\n"))
        assert one_shot.exit_code == 0, one_shot.stderr
        assert "hello" in one_shot.stdout
        # Timeout cleanup with explicit short timeout.
        timed_req = SandboxCommand(
            command="sleep 5",
            cwd=root,
            root=root,
            env=minimal_sandbox_env(),
            timeout_s=0.25,
            max_output_bytes=4096,
            pty=True,
        )
        timed = await sandbox.run(timed_req)
        assert timed.timed_out is True
        assert timed.exit_code is None
    finally:
        sandbox.close()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_real_bwrap_pty_interactive_cat_job_smoke_if_available(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox(landlock="required", seccomp=False, rlimits=SandboxRlimits())
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable: {sandbox.last_probe_error}")
    if not sandbox.pty_available:
        pytest.skip("util-linux script unavailable")
    tool = ShellJobsTool(sandbox=sandbox, root=root)
    ctx = _context(root, session="real-pty")
    try:
        started = await _execute(
            tool,
            "shell.job_start",
            {
                "command": "cat",
                "pty": True,
                "interactive_stdin": True,
                "timeout": 5,
            },
            ctx,
        )
        if not started.ok:
            pytest.skip(f"bwrap not usable: {started.error}")
        assert started.output["pty"] is True
        job_id = started.output["job_id"]
        await _wait_status(tool, ctx, job_id, ShellJobStatus.RUNNING)
        assert (
            await _execute(
                tool,
                "shell.job_input",
                {"job_id": job_id, "data": "pty-hello\n"},
                ctx,
            )
        ).ok is True
        await _wait_stdout(tool, ctx, job_id, "pty-hello")
        assert (
            await _execute(
                tool,
                "shell.job_input",
                {"job_id": job_id, "data": "pty-мир\n", "eof": True},
                ctx,
            )
        ).ok is True
        completed = await _wait_status(tool, ctx, job_id, ShellJobStatus.COMPLETED)
        assert completed.exit_code == 0, completed.stderr
        assert "pty-hello" in completed.stdout
        assert "pty-мир" in completed.stdout
        assert completed.pty is True
        assert completed.stdin_open is False

        # Kill running PTY job cleans up.
        kill_started = await _execute(
            tool,
            "shell.job_start",
            {
                "command": "cat",
                "pty": True,
                "interactive_stdin": True,
                "timeout": 10,
            },
            ctx,
        )
        assert kill_started.ok is True
        kill_id = kill_started.output["job_id"]
        await _wait_status(tool, ctx, kill_id, ShellJobStatus.RUNNING)
        killed = await _execute(
            tool,
            "shell.job_kill",
            {"job_id": kill_id},
            ctx,
        )
        assert killed.ok is True
        finished = await _wait_status(tool, ctx, kill_id, ShellJobStatus.KILLED)
        assert finished.pty is True
        assert finished.stdin_open is False
    finally:
        await tool.close()
