"""tau/beta: background shell jobs over SandboxBackend/BwrapSandbox."""

from __future__ import annotations

import asyncio
import shlex
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.sandbox import (
    BwrapSandbox,
    SandboxBackend,
    SandboxCommand,
    SandboxResult,
    SandboxUnavailableError,
)
from hellen_harness.beta.public.shell_jobs import (
    JobManager,
    ShellJobStatus,
    ShellJobsTool,
)
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    SessionId,
    ToolCall,
    ToolContext,
    ToolRisk,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


class FakeJobSandbox(SandboxBackend):
    def __init__(
        self,
        *,
        available: bool = True,
        result: SandboxResult | None = None,
        delay: float = 0.0,
        unavailable_on_run: bool = False,
    ) -> None:
        self._available = available
        self._result = result or SandboxResult(exit_code=0, stdout="ok")
        self._delay = delay
        self._unavailable_on_run = unavailable_on_run
        self.calls: list[SandboxCommand] = []
        self.cancelled = False
        self.release = asyncio.Event()

    def available(self) -> bool:
        return self._available

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.calls.append(request)
        if self._unavailable_on_run:
            raise SandboxUnavailableError("namespaces not permitted")
        if self._delay > 0:
            try:
                await asyncio.sleep(self._delay)
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return self._result


def _context(
    root: Path,
    *,
    session: str = "s1",
    owner: str | None = None,
    scopes: frozenset[str] = frozenset({"shell.jobs"}),
) -> ToolContext:
    metadata: dict[str, Any] = {}
    if owner is not None:
        metadata["owner"] = owner
    return ToolContext(
        scopes=scopes,
        session_id=SessionId(session),
        cwd=str(root),
        metadata=metadata,
    )


def _dispatcher(tool: ShellJobsTool, *, approval: bool = True) -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate() if approval else None,
    )


async def _execute(
    dispatcher: ToolDispatcher,
    name: str,
    arguments: dict[str, Any],
    context: ToolContext,
    *,
    call_id: str = "job-call",
) -> Any:
    return await dispatcher.execute(
        ToolCall(id=call_id, name=name, arguments=arguments),
        context,
    )


async def _wait_job_status(
    tool: ShellJobsTool,
    context: ToolContext,
    job_id: str,
    status: ShellJobStatus,
    *,
    timeout: float = 2.0,
) -> Any:
    session = context.session_id or SessionId("default")
    owner = "shared"
    if context.metadata.get("owner"):
        owner = str(context.metadata["owner"])
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = tool.manager.get(session, owner, job_id)
        if job is not None and job.status is status:
            return job
        await asyncio.sleep(0.02)
    job = tool.manager.get(session, owner, job_id)
    raise AssertionError(f"job {job_id} did not reach {status}: {job}")


def _process_alive(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return False
    try:
        state = stat_path.read_text(encoding="utf-8").split()[2]
    except (OSError, IndexError):
        return False
    return state != "Z"


async def _wait_dead(pid: int, timeout: float = 3.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if not _process_alive(pid):
            return True
        await asyncio.sleep(0.05)
    return not _process_alive(pid)


def test_shell_jobs_manifest_approval_and_registration(tmp_path: Path) -> None:
    tool = ShellJobsTool(sandbox=FakeJobSandbox(), root=tmp_path)
    names = {spec.name for spec in tool.manifest.specs}
    assert names == {
        "shell.job_start",
        "shell.job_status",
        "shell.job_input",
        "shell.job_resize",
        "shell.job_termios",
        "shell.job_output",
        "shell.job_kill",
        "shell.job_list",
    }
    for spec in tool.manifest.specs:
        assert spec.risk is ToolRisk.EXECUTE
        assert spec.requires_approval is True
        assert spec.scopes == ("shell.jobs",)
    start_spec = next(spec for spec in tool.manifest.specs if spec.name == "shell.job_start")
    for key in ("command", "cwd", "workdir", "timeout", "timeout_s", "max_output_bytes"):
        assert key in start_spec.input_schema["properties"]
    assert start_spec.input_schema["additionalProperties"] is False

    dispatcher = _dispatcher(tool, approval=False)
    with pytest.raises(ApprovalRequiredError):
        asyncio.run(
            _execute(
                dispatcher,
                "shell.job_start",
                {"command": "echo hi"},
                _context(tmp_path),
            )
        )
    allowed_dispatcher = _dispatcher(tool)
    with pytest.raises(PolicyDeniedError):
        asyncio.run(
            _execute(
                allowed_dispatcher,
                "shell.job_start",
                {"command": "echo hi"},
                _context(tmp_path, scopes=frozenset()),
            )
        )

    assert "shell.job_start" not in {item.spec.name for item in ToolRegistry().available}
    fake = FakeJobSandbox()
    registry = ToolRegistry(shell_sandbox=fake, shell_root=tmp_path)
    assert "shell.job_start" in registry
    assert registry.get("shell.job_start").spec.scopes == ("shell.jobs",)

    async def check_runtime() -> None:
        runtime = await build_runtime(
            tmp_path / "ledger",
            tmp_path / "model",
            shell_sandbox=FakeJobSandbox(),
            shell_root=tmp_path,
        )
        assert runtime.tool_registry is not None
        for name in names:
            assert name in runtime.tool_registry
        manager = JobManager(tmp_path, sandbox=FakeJobSandbox())
        runtime2 = await build_runtime(
            tmp_path / "ledger2",
            tmp_path / "model2",
            job_manager=manager,
        )
        assert runtime2.tool_registry is not None
        assert "shell.job_start" in runtime2.tool_registry
        await runtime.tool_registry.aclose()
        await runtime2.tool_registry.aclose()

    asyncio.run(check_runtime())


async def test_shell_jobs_start_read_output_truncation_isolation_ttl_and_cleanup(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    sub = workspace / "sub"
    sub.mkdir(parents=True)
    sandbox = FakeJobSandbox(result=SandboxResult(exit_code=0, stdout="hello world"))
    tool = ShellJobsTool(
        sandbox=sandbox,
        root=workspace,
        job_ttl_s=0.1,
    )
    dispatcher = _dispatcher(tool)
    ctx = _context(workspace, session="s1", owner="participant:alice")
    started = await _execute(
        dispatcher,
        "shell.job_start",
        {"command": "echo hi", "cwd": "sub", "timeout": 2, "max_output_bytes": 64},
        ctx,
        call_id="start-1",
    )
    assert started.ok is True
    job_id = started.output["job_id"]
    assert started.output["id"] == job_id
    assert started.output["owner"] == "participant:alice"
    assert started.output["session_id"] == "s1"
    assert started.output["cwd"] == str(sub.resolve())
    assert started.output["status"] in {"running", "completed"}

    completed = await _wait_job_status(
        tool,
        ctx,
        job_id,
        ShellJobStatus.COMPLETED,
    )
    assert sandbox.calls[0].cwd == sub.resolve()
    assert sandbox.calls[0].root == workspace.resolve()
    assert sandbox.calls[0].timeout_s == 2.0
    assert sandbox.calls[0].max_output_bytes == 64
    assert "PATH" in sandbox.calls[0].env
    assert "SECRET_TOKEN" not in sandbox.calls[0].env
    assert completed.stdout == "hello world"
    assert completed.exit_code == 0
    status_result = await _execute(
        dispatcher,
        "shell.job_status",
        {"job_id": job_id},
        ctx,
    )
    assert status_result.ok is True
    assert status_result.output["status"] == "completed"
    assert status_result.output["stdout"] == "hello world"
    output_result = await _execute(
        dispatcher,
        "shell.job_output",
        {"job_id": job_id, "offset": 6, "limit": 5},
        ctx,
    )
    assert output_result.ok is True
    assert output_result.output["stdout"] == "world"
    listed = await _execute(dispatcher, "shell.job_list", {}, ctx)
    assert listed.ok is True
    assert listed.output["count"] == 1
    assert listed.output["jobs"][0]["id"] == job_id

    # Owner isolation: bob in same session and alice in another session cannot see/kill.
    bob_ctx = _context(workspace, session="s1", owner="participant:bob")
    other_session = _context(workspace, session="s2", owner="participant:alice")
    for foreign in (bob_ctx, other_session):
        assert (
            await _execute(
                dispatcher,
                "shell.job_status",
                {"job_id": job_id},
                foreign,
            )
        ).error_code == "not_found"
        assert (
            await _execute(
                dispatcher,
                "shell.job_output",
                {"job_id": job_id},
                foreign,
            )
        ).error_code == "not_found"
        assert (
            await _execute(
                dispatcher,
                "shell.job_kill",
                {"job_id": job_id},
                foreign,
            )
        ).error_code == "not_found"
        foreign_list = await _execute(dispatcher, "shell.job_list", {}, foreign)
        assert foreign_list.ok is True
        assert foreign_list.output["jobs"] == []
        assert (
            tool.manager.get(
                foreign.session_id or SessionId("default"),
                "participant:bob" if foreign is bob_ctx else "participant:alice",
                job_id,
            )
            is None
        )

    # Bounded buffers/truncated.
    big_sandbox = FakeJobSandbox(
        result=SandboxResult(exit_code=0, stdout="x" * 100, stderr="y" * 100)
    )
    big_tool = ShellJobsTool(sandbox=big_sandbox, root=workspace)
    big_dispatcher = _dispatcher(big_tool)
    big_start = await _execute(
        big_dispatcher,
        "shell.job_start",
        {"command": "big", "max_output_bytes": 20},
        _context(workspace),
    )
    big_id = big_start.output["job_id"]
    big_job = await _wait_job_status(
        big_tool,
        _context(workspace),
        big_id,
        ShellJobStatus.COMPLETED,
    )
    assert big_job.truncated is True
    assert len(big_job.stdout.encode()) + len(big_job.stderr.encode()) <= 20
    assert big_job.stdout == "x" * 20

    # TTL cleanup removes finished jobs.
    await asyncio.sleep(0.12)
    removed = await tool.manager.cleanup()
    assert removed >= 1
    expired = await _execute(
        dispatcher,
        "shell.job_status",
        {"job_id": job_id},
        ctx,
    )
    assert expired.ok is False
    assert expired.error_code == "not_found"

    # close cancels running jobs and clears state.
    slow_sandbox = FakeJobSandbox(delay=10.0)
    slow_tool = ShellJobsTool(sandbox=slow_sandbox, root=workspace)
    slow_dispatcher = _dispatcher(slow_tool)
    slow_start = await _execute(
        slow_dispatcher,
        "shell.job_start",
        {"command": "sleep"},
        _context(workspace),
    )
    slow_id = slow_start.output["job_id"]
    await _wait_job_status(
        slow_tool,
        _context(workspace),
        slow_id,
        ShellJobStatus.RUNNING,
    )
    deadline = asyncio.get_running_loop().time() + 2.0
    while not slow_sandbox.calls and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.01)
    assert slow_sandbox.calls
    await slow_tool.close()
    assert slow_sandbox.cancelled is True
    assert slow_tool.manager.jobs == ()
    await big_tool.close()
    await tool.close()


async def test_shell_jobs_validation_unavailable_and_fake_sandbox_failures(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    tool = ShellJobsTool(sandbox=FakeJobSandbox(), root=workspace)
    dispatcher = _dispatcher(tool)
    ctx = _context(workspace)

    invalid_cases: list[dict[str, Any]] = [
        {"command": ""},
        {"command": "x", "cwd": "../outside"},
        {"command": "x", "cwd": str(outside)},
        {"command": "x", "cwd": "missing"},
        {"command": "x", "timeout": 0},
        {"command": "x", "timeout": 1, "timeout_s": 2},
        {"command": "x", "max_output_bytes": 0},
        {"command": "x", "cwd": "a", "workdir": "b"},
    ]
    for arguments in invalid_cases:
        result = await _execute(
            dispatcher,
            "shell.job_start",
            arguments,
            ctx,
        )
        if arguments.get("cwd") in {"../outside", str(outside)}:
            assert result.ok is False
            assert result.error_code == "permission_denied"
        else:
            assert result.ok is False
            assert result.error_code == "invalid_arguments", arguments
    assert (await _execute(dispatcher, "shell.job_status", {}, ctx)).error_code == (
        "invalid_arguments"
    )
    assert (
        await _execute(dispatcher, "shell.job_status", {"job_id": "bad id"}, ctx)
    ).error_code == "invalid_arguments"

    unavailable = ShellJobsTool(sandbox=FakeJobSandbox(available=False), root=workspace)
    unavailable_result = await _execute(
        _dispatcher(unavailable),
        "shell.job_start",
        {"command": "x"},
        ctx,
    )
    assert unavailable_result.ok is False
    assert unavailable_result.error_code == "sandbox_unavailable"
    no_sandbox = ShellJobsTool(sandbox=None, root=workspace)
    none_result = await _execute(
        _dispatcher(no_sandbox),
        "shell.job_start",
        {"command": "x"},
        ctx,
    )
    assert none_result.ok is False
    assert none_result.error_code == "sandbox_unavailable"

    raising_tool = ShellJobsTool(
        sandbox=FakeJobSandbox(unavailable_on_run=True),
        root=workspace,
    )
    raising_start = await _execute(
        _dispatcher(raising_tool),
        "shell.job_start",
        {"command": "x"},
        _context(workspace),
    )
    assert raising_start.ok is True
    raising_job = await _wait_job_status(
        raising_tool,
        _context(workspace),
        raising_start.output["job_id"],
        ShellJobStatus.FAILED,
    )
    assert raising_job.error_code == "sandbox_unavailable"
    nonzero_tool = ShellJobsTool(
        sandbox=FakeJobSandbox(result=SandboxResult(exit_code=7, stderr="bad")),
        root=workspace,
    )
    nonzero_start = await _execute(
        _dispatcher(nonzero_tool),
        "shell.job_start",
        {"command": "fail"},
        _context(workspace),
    )
    nonzero_job = await _wait_job_status(
        nonzero_tool,
        _context(workspace),
        nonzero_start.output["job_id"],
        ShellJobStatus.FAILED,
    )
    assert nonzero_job.exit_code == 7
    assert nonzero_job.stderr == "bad"
    assert nonzero_job.error_code == "nonzero_exit"
    await tool.close()
    await unavailable.close()
    await no_sandbox.close()
    await raising_tool.close()
    await nonzero_tool.close()


async def test_shell_jobs_kill_and_timeout_semantics(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    sandbox = FakeJobSandbox(delay=10.0)
    tool = ShellJobsTool(sandbox=sandbox, root=workspace)
    dispatcher = _dispatcher(tool)
    ctx = _context(workspace, session="s1", owner="shared")
    started = await _execute(
        dispatcher,
        "shell.job_start",
        {"command": "sleep long", "timeout": 30},
        ctx,
    )
    job_id = started.output["job_id"]
    await _wait_job_status(tool, ctx, job_id, ShellJobStatus.RUNNING)
    killed = await _execute(
        dispatcher,
        "shell.job_kill",
        {"job_id": job_id},
        ctx,
    )
    assert killed.ok is True
    assert killed.output["status"] == "killed"
    assert killed.output["error"] == "killed"
    assert sandbox.cancelled is True
    output = await _execute(
        dispatcher,
        "shell.job_output",
        {"job_id": job_id},
        ctx,
    )
    assert output.output["status"] == "killed"
    # Idempotent kill on finished job.
    killed_again = await _execute(
        dispatcher,
        "shell.job_kill",
        {"job_id": job_id},
        ctx,
    )
    assert killed_again.output["status"] == "killed"

    timeout_sandbox = FakeJobSandbox(delay=10.0)
    timeout_tool = ShellJobsTool(sandbox=timeout_sandbox, root=workspace)
    timeout_start = await _execute(
        _dispatcher(timeout_tool),
        "shell.job_start",
        {"command": "slow", "timeout": 0.05},
        ctx,
    )
    timed_out = await _wait_job_status(
        timeout_tool,
        ctx,
        timeout_start.output["job_id"],
        ShellJobStatus.FAILED,
    )
    assert timed_out.timed_out is True
    assert timed_out.error_code == "timeout"
    assert timed_out.exit_code is None
    assert timeout_sandbox.cancelled is True

    backend_timeout = ShellJobsTool(
        sandbox=FakeJobSandbox(
            result=SandboxResult(
                exit_code=None,
                stdout="partial",
                timed_out=True,
            )
        ),
        root=workspace,
    )
    backend_start = await _execute(
        _dispatcher(backend_timeout),
        "shell.job_start",
        {"command": "slow"},
        ctx,
    )
    backend_job = await _wait_job_status(
        backend_timeout,
        ctx,
        backend_start.output["job_id"],
        ShellJobStatus.FAILED,
    )
    assert backend_job.timed_out is True
    assert backend_job.stdout == "partial"
    await tool.close()
    await timeout_tool.close()
    await backend_timeout.close()


async def test_shell_jobs_fake_runner_and_bwrap_process_group_streaming_kill(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "ws"
    sub = workspace / "sub"
    sub.mkdir(parents=True)
    seen: list[tuple[list[str], dict[str, Any]]] = []

    def runner(argv: list[str], **kwargs: Any) -> SandboxResult:
        seen.append((argv, kwargs))
        return SandboxResult(exit_code=0, stdout="runner-out", stderr="")

    sandbox = BwrapSandbox(
        which=lambda name: {
            "bwrap": "/usr/bin/bwrap",
            "bash": "/bin/bash",
        }.get(name),
        runner=runner,
    )
    runner_tool = ShellJobsTool(sandbox=sandbox, root=workspace)
    runner_start = await _execute(
        _dispatcher(runner_tool),
        "shell.job_start",
        {
            "command": "echo runner",
            "cwd": "sub",
            "timeout": 2,
            "max_output_bytes": 32,
        },
        _context(workspace),
    )
    runner_job = await _wait_job_status(
        runner_tool,
        _context(workspace),
        runner_start.output["job_id"],
        ShellJobStatus.COMPLETED,
    )
    assert runner_job.stdout == "runner-out"
    assert len(seen) == 1
    argv, kwargs = seen[0]
    assert argv[0] == "/usr/bin/bwrap"
    assert "--unshare-net" in argv
    assert "--bind" in argv and str(workspace.resolve()) in argv
    assert "--chdir" in argv and str(sub.resolve()) in argv
    assert kwargs["cwd"] == workspace.resolve()
    assert kwargs["timeout_s"] == 2.0
    assert kwargs["max_output_bytes"] == 32
    assert kwargs["env"]["HOME"] == "/tmp"
    await runner_tool.close()

    script = tmp_path / "fake-bwrap"
    pid_file = tmp_path / "pids.txt"
    pid_arg = shlex.quote(str(pid_file))
    script.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        '  *" /bin/true "*) exit 0;;\n'
        "esac\n"
        f"echo $$ >> {pid_arg}\n"
        "echo started\n"
        "sleep 5 &\n"
        f"echo $! >> {pid_arg}\n"
        "wait\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    bwrap_sandbox = BwrapSandbox(executable=str(script))
    bwrap_tool = ShellJobsTool(
        sandbox=bwrap_sandbox,
        root=workspace,
        default_timeout_s=5.0,
    )
    bwrap_ctx = _context(workspace, session="bwrap", owner="shared")
    bwrap_start = await _execute(
        _dispatcher(bwrap_tool),
        "shell.job_start",
        {"command": "ignored"},
        bwrap_ctx,
    )
    assert bwrap_start.ok is True
    bwrap_id = bwrap_start.output["job_id"]
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline:
        if pid_file.exists() and len(pid_file.read_text().splitlines()) >= 2:
            break
        await asyncio.sleep(0.02)
    assert len(pid_file.read_text().splitlines()) >= 2
    await _wait_job_status(
        bwrap_tool,
        bwrap_ctx,
        bwrap_id,
        ShellJobStatus.RUNNING,
    )
    output_deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < output_deadline:
        job = bwrap_tool.manager.get(
            SessionId("bwrap"),
            "shared",
            bwrap_id,
        )
        assert job is not None
        if "started" in job.stdout:
            break
        await asyncio.sleep(0.02)
    job = bwrap_tool.manager.get(SessionId("bwrap"), "shared", bwrap_id)
    assert job is not None and "started" in job.stdout
    killed = await _execute(
        _dispatcher(bwrap_tool),
        "shell.job_kill",
        {"job_id": bwrap_id},
        bwrap_ctx,
    )
    assert killed.ok is True
    assert killed.output["status"] == "killed"
    pids = [int(line) for line in pid_file.read_text().splitlines() if line.strip()]
    assert [await _wait_dead(pid) for pid in pids] == [True] * len(pids)
    await bwrap_tool.close()

    # Timeout also kills process group.
    pid_file2 = tmp_path / "pids2.txt"
    script2 = tmp_path / "fake-bwrap-timeout"
    pid_arg2 = shlex.quote(str(pid_file2))
    script2.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        '  *" /bin/true "*) exit 0;;\n'
        "esac\n"
        f"echo $$ >> {pid_arg2}\n"
        "sleep 5 &\n"
        f"echo $! >> {pid_arg2}\n"
        "wait\n",
        encoding="utf-8",
    )
    script2.chmod(0o755)
    timeout_tool = ShellJobsTool(
        sandbox=BwrapSandbox(executable=str(script2)),
        root=workspace,
    )
    timeout_ctx = _context(workspace, session="bwrap-timeout", owner="shared")
    timeout_start = await _execute(
        _dispatcher(timeout_tool),
        "shell.job_start",
        {"command": "ignored", "timeout": 0.25},
        timeout_ctx,
    )
    timed_out_job = await _wait_job_status(
        timeout_tool,
        timeout_ctx,
        timeout_start.output["job_id"],
        ShellJobStatus.FAILED,
    )
    assert timed_out_job.timed_out is True
    assert timed_out_job.error_code == "timeout"
    pid_deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < pid_deadline:
        if pid_file2.exists() and len(pid_file2.read_text().splitlines()) >= 2:
            break
        await asyncio.sleep(0.02)
    pids2 = [int(line) for line in pid_file2.read_text().splitlines() if line.strip()]
    assert [await _wait_dead(pid) for pid in pids2] == [True] * len(pids2)
    await timeout_tool.close()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_shell_jobs_real_bwrap_smoke_if_available(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    sandbox = BwrapSandbox()
    if not sandbox.available() or not sandbox.probe():
        pytest.skip("bwrap unavailable in environment")
    tool = ShellJobsTool(sandbox=sandbox, root=workspace)
    dispatcher = _dispatcher(tool)
    ctx = _context(workspace)
    try:
        started = await _execute(
            dispatcher,
            "shell.job_start",
            {"command": "printf bg-hello", "timeout": 5},
            ctx,
        )
        if not started.ok:
            pytest.skip(f"bwrap not usable in environment: {started.error}")
        job = await _wait_job_status(
            tool,
            ctx,
            started.output["job_id"],
            ShellJobStatus.COMPLETED,
        )
        assert job.exit_code == 0
        assert "bg-hello" in job.stdout
        assert job.truncated is False
    finally:
        await tool.close()
