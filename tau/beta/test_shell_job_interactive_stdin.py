"""tau/beta: interactive stdin streaming for shell jobs (no PTY)."""

from __future__ import annotations

import asyncio
import shlex
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.sandbox import (
    MAX_STDIN_BYTES,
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
from hellen_harness.psi.contracts.alpha import (
    DynOwner,
    SessionId,
    ToolCall,
    ToolContext,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


class FakeStreamingSandbox(SandboxBackend):
    def __init__(self, *, result_after_eof: SandboxResult | None = None) -> None:
        self._result = result_after_eof
        self.requests: list[SandboxCommand] = []
        self.queues: list[asyncio.Queue[str | None] | None] = []
        self.supports_job_streaming = True
        self.cancelled = False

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
            on_output(
                "stdout",
                request.stdin if request.stdin is not None else "non-stream",
            )
            return self._result or SandboxResult(exit_code=0, stdout="")
        chunks: list[str] = []
        try:
            while True:
                item = await stdin_queue.get()
                if item is None:
                    break
                chunks.append(item)
                on_output("stdout", item)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return self._result or SandboxResult(exit_code=0, stdout="")

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.requests.append(request)
        return self._result or SandboxResult(exit_code=0, stdout="non-stream")


def _context(
    root: Path,
    *,
    session: str = "s1",
    owner: str | None = None,
) -> ToolContext:
    metadata: dict[str, Any] = {}
    if owner is not None:
        metadata["owner"] = owner
    return ToolContext(
        scopes=frozenset({"shell.jobs"}),
        session_id=SessionId(session),
        cwd=str(root),
        metadata=metadata,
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
        ToolCall(id="call-job", name=name, arguments=arguments),
        context,
    )


def _owner(value: str | None) -> DynOwner:
    return DynOwner.SHARED if value is None else DynOwner.coerce(value)


async def _wait_status(
    tool: ShellJobsTool,
    context: ToolContext,
    job_id: str,
    status: ShellJobStatus,
    *,
    timeout: float = 3.0,
) -> Any:
    session = context.session_id or SessionId("default")
    owner = _owner(context.metadata.get("owner"))
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = tool.manager.get(session, owner, job_id)
        if job is not None and job.status is status:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"job {job_id} did not reach {status}: {tool.manager.get(session, owner, job_id)}"
    )


async def _wait_stdout(
    tool: ShellJobsTool,
    context: ToolContext,
    job_id: str,
    needle: str,
    *,
    timeout: float = 3.0,
) -> Any:
    session = context.session_id or SessionId("default")
    owner = _owner(context.metadata.get("owner"))
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = tool.manager.get(session, owner, job_id)
        if job is not None and needle in job.stdout:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"job {job_id} stdout did not contain {needle!r}: "
        f"{tool.manager.get(session, owner, job_id)}"
    )


def _write_passthrough_bwrap(tmp_path: Path, name: str = "fake-bwrap") -> Path:
    script = tmp_path / name
    script.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        '  *" /bin/true "*) exit 0;;\n'
        "esac\n"
        'for arg in "$@"; do last="$arg"; done\n'
        'exec /bin/bash -c "$last"\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


async def test_bwrap_run_stream_interactive_queue_cat_utf8_and_eof(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = _write_passthrough_bwrap(tmp_path)
    sandbox = BwrapSandbox(executable=str(script))
    chunks: list[tuple[str, str]] = []
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    request = SandboxCommand(
        command="cat",
        cwd=root,
        root=root,
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
        timeout_s=5.0,
        max_output_bytes=4096,
    )
    task = asyncio.create_task(
        sandbox.run_stream(
            request,
            on_output=lambda stream, text: chunks.append((stream, text)),
            stdin_queue=queue,
        )
    )
    await asyncio.sleep(0.05)
    await queue.put("hello\n")
    await queue.put("привет\n")
    # Keep pipe open between chunks; process remains alive until EOF.
    await asyncio.sleep(0.05)
    assert not task.done()
    await queue.put(None)
    result = await asyncio.wait_for(task, timeout=5.0)
    assert result.exit_code == 0
    assert result.timed_out is False
    output = "".join(text for stream, text in chunks if stream == "stdout")
    assert output == "hello\nпривет\n"

    # One-shot stdin and stdin_queue conflict fail closed.
    with pytest.raises(ValueError):
        await sandbox.run_stream(
            SandboxCommand(
                command="cat",
                cwd=root,
                root=root,
                env={"PATH": "/usr/bin:/bin"},
                timeout_s=2.0,
                max_output_bytes=4096,
                stdin="one-shot",
            ),
            on_output=lambda stream, text: None,
            stdin_queue=asyncio.Queue(),
        )
    sandbox.close()


async def test_bwrap_run_stream_interactive_process_exit_and_timeout_cleanup(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = _write_passthrough_bwrap(tmp_path, "fast-bwrap")
    sandbox = BwrapSandbox(executable=str(script))
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    # Process exits without any EOF; writer task must be cancelled promptly.
    fast = await asyncio.wait_for(
        sandbox.run_stream(
            SandboxCommand(
                command="printf fast",
                cwd=root,
                root=root,
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                timeout_s=5.0,
                max_output_bytes=4096,
            ),
            on_output=lambda stream, text: None,
            stdin_queue=queue,
        ),
        timeout=2.0,
    )
    assert fast.exit_code == 0
    sandbox.close()

    sleep_script = tmp_path / "sleep-bwrap"
    sleep_script.write_text(
        '#!/bin/sh\ncase " $* " in\n  *" /bin/true "*) exit 0;;\nesac\nsleep 5\n',
        encoding="utf-8",
    )
    sleep_script.chmod(0o755)
    timeout_sandbox = BwrapSandbox(executable=str(sleep_script))
    queue2: asyncio.Queue[str | None] = asyncio.Queue()
    started = asyncio.get_running_loop().time()
    timed_out = await timeout_sandbox.run_stream(
        SandboxCommand(
            command="ignored",
            cwd=root,
            root=root,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
            timeout_s=0.2,
            max_output_bytes=4096,
        ),
        on_output=lambda stream, text: None,
        stdin_queue=queue2,
    )
    elapsed = asyncio.get_running_loop().time() - started
    assert timed_out.timed_out is True
    assert timed_out.exit_code is None
    assert elapsed < 3.0
    timeout_sandbox.close()

    # Cancellation kills process group and cleans stdin writer.
    pid_file = tmp_path / "pids.txt"
    pid_arg = shlex.quote(str(pid_file))
    cancel_script = tmp_path / "cancel-bwrap"
    cancel_script.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        '  *" /bin/true "*) exit 0;;\n'
        "esac\n"
        f"echo $$ >> {pid_arg}\n"
        'for arg in "$@"; do last="$arg"; done\n'
        'exec /bin/bash -c "$last"\n',
        encoding="utf-8",
    )
    cancel_script.chmod(0o755)
    cancel_sandbox = BwrapSandbox(executable=str(cancel_script))
    queue3: asyncio.Queue[str | None] = asyncio.Queue()
    cancel_task = asyncio.create_task(
        cancel_sandbox.run_stream(
            SandboxCommand(
                command="cat",
                cwd=root,
                root=root,
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                timeout_s=5.0,
                max_output_bytes=4096,
            ),
            on_output=lambda stream, text: None,
            stdin_queue=queue3,
        )
    )
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline and not pid_file.exists():
        await asyncio.sleep(0.02)
    assert pid_file.exists()
    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_task
    pids = [int(line) for line in pid_file.read_text().splitlines() if line.strip()]
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline:
        alive = []
        for pid in pids:
            stat = Path(f"/proc/{pid}/stat")
            if stat.exists():
                try:
                    if stat.read_text().split()[2] != "Z":
                        alive.append(pid)
                except (OSError, IndexError):
                    pass
        if not alive:
            break
        await asyncio.sleep(0.05)
    assert not alive
    cancel_sandbox.close()


async def test_bwrap_run_stream_queue_invalid_item_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = _write_passthrough_bwrap(tmp_path)
    sandbox = BwrapSandbox(executable=str(script))
    queue: asyncio.Queue[Any] = asyncio.Queue()
    task = asyncio.create_task(
        sandbox.run_stream(
            SandboxCommand(
                command="cat",
                cwd=root,
                root=root,
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                timeout_s=2.0,
                max_output_bytes=4096,
            ),
            on_output=lambda stream, text: None,
            stdin_queue=queue,
        )
    )
    await asyncio.sleep(0.05)
    await queue.put(123)
    with pytest.raises(SandboxUnavailableError):
        await asyncio.wait_for(task, timeout=3.0)
    sandbox.close()


async def test_job_manager_interactive_stdin_input_eof_and_metadata(tmp_path: Path) -> None:
    sandbox = FakeStreamingSandbox()
    manager = JobManager(tmp_path, sandbox=sandbox)
    started = await manager.start(
        "s1",
        "shared",
        "cat",
        interactive_stdin=True,
    )
    assert started.has_stdin is True
    assert started.stdin_open is True
    assert started.to_dict()["has_stdin"] is True
    assert started.to_dict()["stdin_open"] is True
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline and not sandbox.queues:
        await asyncio.sleep(0.01)
    assert len(sandbox.queues) == 1 and sandbox.queues[0] is not None
    assert sandbox.requests[0].stdin is None

    # Canonical JobManager-style input + keyword input forms.
    await manager.input("s1", "shared", started.id, "hello\n")
    updated = await manager.input(
        started.id,
        "привет\n",
        session_id="s1",
        owner="shared",
    )
    assert updated is not None and updated.stdin_open is True
    closing = await manager.input("s1", "shared", started.id, data="", eof=True)
    assert closing is not None and closing.stdin_open is False
    job = await _wait_manager_status(manager, "s1", "shared", started.id, ShellJobStatus.COMPLETED)
    assert job.stdout == "hello\nпривет\n"
    assert job.has_stdin is True
    assert job.stdin_open is False
    assert job.to_dict()["stdin_open"] is False

    # stdin_open alias works too.
    alias_started = await manager.start("s1", "shared", "cat", stdin_open=True)
    assert alias_started.has_stdin is True and alias_started.stdin_open is True
    alias_closed = await manager.finish_stdin("s1", "shared", alias_started.id)
    assert alias_closed is not None and alias_closed.stdin_open is False
    alias_job = await _wait_manager_status(
        manager, "s1", "shared", alias_started.id, ShellJobStatus.COMPLETED
    )
    assert alias_job.stdout == ""

    # One-shot stdin behavior unchanged.
    one_shot = await manager.start("s1", "shared", "cat", stdin="one-shot")
    assert one_shot.has_stdin is True
    assert one_shot.stdin_open is False
    one_shot_job = await _wait_manager_status(
        manager, "s1", "shared", one_shot.id, ShellJobStatus.COMPLETED
    )
    assert one_shot_job.stdout == "one-shot"
    with pytest.raises(ValueError, match="not running|stdin is not open"):
        await manager.input("s1", "shared", one_shot.id, "late")

    # No stdin metadata remains false.
    plain = await manager.start("s1", "shared", "printf ok")
    assert plain.has_stdin is False
    assert plain.stdin_open is False
    plain_job = await _wait_manager_status(
        manager, "s1", "shared", plain.id, ShellJobStatus.COMPLETED
    )
    assert plain_job.stdout == "non-stream"

    await manager.close()


async def _wait_manager_status(
    manager: JobManager,
    session: str,
    owner: str,
    job_id: str,
    status: ShellJobStatus,
    *,
    timeout: float = 3.0,
) -> Any:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = manager.get(session, owner, job_id)
        if job is not None and job.status is status:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"job {job_id} did not reach {status}: {manager.get(session, owner, job_id)}"
    )


async def test_job_manager_interactive_validation_conflicts_and_timeout(
    tmp_path: Path,
) -> None:
    sandbox = FakeStreamingSandbox()
    manager = JobManager(tmp_path, sandbox=sandbox)
    with pytest.raises(ValueError):
        await manager.start(
            "s1",
            "shared",
            "cat",
            stdin="one-shot",
            interactive_stdin=True,
        )
    with pytest.raises(ValueError):
        await manager.start(
            "s1",
            "shared",
            "cat",
            interactive_stdin=True,
            stdin_open=False,
        )
    with pytest.raises(ValueError):
        await manager.start("s1", "shared", "cat", interactive_stdin="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await manager.start("s1", "shared", "cat", stdin_open="yes")  # type: ignore[arg-type]

    started = await manager.start("s1", "shared", "cat", interactive_stdin=True)
    for bad in (
        b"bytes",
        123,
        True,
        ["x"],
        "bad\ud800",
        "x" * (MAX_STDIN_BYTES + 1),
    ):
        with pytest.raises(ValueError, match="stdin|data|UTF-8"):
            await manager.input(
                "s1",
                "shared",
                started.id,
                bad,
            )
    with pytest.raises(ValueError, match="eof"):
        await manager.input(
            "s1",
            "shared",
            started.id,
            "x",
            eof="yes",  # type: ignore[arg-type]
        )
    # Wrong owner/session returns None; missing job returns None.
    assert await manager.input("s2", "shared", started.id, "x") is None
    assert await manager.input("s1", "participant:alice", started.id, "x") is None
    assert await manager.input("s1", "shared", "missing-job", "x") is None
    assert await manager.input("s1", "shared", started.id, "ok") is not None
    assert await manager.finish_stdin("s1", "shared", started.id) is not None
    await _wait_manager_status(manager, "s1", "shared", started.id, ShellJobStatus.COMPLETED)
    with pytest.raises(ValueError, match="not running"):
        await manager.input("s1", "shared", started.id, "after")

    timeout_manager = JobManager(tmp_path, sandbox=FakeStreamingSandbox())
    timed = await timeout_manager.start(
        "s-timeout",
        "shared",
        "cat",
        interactive_stdin=True,
        timeout_s=0.15,
    )
    timed_job = await _wait_manager_status(
        timeout_manager,
        "s-timeout",
        "shared",
        timed.id,
        ShellJobStatus.FAILED,
    )
    assert timed_job.timed_out is True
    assert timed_job.error_code == "timeout"
    assert timed_job.stdin_open is False
    with pytest.raises(ValueError, match="not running"):
        await timeout_manager.input("s-timeout", "shared", timed.id, "late")
    await timeout_manager.close()
    await manager.close()


async def test_shell_jobs_tool_job_input_owner_scope_and_validation(tmp_path: Path) -> None:
    sandbox = FakeStreamingSandbox()
    tool = ShellJobsTool(sandbox=sandbox, root=tmp_path)
    specs = {spec.name: spec for spec in tool.manifest.specs}
    assert "shell.job_input" in specs
    input_schema = specs["shell.job_input"].input_schema
    assert set(input_schema["properties"]) >= {"job_id", "data", "eof"}
    assert input_schema["additionalProperties"] is False
    assert input_schema["properties"]["eof"]["type"] == "boolean"
    start_schema = specs["shell.job_start"].input_schema
    assert "interactive_stdin" in start_schema["properties"]
    assert "stdin_open" in start_schema["properties"]

    ctx = _context(tmp_path, session="s-tool", owner="participant:alice")
    started = await _execute(
        tool,
        "shell.job_start",
        {"command": "cat", "interactive_stdin": True, "timeout": 5},
        ctx,
    )
    assert started.ok is True
    assert started.output["has_stdin"] is True
    assert started.output["stdin_open"] is True
    job_id = str(started.output["job_id"])
    await _wait_status(tool, ctx, job_id, ShellJobStatus.RUNNING)

    sent = await _execute(tool, "shell.job_input", {"job_id": job_id, "data": "hi\n"}, ctx)
    assert sent.ok is True
    assert sent.output["stdin_open"] is True
    await _wait_stdout(tool, ctx, job_id, "hi\n")
    sent_utf8 = await _execute(
        tool,
        "shell.job_input",
        {"job_id": job_id, "data": "привет\n", "eof": True},
        ctx,
    )
    assert sent_utf8.ok is True
    assert sent_utf8.output["stdin_open"] is False
    completed = await _wait_status(tool, ctx, job_id, ShellJobStatus.COMPLETED)
    assert completed.stdout == "hi\nпривет\n"
    assert completed.stdin_open is False

    # Owner/session isolation.
    wrong_owner = _context(tmp_path, session="s-tool", owner="participant:bob")
    wrong_session = _context(tmp_path, session="other", owner="participant:alice")
    second = await _execute(
        tool,
        "shell.job_start",
        {"command": "cat", "stdin_open": True, "timeout": 5},
        ctx,
    )
    assert second.ok is True
    second_id = str(second.output["job_id"])
    assert second.output["stdin_open"] is True
    denied_owner = await _execute(
        tool,
        "shell.job_input",
        {"job_id": second_id, "data": "no"},
        wrong_owner,
    )
    assert denied_owner.ok is False
    assert denied_owner.error_code == "not_found"
    denied_session = await _execute(
        tool,
        "shell.job_input",
        {"job_id": second_id, "data": "no"},
        wrong_session,
    )
    assert denied_session.ok is False
    assert denied_session.error_code == "not_found"
    closed = await _execute(
        tool,
        "shell.job_input",
        {"job_id": second_id, "eof": True},
        ctx,
    )
    assert closed.ok is True
    await _wait_status(tool, ctx, second_id, ShellJobStatus.COMPLETED)

    # Not found / not running / invalid input / non-interactive job.
    missing = await _execute(
        tool,
        "shell.job_input",
        {"job_id": "missing", "data": "x"},
        ctx,
    )
    assert missing.ok is False and missing.error_code == "not_found"
    after = await _execute(
        tool,
        "shell.job_input",
        {"job_id": job_id, "data": "after"},
        ctx,
    )
    assert after.ok is False
    assert after.error_code == "invalid_arguments"
    assert "not running" in (after.error or "")
    for arguments in (
        {"job_id": second_id, "data": 123},
        {"job_id": second_id, "data": "x" * (MAX_STDIN_BYTES + 1)},
        {"job_id": second_id, "eof": "yes"},
    ):
        result = await _execute(tool, "shell.job_input", arguments, ctx)
        assert result.ok is False
        assert result.error_code == "invalid_arguments"
    direct_bad = await tool.call(
        ToolCall(
            id="direct-bad-input",
            name="shell.job_input",
            arguments={"job_id": second_id, "data": "bad\ud800"},
        ),
        ctx,
    )
    assert direct_bad.ok is False
    assert direct_bad.error_code == "invalid_arguments"
    non_interactive = await _execute(
        tool,
        "shell.job_start",
        {"command": "printf plain", "timeout": 2},
        ctx,
    )
    assert non_interactive.ok is True
    non_id = str(non_interactive.output["job_id"])
    await _wait_status(tool, ctx, non_id, ShellJobStatus.COMPLETED)
    not_open = await _execute(
        tool,
        "shell.job_input",
        {"job_id": non_id, "data": "x"},
        ctx,
    )
    assert not_open.ok is False
    assert not_open.error_code == "invalid_arguments"
    assert "not running" in (not_open.error or "") or "stdin is not open" in (not_open.error or "")

    conflict = await _execute(
        tool,
        "shell.job_start",
        {
            "command": "cat",
            "interactive_stdin": True,
            "stdin_open": False,
        },
        ctx,
    )
    assert conflict.ok is False
    assert conflict.error_code == "invalid_arguments"
    with_stdin_conflict = await _execute(
        tool,
        "shell.job_start",
        {"command": "cat", "stdin": "x", "interactive_stdin": True},
        ctx,
    )
    assert with_stdin_conflict.ok is False
    assert with_stdin_conflict.error_code == "invalid_arguments"
    await tool.close()


async def test_shell_job_interactive_real_bwrap_cat_input_eof_smoke(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = _write_passthrough_bwrap(tmp_path, "job-stream-bwrap")
    tool = ShellJobsTool(sandbox=BwrapSandbox(executable=str(script)), root=root)
    ctx = _context(root, session="bwrap-interactive")
    try:
        started = await _execute(
            tool,
            "shell.job_start",
            {"command": "cat", "interactive_stdin": True, "timeout": 5},
            ctx,
        )
        assert started.ok is True
        assert started.output["has_stdin"] is True
        assert started.output["stdin_open"] is True
        job_id = str(started.output["job_id"])
        await _wait_status(tool, ctx, job_id, ShellJobStatus.RUNNING)
        first = await _execute(
            tool,
            "shell.job_input",
            {"job_id": job_id, "data": "hello\n"},
            ctx,
        )
        assert first.ok is True
        await _wait_stdout(tool, ctx, job_id, "hello\n")
        second = await _execute(
            tool,
            "shell.job_input",
            {"job_id": job_id, "data": "мир\n", "eof": True},
            ctx,
        )
        assert second.ok is True
        assert second.output["stdin_open"] is False
        completed = await _wait_status(tool, ctx, job_id, ShellJobStatus.COMPLETED)
        assert completed.stdout == "hello\nмир\n"
        assert completed.exit_code == 0
        assert completed.has_stdin is True
        assert completed.stdin_open is False
    finally:
        await tool.close()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_real_bwrap_job_interactive_stdin_smoke_if_available(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox()
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable: {sandbox.last_probe_error}")
    tool = ShellJobsTool(sandbox=sandbox, root=root)
    ctx = _context(root, session="real-bwrap")
    try:
        started = await _execute(
            tool,
            "shell.job_start",
            {"command": "cat", "interactive_stdin": True, "timeout": 5},
            ctx,
        )
        if not started.ok:
            pytest.skip(f"bwrap not usable: {started.error}")
        job_id = str(started.output["job_id"])
        await _wait_status(tool, ctx, job_id, ShellJobStatus.RUNNING)
        assert (
            await _execute(
                tool,
                "shell.job_input",
                {"job_id": job_id, "data": "real-привет\n", "eof": True},
                ctx,
            )
        ).ok is True
        completed = await _wait_status(tool, ctx, job_id, ShellJobStatus.COMPLETED)
        assert completed.exit_code == 0, completed.stderr
        assert completed.stdout == "real-привет\n"
        assert completed.stdin_open is False
    finally:
        await tool.close()
