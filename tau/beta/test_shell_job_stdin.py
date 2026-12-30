"""tau/beta: optional UTF-8 stdin for shell.job_start."""

from __future__ import annotations

import asyncio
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
)
from hellen_harness.beta.public.shell_jobs import (
    JobManager,
    ShellJobStatus,
    ShellJobsTool,
)
from hellen_harness.psi.contracts.alpha import (
    SessionId,
    ToolCall,
    ToolContext,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


class FakeJobSandbox(SandboxBackend):
    def __init__(self, result: SandboxResult | None = None) -> None:
        self._result = result or SandboxResult(exit_code=0, stdout="ok")
        self.calls: list[SandboxCommand] = []

    def available(self) -> bool:
        return True

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.calls.append(request)
        return self._result


def _context(root: Path, *, session: str = "s1") -> ToolContext:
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
        ToolCall(id="job-call", name=name, arguments=arguments),
        context,
    )


async def _wait_status(
    tool: ShellJobsTool,
    context: ToolContext,
    job_id: str,
    target: ShellJobStatus,
    *,
    timeout: float = 3.0,
) -> Any:
    session = context.session_id or SessionId("default")
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        job = tool.manager.get(session, "shared", job_id)
        if job is not None and job.status is target:
            return job
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"job {job_id} did not reach {target}: {tool.manager.get(session, 'shared', job_id)}"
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


async def _start_and_wait(
    tool: ShellJobsTool,
    root: Path,
    arguments: dict[str, Any],
    *,
    session: str = "s1",
    timeout: float = 5.0,
) -> Any:
    context = _context(root, session=session)
    started = await _execute(tool, "shell.job_start", arguments, context)
    assert started.ok is True, started.error
    assert isinstance(started.output, dict)
    assert "stdin" not in started.output
    assert "has_stdin" in started.output
    job = await _wait_status(
        tool,
        context,
        str(started.output["job_id"]),
        ShellJobStatus.COMPLETED,
        timeout=timeout,
    )
    return started.output, job


async def test_job_start_stdin_forwarded_utf8_and_metadata_no_echo(
    tmp_path: Path,
) -> None:
    sandbox = FakeJobSandbox()
    tool = ShellJobsTool(sandbox=sandbox, root=tmp_path)
    schema = next(
        spec for spec in tool.manifest.specs if spec.name == "shell.job_start"
    ).input_schema
    props = schema["properties"]
    assert props["stdin"]["type"] == "string"
    assert props["stdin"]["maxLength"] == MAX_STDIN_BYTES
    assert "stdin" not in schema["required"]
    try:
        started_output, job = await _start_and_wait(
            tool,
            tmp_path,
            {"command": "cat", "stdin": "hello\nпривет\n"},
        )
        assert started_output["has_stdin"] is True
        assert job.has_stdin is True
        assert job.to_dict()["has_stdin"] is True
        assert not hasattr(job, "stdin")
        assert "stdin" not in job.to_dict()
        assert "hello" not in str(job.to_dict())
        assert "привет" not in str(job.to_dict())
        assert len(sandbox.calls) == 1
        assert sandbox.calls[0].stdin == "hello\nпривет\n"
        assert sandbox.calls[0].command == "cat"

        empty_output, empty_job = await _start_and_wait(
            tool,
            tmp_path,
            {"command": "cat", "stdin": ""},
        )
        assert empty_output["has_stdin"] is True
        assert empty_job.has_stdin is True
        assert sandbox.calls[-1].stdin == ""

        no_stdin_output, no_stdin_job = await _start_and_wait(
            tool,
            tmp_path,
            {"command": "printf ok"},
        )
        assert no_stdin_output["has_stdin"] is False
        assert no_stdin_job.has_stdin is False
        assert sandbox.calls[-1].stdin is None
        assert "stdin" not in no_stdin_output
    finally:
        await tool.close()

    manager = JobManager(tmp_path, sandbox=FakeJobSandbox())
    started = await manager.start(
        "s-manager",
        "shared",
        "cat",
        stdin="direct-input",
    )
    assert started.has_stdin is True
    await manager.close()


async def test_job_start_stdin_validation_cap_and_invalid_unchanged(
    tmp_path: Path,
) -> None:
    sandbox = FakeJobSandbox()
    tool = ShellJobsTool(sandbox=sandbox, root=tmp_path)
    context = _context(tmp_path)
    try:
        exact = "a" * MAX_STDIN_BYTES
        _started, job = await _start_and_wait(
            tool,
            tmp_path,
            {"command": "cat", "stdin": exact},
            timeout=5.0,
        )
        assert job.has_stdin is True
        assert sandbox.calls[-1].stdin == exact
        calls_before = len(sandbox.calls)

        oversized = exact + "a"
        invalid_payloads: tuple[dict[str, Any], ...] = (
            {"command": "cat", "stdin": oversized},
            {"command": "cat", "stdin": 123},
            {"command": "cat", "stdin": True},
            {"command": "cat", "stdin": ["x"]},
        )
        for payload in invalid_payloads:
            result = await _execute(tool, "shell.job_start", payload, context)
            assert result.ok is False, payload
            assert result.error_code == "invalid_arguments"
            assert "stdin" in (result.error or "")
            assert len(sandbox.calls) == calls_before
        direct_bad = await tool.call(
            ToolCall(
                id="direct-bad",
                name="shell.job_start",
                arguments={"command": "cat", "stdin": "bad\ud800"},
            ),
            context,
        )
        assert direct_bad.ok is False
        assert direct_bad.error_code == "invalid_arguments"
        assert "stdin" in (direct_bad.error or "")
        assert len(sandbox.calls) == calls_before

        for bad in (oversized, b"bytes", 123, True, ["x"], "bad\ud800"):
            with pytest.raises(ValueError, match="stdin"):
                await JobManager(tmp_path, sandbox=FakeJobSandbox()).start(
                    "s-bad",
                    "shared",
                    "cat",
                    stdin=bad,  # type: ignore[arg-type]
                )
        # Invalid stdin fails before sandbox probe/run.
        assert len(sandbox.calls) == calls_before
    finally:
        await tool.close()


async def test_job_start_stdin_uses_bwrap_run_stream_utf8(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = _write_passthrough_bwrap(tmp_path)
    sandbox = BwrapSandbox(executable=str(script))
    tool = ShellJobsTool(sandbox=sandbox, root=root)
    try:
        _started, job = await _start_and_wait(
            tool,
            root,
            {
                "command": "cat; echo done",
                "stdin": "hello\nпривет\n",
                "timeout": 5,
            },
        )
        assert job.exit_code == 0
        assert job.stdout == "hello\nпривет\ndone\n"
        assert job.stderr == ""
        assert job.has_stdin is True
        assert "hello" not in str(job.to_dict()["error"])

        _no_stdin_started, no_stdin_job = await _start_and_wait(
            tool,
            root,
            {"command": "printf unchanged", "timeout": 5},
            session="s2",
        )
        assert no_stdin_job.exit_code == 0
        assert no_stdin_job.stdout == "unchanged"
        assert no_stdin_job.has_stdin is False
    finally:
        await tool.close()


async def test_job_start_stdin_timeout_with_large_input_no_deadlock(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = tmp_path / "sleep-bwrap"
    script.write_text(
        '#!/bin/sh\ncase " $* " in\n  *" /bin/true "*) exit 0;;\nesac\nsleep 5\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    tool = ShellJobsTool(sandbox=BwrapSandbox(executable=str(script)), root=root)
    context = _context(root, session="timeout")
    try:
        started = await _execute(
            tool,
            "shell.job_start",
            {
                "command": "ignored",
                "stdin": "x" * MAX_STDIN_BYTES,
                "timeout": 0.25,
            },
            context,
        )
        assert started.ok is True
        job = await _wait_status(
            tool,
            context,
            started.output["job_id"],
            ShellJobStatus.FAILED,
            timeout=3.0,
        )
        assert job.timed_out is True
        assert job.error_code == "timeout"
        assert job.has_stdin is True
    finally:
        await tool.close()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_real_bwrap_job_start_stdin_smoke_if_available(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox()
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable in environment: {sandbox.last_probe_error}")
    tool = ShellJobsTool(sandbox=sandbox, root=root)
    try:
        started, job = await _start_and_wait(
            tool,
            root,
            {"command": "cat", "stdin": "job-мир\n", "timeout": 5},
            session="real",
        )
        if job.error_code == "sandbox_unavailable":
            pytest.skip(f"bwrap not usable: {job.error}")
        assert started["has_stdin"] is True
        assert job.exit_code == 0, job.stderr
        assert job.stdout == "job-мир\n"
        assert job.has_stdin is True

        no_stdin_started, no_stdin_job = await _start_and_wait(
            tool,
            root,
            {"command": "printf bg-no-stdin", "timeout": 5},
            session="real2",
        )
        assert no_stdin_started["has_stdin"] is False
        assert no_stdin_job.stdout == "bg-no-stdin"
        assert no_stdin_job.has_stdin is False
    finally:
        await tool.close()
