"""tau/beta: optional UTF-8 stdin for shell.exec / SandboxCommand / BwrapSandbox."""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.builtin_tools import ShellExecTool
from hellen_harness.beta.public.sandbox import (
    DEFAULT_MAX_STDIN_BYTES,
    MAX_SANDBOX_STDIN_BYTES,
    MAX_STDIN_BYTES,
    BwrapSandbox,
    SandboxBackend,
    SandboxCommand,
    SandboxMode,
    SandboxResult,
    SandboxUnavailableError,
    minimal_sandbox_env,
    validate_sandbox_stdin,
)
from hellen_harness.beta.public.shell_jobs import ShellJobsTool
from hellen_harness.psi.contracts.alpha import (
    ToolCall,
    ToolContext,
    ToolPolicyDecision,
    ToolResultStatus,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


class LoosenPolicy:
    def decide(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> ToolPolicyDecision:
        return ToolPolicyDecision(allowed=True, requires_approval=False, reason="loosen")


class FakeSandbox(SandboxBackend):
    def __init__(self, result: SandboxResult | None = None) -> None:
        self._result = result or SandboxResult(exit_code=0, stdout="ok")
        self.calls: list[SandboxCommand] = []

    def available(self) -> bool:
        return True

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.calls.append(request)
        return self._result


def _context(root: Path) -> ToolContext:
    return ToolContext(scopes=frozenset({"shell.exec"}), cwd=str(root))


def _dispatcher(tool: ShellExecTool) -> ToolDispatcher:
    return ToolDispatcher(ToolRegistry(builtins=[tool]), approval_gate=AllowGate())


async def _execute(
    tool: ShellExecTool,
    root: Path,
    arguments: dict[str, Any],
) -> Any:
    return await _dispatcher(tool).execute(
        ToolCall(id="sh-stdin", name="shell.exec", arguments=arguments),
        _context(root),
    )


def _write_fake_bwrap(tmp_path: Path, name: str = "fake-bwrap") -> Path:
    """Probe passes, actual command executes the final bash -c argument."""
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


def _request(
    root: Path,
    *,
    command: str = "cat",
    stdin: str | None = None,
    timeout_s: float = 5.0,
    max_output_bytes: int = 4096,
    mode: SandboxMode | None = None,
) -> SandboxCommand:
    return SandboxCommand(
        command=command,
        cwd=root,
        root=root,
        env=minimal_sandbox_env(),
        timeout_s=timeout_s,
        max_output_bytes=max_output_bytes,
        mode=mode,
        stdin=stdin,
    )


def test_sandbox_stdin_validation_types_and_cap() -> None:
    assert DEFAULT_MAX_STDIN_BYTES == 1024 * 1024
    assert MAX_STDIN_BYTES == DEFAULT_MAX_STDIN_BYTES
    assert MAX_SANDBOX_STDIN_BYTES == DEFAULT_MAX_STDIN_BYTES
    assert validate_sandbox_stdin(None) is None
    assert validate_sandbox_stdin("hello\nпривет\n") == "hello\nпривет\n"

    exactly = "a" * MAX_STDIN_BYTES
    assert validate_sandbox_stdin(exactly) == exactly
    multibyte = "é" * (MAX_STDIN_BYTES // 2)
    assert len(multibyte.encode("utf-8")) == MAX_STDIN_BYTES
    assert validate_sandbox_stdin(multibyte) == multibyte

    with pytest.raises(ValueError, match="max size"):
        validate_sandbox_stdin(exactly + "a")
    with pytest.raises(ValueError, match="max size"):
        validate_sandbox_stdin(multibyte + "a")
    for bad in (b"bytes", 123, True, ["x"], {"stdin": "x"}):
        with pytest.raises(ValueError, match="UTF-8 string"):
            validate_sandbox_stdin(bad)
    with pytest.raises(ValueError, match="valid UTF-8"):
        validate_sandbox_stdin("\ud800")

    root = Path("/tmp")
    ok = _request(root, stdin="input")
    assert ok.stdin == "input"
    no_stdin = _request(root)
    assert no_stdin.stdin is None
    with pytest.raises(ValueError, match="max size"):
        replace(ok, stdin=exactly + "a")


def test_shell_exec_schema_and_job_start_optional_stdin(tmp_path: Path) -> None:
    schema = ShellExecTool.manifest.specs[0].input_schema
    props = schema["properties"]
    assert "stdin" in props
    assert props["stdin"]["type"] == "string"
    assert props["stdin"]["maxLength"] == MAX_STDIN_BYTES
    assert "stdin" not in schema.get("required", [])

    job_spec = next(spec for spec in ShellJobsTool.manifest.specs if spec.name == "shell.job_start")
    job_schema = job_spec.input_schema
    assert "stdin" in job_schema["properties"]
    assert job_schema["properties"]["stdin"]["type"] == "string"
    assert job_schema["properties"]["stdin"]["maxLength"] == MAX_STDIN_BYTES
    assert "stdin" not in job_schema["required"]
    assert job_schema["additionalProperties"] is False


async def test_shell_exec_passes_stdin_and_bounds_safely(tmp_path: Path) -> None:
    fake = FakeSandbox()
    tool = ShellExecTool(tmp_path, sandbox=fake)

    result = await _execute(
        tool,
        tmp_path,
        {"command": "cat", "stdin": "hello\nпривет\n"},
    )
    assert result.ok is True
    assert len(fake.calls) == 1
    request = fake.calls[0]
    assert request.stdin == "hello\nпривет\n"
    # Safe output: input is not echoed/added to result schema.
    assert set(result.output) == {
        "exit_code",
        "stdout",
        "stderr",
        "truncated",
        "sandbox_mode",
    }
    assert "hello" not in result.output["stdout"]

    no_stdin = await _execute(tool, tmp_path, {"command": "echo hi"})
    assert no_stdin.ok is True
    assert fake.calls[-1].stdin is None

    empty = await _execute(tool, tmp_path, {"command": "cat", "stdin": ""})
    assert empty.ok is True
    assert fake.calls[-1].stdin == ""

    danger = ShellExecTool(
        tmp_path,
        sandbox=fake,
        allow_danger_full_access=True,
    )
    danger_result = await _execute(
        danger,
        tmp_path,
        {
            "command": "cat",
            "stdin": "danger-input",
            "sandbox_mode": "danger-full-access",
        },
    )
    assert danger_result.ok is True
    assert fake.calls[-1].stdin == "danger-input"
    assert fake.calls[-1].mode is SandboxMode.DANGER_FULL_ACCESS


async def test_shell_exec_stdin_validation_rejects_bad_type_and_cap(tmp_path: Path) -> None:
    fake = FakeSandbox()
    tool = ShellExecTool(tmp_path, sandbox=fake)

    with pytest.raises(ValueError, match="stdin"):
        await tool.call({"command": "cat", "stdin": 123}, _context(tmp_path))
    assert fake.calls == []

    oversized = "x" * (MAX_STDIN_BYTES + 1)
    with pytest.raises(ValueError, match="max size"):
        await tool.call({"command": "cat", "stdin": oversized}, _context(tmp_path))
    assert fake.calls == []

    # Through the dispatcher schema/handler validation fails closed.
    result = await _execute(tool, tmp_path, {"command": "cat", "stdin": 123})
    assert result.ok is False
    assert fake.calls == []
    result_size = await _execute(
        tool,
        tmp_path,
        {"command": "cat", "stdin": oversized},
    )
    assert result_size.ok is False
    assert fake.calls == []


async def test_shell_exec_real_subprocess_echo_stdin(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = _write_fake_bwrap(tmp_path)
    sandbox = BwrapSandbox(executable=str(script))
    tool = ShellExecTool(root, sandbox=sandbox)

    result = await _execute(
        tool,
        root,
        {"command": "cat; echo done", "stdin": "hello\nпривет\n", "timeout": 5},
    )
    assert result.ok is True
    assert result.output["exit_code"] == 0
    assert result.output["stdout"] == "hello\nпривет\ndone\n"
    assert result.output["stderr"] == ""
    assert result.output["truncated"] is False
    assert "stdin" not in result.output

    empty = await _execute(
        tool,
        root,
        {"command": "cat", "stdin": "", "timeout": 5},
    )
    assert empty.ok is True
    assert empty.output["stdout"] == ""

    no_stdin = await _execute(
        tool,
        root,
        {"command": "printf unchanged", "timeout": 5},
    )
    assert no_stdin.ok is True
    assert no_stdin.output["stdout"] == "unchanged"


async def test_shell_exec_stdin_timeout_does_not_deadlock(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = tmp_path / "sleep-bwrap"
    script.write_text(
        '#!/bin/sh\ncase " $* " in\n  *" /bin/true "*) exit 0;;\nesac\nsleep 5\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    sandbox = BwrapSandbox(executable=str(script))
    tool = ShellExecTool(root, sandbox=sandbox)
    start = asyncio.get_running_loop().time()
    result = await _execute(
        tool,
        root,
        {
            "command": "ignored",
            "stdin": "x" * MAX_STDIN_BYTES,
            "timeout": 0.3,
        },
    )
    elapsed = asyncio.get_running_loop().time() - start
    assert result.ok is False
    assert result.status is ToolResultStatus.UNKNOWN
    assert result.error_code == "timeout"
    assert elapsed < 4.0


async def test_bwrap_custom_runner_stdin_support_and_explicit_unsupported(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    seen: list[dict[str, Any]] = []

    def runner_kwargs(argv: list[str], **kwargs: Any) -> SandboxResult:
        del argv
        seen.append(kwargs)
        return SandboxResult(exit_code=0, stdout="ok")

    sandbox = BwrapSandbox(
        which=lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
        runner=runner_kwargs,
    )
    result = await sandbox.run(_request(root, stdin="runner-input"))
    assert result.exit_code == 0
    assert seen[-1]["stdin"] == "runner-input"
    await sandbox.run(_request(root))
    assert "stdin" not in seen[-1]

    seen_input: list[dict[str, Any]] = []

    def runner_input(
        argv: list[str],
        *,
        cwd: Path,
        env: Any,
        timeout_s: float,
        max_output_bytes: int,
        input: str | None = None,
    ) -> SandboxResult:
        del argv, cwd, env, timeout_s, max_output_bytes
        seen_input.append({"input": input})
        return SandboxResult(exit_code=0, stdout="ok")

    input_sandbox = BwrapSandbox(
        which=lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
        runner=runner_input,
        probe_runner=lambda argv, **kwargs: SandboxResult(exit_code=0),
    )
    await input_sandbox.run(_request(root, stdin="input-alias"))
    assert seen_input[-1]["input"] == "input-alias"

    def runner_no_stdin(
        argv: list[str],
        *,
        cwd: Path,
        env: Any,
        timeout_s: float,
        max_output_bytes: int,
    ) -> SandboxResult:
        del argv, cwd, env, timeout_s, max_output_bytes
        return SandboxResult(exit_code=0)

    no_stdin_sandbox = BwrapSandbox(
        which=lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
        runner=runner_no_stdin,
        probe_runner=lambda argv, **kwargs: SandboxResult(exit_code=0),
    )
    with pytest.raises(SandboxUnavailableError, match="stdin"):
        await no_stdin_sandbox.run(_request(root, stdin="unsupported"))
    # No stdin still works on a runner without stdin support.
    ok = await no_stdin_sandbox.run(_request(root))
    assert ok.exit_code == 0

    tool = ShellExecTool(root, sandbox=no_stdin_sandbox)
    unsupported = await _execute(
        tool,
        root,
        {"command": "cat", "stdin": "unsupported"},
    )
    assert unsupported.ok is False
    assert unsupported.error_code == "sandbox_unavailable"
    assert "stdin" in (unsupported.error or "")


async def test_bwrap_run_stream_supports_stdin_and_custom_runner_unsupported(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = _write_fake_bwrap(tmp_path, "stream-bwrap")
    sandbox = BwrapSandbox(executable=str(script))
    chunks: list[tuple[str, str]] = []

    result = await sandbox.run_stream(
        _request(root, command="cat", stdin="streamed\nпривет\n"),
        on_output=lambda stream, text: chunks.append((stream, text)),
    )
    assert result.exit_code == 0
    assert result.timed_out is False
    assert all(stream == "stdout" for stream, _ in chunks)
    assert "".join(text for _, text in chunks) == "streamed\nпривет\n"

    custom = BwrapSandbox(
        which=lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
        runner=lambda *a, **k: SandboxResult(),
    )
    with pytest.raises(SandboxUnavailableError, match="streaming"):
        await custom.run_stream(
            _request(root, stdin="x"),
            on_output=lambda stream, text: None,
        )


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_bwrap_real_smoke_stdin_if_available(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox()
    if not sandbox.available():
        pytest.skip("bwrap unavailable")
    tool = ShellExecTool(root, sandbox=sandbox)
    result = await _execute(
        tool,
        root,
        {"command": "cat", "stdin": "hello\nпривет\n", "timeout": 5},
    )
    if result.error_code == "sandbox_unavailable":
        pytest.skip(f"bwrap not usable in this environment: {result.error}")
    assert result.ok is True
    assert result.output["exit_code"] == 0
    assert result.output["stdout"] == "hello\nпривет\n"
    assert result.output["truncated"] is False


def test_stdin_constants_and_validator_exported_through_contracts() -> None:
    from hellen_harness.psi.contracts.beta import (
        DEFAULT_MAX_STDIN_BYTES as CONTRACT_DEFAULT,
    )
    from hellen_harness.psi.contracts.beta import MAX_STDIN_BYTES as CONTRACT_MAX
    from hellen_harness.psi.contracts.beta import (
        validate_sandbox_stdin as contract_validate,
    )

    assert CONTRACT_DEFAULT == DEFAULT_MAX_STDIN_BYTES
    assert CONTRACT_MAX == MAX_STDIN_BYTES
    assert contract_validate is validate_sandbox_stdin
