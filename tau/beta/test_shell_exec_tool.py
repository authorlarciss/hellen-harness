"""tau/beta: shell.exec tool with fail-closed sandbox abstraction."""

from __future__ import annotations

import asyncio
import shlex
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.builtin_tools import ShellExecTool
from hellen_harness.beta.public.sandbox import (
    BwrapSandbox,
    SandboxBackend,
    SandboxCommand,
    SandboxResult,
    SandboxUnavailableError,
)
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    ToolCall,
    ToolContext,
    ToolPolicyDecision,
    ToolResultStatus,
    ToolRisk,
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
    def __init__(
        self,
        *,
        available: bool = True,
        result: SandboxResult | None = None,
        unavailable_on_run: bool = False,
    ) -> None:
        self._available = available
        self._result = result or SandboxResult(exit_code=0, stdout="ok")
        self._unavailable_on_run = unavailable_on_run
        self.calls: list[SandboxCommand] = []

    def available(self) -> bool:
        return self._available

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.calls.append(request)
        if self._unavailable_on_run:
            raise SandboxUnavailableError("namespaces not permitted")
        return self._result


def _context(root: Path, *, scopes: frozenset[str] | None = None) -> ToolContext:
    return ToolContext(
        scopes=scopes if scopes is not None else frozenset({"shell.exec"}),
        cwd=str(root),
    )


def _dispatcher(
    tool: ShellExecTool,
    *,
    approval: bool = True,
    policy: Any = None,
) -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate() if approval else None,
        policy=policy,
    )


async def _execute(
    tool: ShellExecTool,
    root: Path,
    arguments: dict[str, Any],
    *,
    approval: bool = True,
    policy: Any = None,
    scopes: frozenset[str] | None = None,
) -> Any:
    dispatcher = _dispatcher(tool, approval=approval, policy=policy)
    return await dispatcher.execute(
        ToolCall(id="sh-1", name="shell.exec", arguments=arguments),
        _context(root, scopes=scopes),
    )


def test_shell_exec_manifest_and_optional_registration(tmp_path: Path) -> None:
    spec = ShellExecTool.manifest.specs[0]
    assert spec.name == "shell.exec"
    assert spec.risk is ToolRisk.EXECUTE
    assert spec.scopes == ("shell.exec",)
    assert spec.requires_approval is True
    props = spec.input_schema["properties"]
    for key in ("command", "cwd", "timeout", "max_output_bytes"):
        assert key in props

    assert "shell.exec" not in {item.spec.name for item in ToolRegistry().available}
    fake = FakeSandbox()
    registry = ToolRegistry(shell_sandbox=fake, shell_root=tmp_path)
    assert registry.get("shell.exec").spec.name == "shell.exec"
    assert registry.get("shell.exec").spec.requires_approval is True


async def test_shell_exec_build_runtime_registration(tmp_path: Path) -> None:
    default_runtime = await build_runtime(tmp_path / "l1", tmp_path / "m1")
    if default_runtime.tool_registry is not None:
        assert "shell.exec" not in {
            item.spec.name for item in default_runtime.tool_registry.available
        }

    fake = FakeSandbox()
    runtime = await build_runtime(
        tmp_path / "l2",
        tmp_path / "m2",
        shell_sandbox=fake,
        shell_root=tmp_path,
    )
    assert runtime.tool_registry is not None
    assert runtime.tool_registry.get("shell.exec").spec.scopes == ("shell.exec",)
    assert runtime.tool_loop is not None


async def test_shell_exec_fail_closed_without_sandbox_or_available(tmp_path: Path) -> None:
    tool = ShellExecTool(tmp_path, sandbox=None)
    result = await _execute(tool, tmp_path, {"command": "echo hi"})
    assert result.ok is False
    assert result.status is ToolResultStatus.OK
    assert result.error_code == "sandbox_unavailable"

    fake = FakeSandbox(available=False)
    tool2 = ShellExecTool(tmp_path, sandbox=fake)
    result2 = await _execute(tool2, tmp_path, {"command": "echo hi"})
    assert result2.ok is False
    assert result2.status is ToolResultStatus.OK
    assert result2.error_code == "sandbox_unavailable"
    assert fake.calls == []

    raising = FakeSandbox(unavailable_on_run=True)
    result3 = await _execute(
        ShellExecTool(tmp_path, sandbox=raising),
        tmp_path,
        {"command": "echo hi"},
    )
    assert result3.ok is False
    assert result3.error_code == "sandbox_unavailable"
    assert len(raising.calls) == 1


async def test_shell_exec_requires_approval_before_handler(tmp_path: Path) -> None:
    fake = FakeSandbox()
    tool = ShellExecTool(tmp_path, sandbox=fake)
    dispatcher = _dispatcher(tool, approval=False)
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(
            ToolCall(id="sh-1", name="shell.exec", arguments={"command": "echo hi"}),
            _context(tmp_path),
        )
    assert fake.calls == []

    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(id="sh-2", name="shell.exec", arguments={"command": "echo hi"}),
            _context(tmp_path, scopes=frozenset()),
        )
    assert fake.calls == []

    approved = await _execute(tool, tmp_path, {"command": "echo hi"})
    assert approved.ok is True
    assert len(fake.calls) == 1

    loosened = await _execute(
        tool,
        tmp_path,
        {"command": "echo hi"},
        approval=False,
        policy=LoosenPolicy(),
    )
    assert loosened.ok is True
    assert len(fake.calls) == 2


async def test_shell_exec_nonzero_exit_is_ok_and_truncates_output(tmp_path: Path) -> None:
    fake = FakeSandbox(
        result=SandboxResult(
            exit_code=7,
            stdout="o" * 100,
            stderr="e" * 100,
            truncated=False,
        )
    )
    tool = ShellExecTool(tmp_path, sandbox=fake)
    result = await _execute(
        tool,
        tmp_path,
        {"command": "exit 7", "max_output_bytes": 10},
    )
    assert result.ok is True
    assert result.status is ToolResultStatus.OK
    assert result.error_code is None
    assert isinstance(result.output, dict)
    assert result.output["exit_code"] == 7
    assert result.output["truncated"] is True
    assert len((result.output["stdout"] + result.output["stderr"]).encode("utf-8")) <= 10

    timed = FakeSandbox(
        result=SandboxResult(
            exit_code=None,
            stdout="partial",
            stderr="oops",
            truncated=False,
            timed_out=True,
        )
    )
    timeout_result = await _execute(
        ShellExecTool(tmp_path, sandbox=timed),
        tmp_path,
        {"command": "sleep 5", "timeout": 0.1},
    )
    assert timeout_result.ok is False
    assert timeout_result.status is ToolResultStatus.UNKNOWN
    assert timeout_result.error_code == "timeout"
    assert timeout_result.output["stdout"] == "partial"
    assert timeout_result.output["stderr"] == "oops"


async def test_shell_exec_env_scrub_and_cwd_confinement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "ws"
    sub = root / "sub"
    outside = tmp_path / "outside"
    sub.mkdir(parents=True)
    outside.mkdir()
    monkeypatch.setenv("SECRET_TOKEN", "top-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/ssh-agent.sock")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid")
    fake = FakeSandbox(result=SandboxResult(exit_code=0, stdout="done"))
    tool = ShellExecTool(root, sandbox=fake)

    result = await _execute(
        tool,
        root,
        {"command": "pwd", "cwd": "sub", "timeout_s": 5, "max_output_bytes": 1234},
    )
    assert result.ok is True
    assert len(fake.calls) == 1
    request = fake.calls[0]
    assert request.command == "pwd"
    assert request.cwd == sub
    assert request.root == root
    assert request.timeout_s == 5.0
    assert request.max_output_bytes == 1234
    assert "SECRET_TOKEN" not in request.env
    assert "AWS_SECRET_ACCESS_KEY" not in request.env
    assert "SSH_AUTH_SOCK" not in request.env
    assert "HTTP_PROXY" not in request.env
    assert all("secret" not in value for value in request.env.values())
    assert request.env["HOME"] == "/tmp"
    assert request.env["TMPDIR"] == "/tmp"

    escape = await _execute(
        tool,
        root,
        {"command": "pwd", "cwd": "../outside"},
    )
    assert escape.ok is False
    assert "escapes" in (escape.error or "")
    assert len(fake.calls) == 1

    link = root / "link-outside"
    link.symlink_to(outside, target_is_directory=True)
    symlink_escape = await _execute(
        tool,
        root,
        {"command": "pwd", "cwd": "link-outside"},
    )
    assert symlink_escape.ok is False
    assert "escapes" in (symlink_escape.error or "")

    conflict = await _execute(
        tool,
        root,
        {"command": "pwd", "cwd": "sub", "workdir": "outside"},
    )
    assert conflict.ok is False


async def test_bwrap_build_command_env_and_fake_runner(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    sub = root / "sub"
    sub.mkdir(parents=True)
    seen: list[tuple[list[str], dict[str, Any]]] = []

    def runner(argv: list[str], **kwargs: Any) -> SandboxResult:
        seen.append((argv, kwargs))
        return SandboxResult(exit_code=3, stdout="out", stderr="err")

    sandbox = BwrapSandbox(
        which=lambda name: {
            "bwrap": "/usr/bin/bwrap",
            "bash": "/bin/bash",
        }.get(name),
        runner=runner,
    )
    tool = ShellExecTool(root, sandbox=sandbox)
    result = await _execute(
        tool,
        root,
        {"command": "echo hi", "cwd": "sub", "timeout": 5, "max_output_bytes": 50},
    )
    assert result.ok is True
    assert result.output["exit_code"] == 3
    assert len(seen) == 1
    argv, kwargs = seen[0]
    assert argv[0] == "/usr/bin/bwrap"
    assert "--unshare-net" in argv
    assert "--ro-bind" in argv and "/" in argv
    assert "--bind" in argv and str(root) in argv
    assert "--chdir" in argv and str(sub) in argv
    assert argv[-5:] == ["/bin/bash", "--noprofile", "--norc", "-c", "echo hi"]
    assert kwargs["cwd"] == root
    assert kwargs["timeout_s"] == 5.0
    assert kwargs["max_output_bytes"] == 50
    assert "SECRET_TOKEN" not in kwargs["env"]
    assert kwargs["env"]["HOME"] == "/tmp"

    missing_runner_calls: list[Any] = []

    def never_called(*args: Any, **kwargs: Any) -> SandboxResult:
        missing_runner_calls.append((args, kwargs))
        return SandboxResult()

    unavailable = BwrapSandbox(
        which=lambda name: None,
        runner=never_called,
    )
    unavailable_result = await _execute(
        ShellExecTool(root, sandbox=unavailable),
        root,
        {"command": "echo hi"},
    )
    assert unavailable_result.ok is False
    assert unavailable_result.error_code == "sandbox_unavailable"
    assert missing_runner_calls == []


async def test_bwrap_subprocess_timeout_kills_process_group(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    pid_file = tmp_path / "pids.txt"
    script = tmp_path / "fake-bwrap"
    pid_arg = shlex.quote(str(pid_file))
    script.write_text(
        "#!/bin/sh\n"
        'case " $* " in\n'
        '  *" /bin/true "*) exit 0;;\n'
        "esac\n"
        f"echo $$ >> {pid_arg}\n"
        "sleep 5 &\n"
        f"echo $! >> {pid_arg}\n"
        "wait\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    sandbox = BwrapSandbox(executable=str(script))
    tool = ShellExecTool(root, sandbox=sandbox)
    result = await _execute(
        tool,
        root,
        {"command": "ignored", "timeout": 0.3},
    )
    assert result.ok is False
    assert result.status is ToolResultStatus.UNKNOWN
    assert result.error_code == "timeout"
    pids = [int(line) for line in pid_file.read_text().splitlines() if line.strip()]
    assert len(pids) >= 2
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline:
        if not any(_process_alive(pid) for pid in pids):
            break
        await asyncio.sleep(0.05)
    assert not any(_process_alive(pid) for pid in pids)


def _process_alive(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return False
    try:
        state = stat_path.read_text(encoding="utf-8").split()[2]
    except (IndexError, OSError):
        return False
    return state != "Z"


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_bwrap_smoke_if_available(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox()
    if not sandbox.available():
        pytest.skip("bwrap unavailable")
    tool = ShellExecTool(root, sandbox=sandbox)
    result = await _execute(
        tool,
        root,
        {"command": "printf hello", "timeout": 5},
    )
    if result.error_code == "sandbox_unavailable":
        pytest.skip(f"bwrap not usable in this environment: {result.error}")
    assert result.ok is True
    assert result.output["exit_code"] == 0
    assert "hello" in result.output["stdout"]
    assert result.output["truncated"] is False


async def test_bwrap_probe_failure_is_sandbox_unavailable(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = tmp_path / "bad-bwrap"
    script.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    script.chmod(0o755)
    sandbox = BwrapSandbox(executable=str(script))
    assert sandbox.available() is True
    assert sandbox.probe() is False
    assert sandbox.last_probe_error is not None
    tool = ShellExecTool(root, sandbox=sandbox)
    result = await _execute(tool, root, {"command": "ignored"})
    assert result.ok is False
    assert result.status is ToolResultStatus.OK
    assert result.error_code == "sandbox_unavailable"
    assert "probe" in (result.error or "").lower()


async def test_bwrap_probe_success_nonzero_command_is_not_sandbox_error(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    script = tmp_path / "probe-ok-bwrap"
    script.write_text(
        '#!/bin/sh\ncase " $* " in\n  *" /bin/true "*) exit 0;;\nesac\nexit 7\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    sandbox = BwrapSandbox(executable=str(script))
    assert sandbox.probe() is True
    tool = ShellExecTool(root, sandbox=sandbox)
    result = await _execute(tool, root, {"command": "ignored"})
    assert result.ok is True
    assert result.status is ToolResultStatus.OK
    assert result.output["exit_code"] == 7


async def test_bwrap_probe_runner_failure(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    calls: list[Any] = []

    def probe_runner(argv: list[str], **kwargs: Any) -> SandboxResult:
        calls.append((argv, kwargs))
        return SandboxResult(exit_code=1, stderr="namespace denied")

    sandbox = BwrapSandbox(
        which=lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
        runner=lambda *a, **k: SandboxResult(exit_code=0, stdout="should not run"),
        probe_runner=probe_runner,
    )
    assert sandbox.probe() is False
    tool = ShellExecTool(root, sandbox=sandbox)
    result = await _execute(tool, root, {"command": "ignored"})
    assert result.ok is False
    assert result.error_code == "sandbox_unavailable"
    assert len(calls) >= 1
    assert all(any(str(part) == "/bin/true" for part in argv) for argv, _kwargs in calls)
    assert result.output is None
