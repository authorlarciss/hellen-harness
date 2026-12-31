"""tau/beta: optional PTY mode in ShellExecTool (shell.exec)."""

from __future__ import annotations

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
    SandboxRlimits,
)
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
        return ToolPolicyDecision(allowed=True, requires_approval=False, reason="allow")


class FakeSandbox(SandboxBackend):
    def __init__(self, result: SandboxResult | None = None) -> None:
        self._result = result or SandboxResult(exit_code=0, stdout="ok")
        self.calls: list[SandboxCommand] = []

    def available(self) -> bool:
        return True

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.calls.append(request)
        return self._result


class DegradedFakeSandbox(FakeSandbox):
    pty_available = False
    pty_degraded = True
    pty_warnings = ("pty fallback: util-linux script is unavailable; running without PTY",)


class MetadataFakeSandbox(FakeSandbox):
    @property
    def pty_metadata(self) -> dict[str, Any]:
        return {
            "available": True,
            "enabled": True,
            "degraded": False,
            "warnings": [],
        }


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
        ToolCall(id="pty-exec", name="shell.exec", arguments=arguments),
        _context(root),
    )


def _pass_through_bwrap(tmp_path: Path, name: str = "fake-bwrap") -> Path:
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


def test_shell_exec_pty_schema_validation_and_default_unchanged(tmp_path: Path) -> None:
    schema = ShellExecTool.manifest.specs[0].input_schema
    assert "pty" in schema["properties"]
    assert schema["properties"]["pty"]["type"] == "boolean"
    assert "pty" not in schema.get("required", [])

    sandbox = FakeSandbox()
    tool = ShellExecTool(tmp_path, sandbox=sandbox)
    import asyncio

    result = asyncio.run(_execute(tool, tmp_path, {"command": "echo ok"}))
    assert result.ok is True
    assert result.output == {
        "exit_code": 0,
        "stdout": "ok",
        "stderr": "",
        "truncated": False,
        "sandbox_mode": "workspace-write",
    }
    assert sandbox.calls[0].pty is False

    pty_result = asyncio.run(_execute(tool, tmp_path, {"command": "echo ok", "pty": True}))
    assert pty_result.ok is True
    assert sandbox.calls[-1].pty is True
    assert pty_result.output["pty_requested"] is True
    assert pty_result.output["pty_effective"] is True
    assert pty_result.output["pty_degraded"] is False
    assert pty_result.output["pty_warnings"] == []
    assert pty_result.output["warnings"] == []

    with pytest.raises(ValueError, match="pty"):
        asyncio.run(tool.call({"command": "echo x", "pty": "yes"}, _context(tmp_path)))
    assert len(sandbox.calls) == 2
    bad = asyncio.run(_execute(tool, tmp_path, {"command": "echo x", "pty": "yes"}))
    assert bad.ok is False
    assert bad.error_code == "invalid_arguments"
    assert len(sandbox.calls) == 2


async def test_shell_exec_pty_metadata_degraded_and_mapping(tmp_path: Path) -> None:
    degraded_sandbox = DegradedFakeSandbox()
    degraded_tool = ShellExecTool(tmp_path, sandbox=degraded_sandbox)
    degraded = await _execute(
        degraded_tool,
        tmp_path,
        {"command": "test -t 1 && echo tty || echo no-tty", "pty": True},
    )
    assert degraded.ok is True
    assert degraded_sandbox.calls[0].pty is True
    assert degraded.output["pty_requested"] is True
    assert degraded.output["pty_effective"] is False
    assert degraded.output["pty_degraded"] is True
    assert degraded.output["pty_warnings"]
    assert "script" in degraded.output["pty_warnings"][0]
    assert degraded.output["warnings"] == degraded.output["pty_warnings"]

    metadata_sandbox = MetadataFakeSandbox()
    metadata_tool = ShellExecTool(tmp_path, sandbox=metadata_sandbox)
    metadata = await _execute(
        metadata_tool,
        tmp_path,
        {"command": "echo ok", "pty": True},
    )
    assert metadata.output["pty_requested"] is True
    assert metadata.output["pty_effective"] is True
    assert metadata.output["pty_degraded"] is False
    assert metadata.output["pty_warnings"] == []


async def test_shell_exec_pty_missing_script_degrades_fallback(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    bwrap_script = _pass_through_bwrap(tmp_path)

    def which(name: str) -> str | None:
        return {
            str(bwrap_script): str(bwrap_script),
            "bash": "/bin/bash",
        }.get(name)

    sandbox = BwrapSandbox(
        executable=str(bwrap_script),
        which=which,
        seccomp=False,
        rlimits=SandboxRlimits(),
        landlock="off",
    )
    tool = ShellExecTool(root, sandbox=sandbox)
    result = await _execute(
        tool,
        root,
        {
            "command": "test -t 1 && echo tty || echo no-tty",
            "pty": True,
            "timeout": 5,
        },
    )
    assert result.ok is True
    assert result.output["stdout"].strip() == "no-tty"
    assert result.output["pty_requested"] is True
    assert result.output["pty_effective"] is False
    assert result.output["pty_degraded"] is True
    assert any("script" in warning for warning in result.output["pty_warnings"])
    sandbox.close()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_real_bwrap_shell_exec_pty_and_inputs_smoke(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox(landlock="required", rlimits=SandboxRlimits())
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable: {sandbox.last_probe_error}")
    if not sandbox.pty_available:
        pytest.skip("util-linux script unavailable")
    tool = ShellExecTool(root, sandbox=sandbox)
    try:
        pty_result = await _execute(
            tool,
            root,
            {
                "command": "echo written > out.txt && test -t 1 && echo tty",
                "pty": True,
                "timeout": 5,
            },
        )
        if pty_result.error_code == "sandbox_unavailable":
            pytest.skip(f"bwrap not usable: {pty_result.error}")
        assert pty_result.ok is True, pty_result.error
        assert pty_result.output["exit_code"] == 0
        assert "tty" in pty_result.output["stdout"]
        assert pty_result.output["pty_requested"] is True
        assert pty_result.output["pty_effective"] is True
        assert pty_result.output["pty_degraded"] is False
        assert (root / "out.txt").read_text(encoding="utf-8").strip() == "written"

        plain = await _execute(
            tool,
            root,
            {
                "command": "test -t 1 && echo tty || echo no-tty",
                "timeout": 5,
            },
        )
        assert plain.ok is True
        assert "no-tty" in plain.output["stdout"]
        assert "pty_requested" not in plain.output

        stdin_result = await _execute(
            tool,
            root,
            {
                "command": "cat",
                "stdin": "hello-pty\n",
                "pty": True,
                "timeout": 5,
            },
        )
        assert stdin_result.ok is True
        assert "hello-pty" in stdin_result.output["stdout"]
        assert stdin_result.output["pty_effective"] is True

        timed = await _execute(
            tool,
            root,
            {
                "command": "sleep 5",
                "pty": True,
                "timeout": 0.25,
            },
        )
        assert timed.ok is False
        assert timed.status is ToolResultStatus.UNKNOWN
        assert timed.error_code == "timeout"
        assert timed.output["pty_requested"] is True
        assert timed.output["pty_effective"] is True
        assert timed.output["pty_degraded"] is False

        danger_tool = ShellExecTool(
            root,
            sandbox=BwrapSandbox(
                landlock="required",
                rlimits=SandboxRlimits(),
                seccomp=False,
                allow_danger_full_access=True,
            ),
            allow_danger_full_access=True,
        )
        danger = await _execute(
            danger_tool,
            root,
            {
                "command": "test -t 1 && echo danger-tty",
                "pty": True,
                "sandbox_mode": "danger-full-access",
                "timeout": 5,
            },
        )
        assert danger.ok is True, danger.error
        assert "danger-tty" in danger.output["stdout"]
        assert danger.output["pty_effective"] is True
        danger_sandbox = danger_tool.sandbox
        if isinstance(danger_sandbox, BwrapSandbox):
            danger_sandbox.close()
    finally:
        sandbox.close()
