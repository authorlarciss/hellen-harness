"""tau/beta: P1 sandbox modes (read-only/workspace-write/danger), rlimits, config."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.builtin_tools import ShellExecTool
from hellen_harness.beta.public.sandbox import (
    DEFAULT_RLIMITS,
    BwrapSandbox,
    SandboxBackend,
    SandboxCommand,
    SandboxDangerFullAccessError,
    SandboxMode,
    SandboxResult,
    SandboxRlimits,
    coerce_sandbox_mode,
    minimal_sandbox_env,
)
from hellen_harness.beta.public.shell_jobs import JobManager, ShellJobsTool
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ToolCall,
    ToolContext,
)
from hellen_harness.psi.contracts.beta import (
    SandboxMode as ContractSandboxMode,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

PNG = b"not-used"


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


class FakeModeSandbox(SandboxBackend):
    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self.calls: list[SandboxCommand] = []

    def available(self) -> bool:
        return self._available

    async def run(self, request: SandboxCommand) -> SandboxResult:
        self.calls.append(request)
        return SandboxResult(exit_code=0, stdout="ok")


async def _wait_fake_calls(fake: FakeModeSandbox, count: int) -> None:
    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline:
        if len(fake.calls) >= count:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"fake sandbox calls did not reach {count}: {len(fake.calls)}")


def _limits(request: SandboxCommand) -> SandboxRlimits:
    assert request.rlimits is not None
    return SandboxRlimits.coerce(request.rlimits)


def _request(root: Path, *, mode: SandboxMode | str | None = None) -> SandboxCommand:
    return SandboxCommand(
        command="echo ok",
        cwd=root,
        root=root,
        env=minimal_sandbox_env(),
        timeout_s=5.0,
        max_output_bytes=4096,
        mode=mode,
    )


def _which_bwrap(name: str) -> str | None:
    return {
        "bwrap": "/usr/bin/bwrap",
        "bash": "/bin/bash",
        "prlimit": "/usr/bin/prlimit",
    }.get(name)


def _context(
    root: Path,
    *,
    metadata: dict[str, Any] | None = None,
    sandbox_mode: str | None = None,
    scopes: frozenset[str] | None = None,
) -> ToolContext:
    return ToolContext(
        scopes=scopes if scopes is not None else frozenset({"shell.exec", "shell.jobs"}),
        cwd=str(root),
        metadata=metadata or {},
        sandbox_mode=sandbox_mode,
    )


def _dispatcher(tool: Any, *, approval: bool = True) -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate() if approval else None,
    )


async def _execute(
    tool: Any,
    root: Path,
    arguments: dict[str, Any],
    *,
    context: ToolContext | None = None,
    approval: bool = True,
) -> Any:
    dispatcher = _dispatcher(tool, approval=approval)
    return await dispatcher.execute(
        ToolCall(id="call-1", name=tool.manifest.specs[0].name, arguments=arguments),
        context or _context(root),
    )


def test_sandbox_mode_and_rlimit_types_and_aliases() -> None:
    assert SandboxMode.READ_ONLY.value == "read-only"
    assert SandboxMode.WORKSPACE_WRITE.value == "workspace-write"
    assert SandboxMode.DANGER_FULL_ACCESS.value == "danger-full-access"
    assert ContractSandboxMode is SandboxMode
    for raw, expected in (
        ("read-only", SandboxMode.READ_ONLY),
        ("read_only", SandboxMode.READ_ONLY),
        ("workspace-write", SandboxMode.WORKSPACE_WRITE),
        ("workspace_write", SandboxMode.WORKSPACE_WRITE),
        ("danger-full-access", SandboxMode.DANGER_FULL_ACCESS),
        ("danger_full_access", SandboxMode.DANGER_FULL_ACCESS),
    ):
        assert coerce_sandbox_mode(raw) is expected
    with pytest.raises(ValueError):
        coerce_sandbox_mode("unknown-mode")

    rlimits = SandboxRlimits(
        cpu=2,
        as_bytes=128 * 1024 * 1024,
        nproc=32,
        nofile=64,
    )
    assert rlimits.cpu_seconds == rlimits.cpu == rlimits.cpu_s == 2
    assert rlimits.address_space_bytes == rlimits.as_bytes == 128 * 1024 * 1024
    assert rlimits.max_processes == rlimits.nproc == 32
    assert rlimits.open_files == rlimits.nofile == 64
    assert rlimits.prlimit_args() == [
        "--cpu=2",
        "--as=134217728",
        "--nproc=32",
        "--nofile=64",
    ]
    assert rlimits.ulimit_commands() == [
        "ulimit -t 2",
        "ulimit -v 131072",
        "ulimit -u 32",
        "ulimit -n 64",
    ]
    assert SandboxRlimits(address_space_mb=64).address_space_bytes == 64 * 1024 * 1024
    assert SandboxRlimits.coerce({"cpu_seconds": 1, "nofile": 10}).open_files == 10
    assert SandboxRlimits().is_empty() is True
    assert DEFAULT_RLIMITS.cpu_seconds is not None
    with pytest.raises(ValueError):
        SandboxRlimits(cpu=0)
    with pytest.raises(ValueError):
        SandboxRlimits(cpu=1, cpu_seconds=2)


def test_bwrap_legacy_default_and_read_only_workspace_write_modes(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    sub = root / "sub"
    sub.mkdir(parents=True)
    sandbox = BwrapSandbox(
        which=_which_bwrap,
        runner=lambda *a, **k: SandboxResult(),
    )
    assert sandbox.mode == SandboxMode.WORKSPACE_WRITE
    legacy = sandbox.build_command(_request(root))
    assert ("--bind", str(root), str(root)) in list(
        zip(legacy, legacy[1:], legacy[2:], strict=False)
    )
    assert "--ro-bind" in legacy and "--unshare-net" in legacy
    assert "--cap-drop" in legacy and "--unshare-all" not in legacy
    assert "--unshare-user" in legacy and "--disable-userns" in legacy
    assert "--tmpfs" in legacy
    assert legacy[-5:] == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]
    assert "/usr/bin/prlimit" in legacy
    assert "--cpu=30" in legacy and "--as=1073741824" in legacy

    read_only_backend = BwrapSandbox(
        which=_which_bwrap,
        runner=lambda *a, **k: SandboxResult(),
        allow_network=True,
        mode=SandboxMode.READ_ONLY,
    )
    assert read_only_backend.mode == SandboxMode.READ_ONLY
    ro = read_only_backend.build_command(_request(root))
    triples = list(zip(ro, ro[1:], ro[2:], strict=False))
    assert ("--ro-bind", str(root), str(root)) in triples
    assert ("--bind", str(root), str(root)) not in triples
    assert "--unshare-net" in ro  # read-only denies network even if allow_network=True
    assert "--cap-drop" in ro and "--unshare-user" in ro
    assert ro[-5:] == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]
    # Request mode overrides backend default.
    ro_request = sandbox.build_command(_request(root, mode=SandboxMode.READ_ONLY))
    assert ("--ro-bind", str(root), str(root)) in list(
        zip(ro_request, ro_request[1:], ro_request[2:], strict=False)
    )
    assert "--unshare-net" in ro_request

    write_net = BwrapSandbox(
        which=_which_bwrap,
        runner=lambda *a, **k: SandboxResult(),
        allow_network=True,
    )
    net_argv = write_net.build_command(_request(root, mode=SandboxMode.WORKSPACE_WRITE))
    assert "--unshare-net" not in net_argv
    assert ("--bind", str(root), str(root)) in list(
        zip(net_argv, net_argv[1:], net_argv[2:], strict=False)
    )

    # Probe carries read-only/workspace mode network and hardening flags.
    ro_backend = BwrapSandbox(
        which=_which_bwrap,
        mode=SandboxMode.READ_ONLY,
        probe_runner=lambda argv, **kwargs: SandboxResult(exit_code=0),
    )
    assert ro_backend.probe() is True
    ro_probe = ro_backend._probe_command_for("/usr/bin/bwrap", ro_backend._selected_hardening)
    assert "--unshare-net" in ro_probe
    assert "/bin/true" in ro_probe
    assert "--cap-drop" in ro_probe


def test_bwrap_danger_full_access_fail_closed_and_explicit_opt_in(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    calls: list[Any] = []

    def runner(argv: list[str], **kwargs: Any) -> SandboxResult:
        calls.append((argv, kwargs))
        return SandboxResult(exit_code=0, stdout="danger")

    denied = BwrapSandbox(
        which=_which_bwrap,
        runner=runner,
        mode=SandboxMode.DANGER_FULL_ACCESS,
    )
    assert denied.probe() is False
    assert "danger-full-access" in (denied.last_probe_error or "")
    with pytest.raises(SandboxDangerFullAccessError) as exc_info:
        denied.build_command(_request(root))
    assert exc_info.value.error_code == "danger_full_access_denied"
    assert calls == []

    async def denied_run() -> None:
        with pytest.raises(SandboxDangerFullAccessError):
            await denied.run(_request(root))

    asyncio.run(denied_run())
    assert calls == []

    # Request-level danger is fail-closed on a workspace-write backend without opt-in.
    workspace = BwrapSandbox(which=_which_bwrap, runner=runner)
    with pytest.raises(SandboxDangerFullAccessError):
        workspace.build_command(_request(root, mode=SandboxMode.DANGER_FULL_ACCESS))

    # Explicit opt-in bypasses bwrap (works even if bwrap is absent) and no network/mount flags.
    allowed = BwrapSandbox(
        which=lambda name: "/bin/bash" if name == "bash" else None,
        runner=runner,
        mode=SandboxMode.DANGER_FULL_ACCESS,
        allow_danger_full_access=True,
        rlimits=SandboxRlimits(),
    )
    assert allowed.available() is True
    assert allowed.probe() is True
    argv = allowed.build_command(_request(root))
    assert argv == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]
    assert "--ro-bind" not in argv and "--unshare-net" not in argv
    result = asyncio.run(allowed.run(_request(root)))
    assert result.exit_code == 0
    assert calls and calls[-1][0] == argv
    assert calls[-1][1]["env"]["HOME"] == "/tmp"
    # Default rlimits still wrap explicit danger unless disabled.
    allowed_limits = BwrapSandbox(
        which=_which_bwrap,
        runner=runner,
        mode=SandboxMode.DANGER_FULL_ACCESS,
        allow_danger_full_access=True,
    )
    limited_argv = allowed_limits.build_command(_request(root))
    assert "/usr/bin/prlimit" in limited_argv
    assert limited_argv[-5:] == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]


def test_bwrap_rlimits_settings_and_request_override(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    limits = SandboxRlimits(
        cpu_seconds=7,
        address_space_bytes=256 * 1024 * 1024,
        max_processes=48,
        open_files=32,
    )
    sandbox = BwrapSandbox(
        which=_which_bwrap,
        runner=lambda *a, **k: SandboxResult(),
        rlimits=limits,
    )
    argv = sandbox.build_command(_request(root))
    assert sandbox.rlimits == limits
    for expected in (
        "/usr/bin/prlimit",
        "--cpu=7",
        "--as=268435456",
        "--nproc=48",
        "--nofile=32",
    ):
        assert expected in argv
    assert argv.index("/usr/bin/prlimit") < argv.index("/bin/bash")

    override = SandboxRlimits(cpu=1, nproc=8, nofile=16)
    override_argv = sandbox.build_command(_request(root))
    assert "--cpu=7" in override_argv
    request = SandboxCommand(
        command="echo override",
        cwd=root,
        root=root,
        env=minimal_sandbox_env(),
        timeout_s=5.0,
        max_output_bytes=4096,
        rlimits=override,
    )
    argv2 = sandbox.build_command(request)
    assert "--cpu=1" in argv2 and "--nproc=8" in argv2 and "--nofile=16" in argv2
    assert "--as=" not in " ".join(argv2)

    disabled = BwrapSandbox(
        which=_which_bwrap,
        runner=lambda *a, **k: SandboxResult(),
        rlimits=SandboxRlimits(),
    )
    assert "prlimit" not in disabled.build_command(_request(root))
    assert SandboxRlimits.coerce({"cpu": 3, "address_space_mb": 64}) == SandboxRlimits(
        cpu_seconds=3,
        address_space_bytes=64 * 1024 * 1024,
    )


async def test_shell_exec_mode_config_metadata_arguments_and_rlimits(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    fake = FakeModeSandbox()
    tool = ShellExecTool(
        root,
        sandbox=fake,
        rlimits=SandboxRlimits(cpu=2, nofile=16),
    )
    assert tool.mode == SandboxMode.WORKSPACE_WRITE
    assert tool.rlimits.cpu_seconds == 2

    default_result = await _execute(tool, root, {"command": "echo hi"})
    assert default_result.ok is True
    request = fake.calls[-1]
    assert request.mode == SandboxMode.WORKSPACE_WRITE
    assert _limits(request).open_files == 16
    assert default_result.output["sandbox_mode"] == "workspace-write"

    meta_result = await _execute(
        tool,
        root,
        {"command": "echo ro"},
        context=_context(root, metadata={"sandbox_mode": "read-only"}),
    )
    assert meta_result.ok is True
    assert fake.calls[-1].mode == SandboxMode.READ_ONLY
    assert meta_result.output["sandbox_mode"] == "read-only"

    ctx_field_result = await _execute(
        tool,
        root,
        {"command": "echo ro2"},
        context=_context(root, sandbox_mode="read-only"),
    )
    assert ctx_field_result.ok is True
    assert fake.calls[-1].mode == SandboxMode.READ_ONLY

    arg_result = await _execute(
        tool,
        root,
        {"command": "echo ro3", "sandbox_permissions": "read-only"},
    )
    assert arg_result.ok is True
    assert fake.calls[-1].mode == SandboxMode.READ_ONLY

    read_only_tool = ShellExecTool(
        root,
        sandbox=fake,
        mode=SandboxMode.READ_ONLY,
    )
    direct_result = await read_only_tool.call(  # direct handler default uses configured mode
        {"command": "echo direct"},
        _context(root),
    )
    assert direct_result.ok is True
    assert fake.calls[-1].mode == SandboxMode.READ_ONLY

    # Danger requires explicit opt-in; failure happens before sandbox run.
    calls_before = len(fake.calls)
    denied = await _execute(
        tool,
        root,
        {"command": "echo danger"},
        context=_context(root, metadata={"sandbox_mode": "danger-full-access"}),
    )
    assert denied.ok is False
    assert denied.status.value == "ok"
    assert denied.error_code == "danger_full_access_denied"
    assert "danger-full-access" in (denied.error or "")
    assert len(fake.calls) == calls_before

    denied_arg = await _execute(
        tool,
        root,
        {"command": "echo danger", "sandbox_permissions": "danger-full-access"},
    )
    assert denied_arg.ok is False
    assert denied_arg.error_code == "danger_full_access_denied"
    assert len(fake.calls) == calls_before

    danger_tool = ShellExecTool(
        root,
        sandbox=fake,
        mode=SandboxMode.DANGER_FULL_ACCESS,
        allow_danger_full_access=True,
    )
    allowed = await _execute(danger_tool, root, {"command": "echo danger"})
    assert allowed.ok is True
    assert fake.calls[-1].mode == SandboxMode.DANGER_FULL_ACCESS
    assert allowed.output["sandbox_mode"] == "danger-full-access"

    # Context metadata explicit opt-in also works for a danger request.
    meta_allowed = await _execute(
        tool,
        root,
        {"command": "echo danger2"},
        context=_context(
            root,
            metadata={
                "sandbox_mode": "danger-full-access",
                "allow_danger_full_access": True,
            },
        ),
    )
    assert meta_allowed.ok is True
    assert fake.calls[-1].mode == SandboxMode.DANGER_FULL_ACCESS

    # Approval still required for danger (dispatcher gate absent).
    no_approval = _dispatcher(danger_tool, approval=False)
    with pytest.raises(ApprovalRequiredError):
        await no_approval.execute(
            ToolCall(
                id="danger-no-approval",
                name="shell.exec",
                arguments={"command": "echo danger"},
            ),
            _context(root),
        )
    # Context sandbox_mode field recognized for escalation accounting.
    escalation_dispatcher = _dispatcher(tool)
    tracker = escalation_dispatcher.escalation_tracker
    escalation_ctx = _context(root, sandbox_mode="danger-full-access")
    await escalation_dispatcher.execute(
        ToolCall(id="esc-1", name="shell.exec", arguments={"command": "echo esc"}),
        escalation_ctx,
    )
    assert tracker.session_attempts(escalation_ctx) == 1


async def test_job_manager_and_shell_jobs_tool_mode_rlimits_danger(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    fake = FakeModeSandbox()
    manager = JobManager(
        root,
        sandbox=fake,
        mode=SandboxMode.WORKSPACE_WRITE,
        rlimits=SandboxRlimits(cpu=2, nofile=16),
    )
    job = await manager.start(
        "s1",
        "shared",
        "echo hi",
        metadata={"sandbox_mode": "read-only"},
    )
    await _wait_fake_calls(fake, 1)
    assert fake.calls[-1].mode == SandboxMode.READ_ONLY
    assert _limits(fake.calls[-1]).cpu_seconds == 2
    assert job.sandbox_mode == SandboxMode.READ_ONLY
    assert job.to_dict()["sandbox_mode"] == "read-only"
    await manager.close()

    with pytest.raises(SandboxDangerFullAccessError):
        await manager.start(
            "s1",
            "shared",
            "echo danger",
            metadata={"sandbox_mode": "danger-full-access"},
        )
    assert len(fake.calls) == 1

    allowed_manager = JobManager(
        root,
        sandbox=fake,
        allow_danger_full_access=True,
    )
    danger_job = await allowed_manager.start(
        "s1",
        "shared",
        "echo danger",
        metadata={"sandbox_mode": "danger-full-access"},
    )
    await _wait_fake_calls(fake, 2)
    assert fake.calls[-1].mode == SandboxMode.DANGER_FULL_ACCESS
    assert danger_job.sandbox_mode == SandboxMode.DANGER_FULL_ACCESS
    assert danger_job.to_dict()["sandbox_mode"] == "danger-full-access"
    await allowed_manager.close()

    tool = ShellJobsTool(
        manager=JobManager(root, sandbox=fake),
        mode=SandboxMode.READ_ONLY,
    )
    dispatcher = _dispatcher(tool)
    started = await dispatcher.execute(
        ToolCall(
            id="job-start",
            name="shell.job_start",
            arguments={"command": "echo job", "sandbox_permissions": "read-only"},
        ),
        _context(root),
    )
    assert started.ok is True
    await _wait_fake_calls(fake, 3)
    assert fake.calls[-1].mode == SandboxMode.READ_ONLY

    denied_tool = ShellJobsTool(
        sandbox=fake,
        root=root,
        mode=SandboxMode.WORKSPACE_WRITE,
    )
    denied_dispatcher = _dispatcher(denied_tool)
    calls_before = len(fake.calls)
    denied = await denied_dispatcher.execute(
        ToolCall(
            id="job-danger",
            name="shell.job_start",
            arguments={"command": "echo danger", "sandbox_mode": "danger-full-access"},
        ),
        _context(root),
    )
    assert denied.ok is False
    assert denied.error_code == "danger_full_access_denied"
    assert len(fake.calls) == calls_before
    await tool.close()
    await denied_tool.close()


async def test_registry_and_runtime_sandbox_mode_config(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    fake = FakeModeSandbox()
    registry = ToolRegistry(
        shell_sandbox=fake,
        shell_root=root,
        shell_sandbox_mode="read-only",
        shell_rlimits=SandboxRlimits(cpu=3, nofile=20),
    )
    dispatcher = ToolDispatcher(registry, approval_gate=AllowGate())
    result = await dispatcher.execute(
        ToolCall(id="cfg-1", name="shell.exec", arguments={"command": "echo cfg"}),
        _context(root),
    )
    assert result.ok is True
    assert fake.calls[-1].mode == SandboxMode.READ_ONLY
    assert _limits(fake.calls[-1]).cpu_seconds == 3

    runtime_fake = FakeModeSandbox()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        shell_sandbox=runtime_fake,
        shell_root=root,
        shell_sandbox_mode=SandboxMode.READ_ONLY,
        shell_allow_danger_full_access=False,
        shell_rlimits=SandboxRlimits(cpu=4, nofile=24),
    )
    assert runtime.tool_registry is not None
    runtime_dispatcher = ToolDispatcher(
        runtime.tool_registry,
        approval_gate=AllowGate(),
    )
    runtime_result = await runtime_dispatcher.execute(
        ToolCall(id="cfg-2", name="shell.exec", arguments={"command": "echo runtime"}),
        _context(root),
    )
    assert runtime_result.ok is True
    assert runtime_fake.calls[-1].mode == SandboxMode.READ_ONLY
    assert _limits(runtime_fake.calls[-1]).open_files == 24
    await runtime.tool_registry.aclose()


async def test_tool_context_sandbox_mode_validation_and_metadata_helpers() -> None:
    ctx = ToolContext(sandbox_mode="read_only")
    assert ctx.sandbox_mode == "read-only"
    with pytest.raises(ValueError):
        ToolContext(sandbox_mode="invalid")
    bad_tool = ShellExecTool(Path("/tmp"), sandbox=FakeModeSandbox())
    with pytest.raises(ValueError):
        await bad_tool.call(
            {"command": "echo bad"},
            _context(Path("/tmp"), metadata={"sandbox_mode": "invalid"}),
        )


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_real_bwrap_smoke_modes_rlimits_and_danger_fail_closed(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    workspace = BwrapSandbox(
        rlimits=SandboxRlimits(
            cpu=10,
            as_bytes=512 * 1024 * 1024,
            nproc=64,
            nofile=64,
        )
    )
    if not workspace.available() or not workspace.probe():
        pytest.skip(f"bwrap unavailable in environment: {workspace.last_probe_error}")

    # Workspace-write default still writes workspace and applies rlimits.
    write_result = await workspace.run(
        SandboxCommand(
            command=(
                "echo written > out.txt && cat out.txt && "
                'printf \'%s \' "$(ulimit -t)" "$(ulimit -n)"'
            ),
            cwd=root,
            root=root,
            env=minimal_sandbox_env(),
            timeout_s=5.0,
            max_output_bytes=4096,
        )
    )
    assert write_result.exit_code == 0, write_result.stderr
    assert "written" in write_result.stdout
    assert "10" in write_result.stdout and "64" in write_result.stdout
    assert (root / "out.txt").read_text(encoding="utf-8").strip() == "written"

    # Read-only denies workspace writes and keeps network denied.
    read_only = BwrapSandbox(mode=SandboxMode.READ_ONLY)
    if not read_only.available() or not read_only.probe():
        pytest.skip(f"bwrap unavailable in environment: {read_only.last_probe_error}")
    ro_result = await read_only.run(
        SandboxCommand(
            command=(
                "if echo denied > ro.txt 2>/dev/null; then echo WRITTEN; else echo DENIED; fi"
            ),
            cwd=root,
            root=root,
            env=minimal_sandbox_env(),
            timeout_s=5.0,
            max_output_bytes=4096,
        )
    )
    assert ro_result.exit_code == 0, ro_result.stderr
    assert "DENIED" in ro_result.stdout
    assert not (root / "ro.txt").exists()
    ro_argv = read_only.build_command(
        SandboxCommand(
            command="true",
            cwd=root,
            root=root,
            env=minimal_sandbox_env(),
            timeout_s=5.0,
            max_output_bytes=4096,
        )
    )
    assert "--unshare-net" in ro_argv
    assert ("--ro-bind", str(root.resolve()), str(root.resolve())) in list(
        zip(ro_argv, ro_argv[1:], ro_argv[2:], strict=False)
    )

    # Danger without explicit allow is fail-closed (no process started).
    danger = BwrapSandbox(mode=SandboxMode.DANGER_FULL_ACCESS)
    assert danger.probe() is False
    with pytest.raises(SandboxDangerFullAccessError):
        danger.build_command(
            SandboxCommand(
                command="echo never",
                cwd=root,
                root=root,
                env=minimal_sandbox_env(),
                timeout_s=5.0,
                max_output_bytes=4096,
            )
        )
    # Explicit opt-in runs without sandbox confinement.
    danger_allowed = BwrapSandbox(
        mode=SandboxMode.DANGER_FULL_ACCESS,
        allow_danger_full_access=True,
        rlimits=SandboxRlimits(),
    )
    assert danger_allowed.probe() is True
    danger_result = await danger_allowed.run(
        SandboxCommand(
            command="printf danger-ok",
            cwd=root,
            root=root,
            env=minimal_sandbox_env(),
            timeout_s=5.0,
            max_output_bytes=4096,
        )
    )
    assert danger_result.exit_code == 0
    assert danger_result.stdout == "danger-ok"
