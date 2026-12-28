"""tau/beta: optional libseccomp BPF filter for BwrapSandbox."""

from __future__ import annotations

import contextlib
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.sandbox import (
    DEFAULT_SECCOMP_DENY_SYSCALLS,
    SCMP_ACT_ALLOW,
    SCMP_ACT_ERRNO_EPERM,
    BwrapSandbox,
    SandboxCommand,
    SandboxResult,
    SandboxUnavailableError,
    minimal_sandbox_env,
)

SYSCALL_NUMBERS = {name: 1000 + index for index, name in enumerate(DEFAULT_SECCOMP_DENY_SYSCALLS)}


class FakeLibSeccomp:
    def __init__(
        self,
        *,
        bpf: bytes = b"BPF-FAKE-FILTER",
        fail_export: bool = False,
        fail_rule: str | None = None,
        unknown_syscalls: tuple[str, ...] = (),
    ) -> None:
        self.bpf = bpf
        self.fail_export = fail_export
        self.fail_rule = fail_rule
        self.unknown_syscalls = set(unknown_syscalls)
        self.calls: list[tuple[Any, ...]] = []
        self.init_contexts = 0
        self.released: list[Any] = []
        self.exported_fds: list[int] = []
        self.rules: list[tuple[Any, int, int, int]] = []
        self.resolved: list[str] = []

    def seccomp_init(self, action: int) -> Any:  # noqa: N802
        self.calls.append(("init", action))
        if action != SCMP_ACT_ALLOW:
            return None
        self.init_contexts += 1
        return f"ctx-{self.init_contexts}"

    def seccomp_syscall_resolve_name(self, name: bytes) -> int:  # noqa: N802
        text = name.decode("utf-8") if isinstance(name, bytes) else str(name)
        self.resolved.append(text)
        self.calls.append(("resolve", text))
        if text in self.unknown_syscalls:
            return -1
        return SYSCALL_NUMBERS.get(text, -1)

    def seccomp_rule_add(  # noqa: N802
        self,
        ctx: Any,
        action: int,
        syscall: int,
        arg_cnt: int,
    ) -> int:
        self.rules.append((ctx, action, syscall, arg_cnt))
        self.calls.append(("rule", ctx, action, syscall, arg_cnt))
        if self.fail_rule is not None and SYSCALL_NUMBERS.get(self.fail_rule) == syscall:
            return -1
        return 0

    def seccomp_export_bpf(self, ctx: Any, fd: int) -> int:  # noqa: N802
        self.exported_fds.append(fd)
        self.calls.append(("export", ctx, fd))
        if self.fail_export:
            return -1
        os.write(fd, self.bpf)
        return 0

    def seccomp_release(self, ctx: Any) -> None:  # noqa: N802
        self.released.append(ctx)
        self.calls.append(("release", ctx))


class MissingLib:
    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)


def _which(name: str) -> str | None:
    return {
        "bwrap": "/usr/bin/bwrap",
        "bash": "/bin/bash",
        "prlimit": "/usr/bin/prlimit",
        "python3": shutil.which("python3") or "/usr/bin/python3",
        "unshare": "/usr/bin/unshare",
    }.get(name)


def _request(root: Path, command: str = "echo ok") -> SandboxCommand:
    return SandboxCommand(
        command=command,
        cwd=root,
        root=root,
        env=minimal_sandbox_env(),
        timeout_s=5.0,
        max_output_bytes=4096,
    )


def test_seccomp_build_command_filter_rules_fd_and_close(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    fake = FakeLibSeccomp()
    sandbox = BwrapSandbox(
        which=_which,
        runner=lambda *args, **kwargs: SandboxResult(),
        seccomp_lib=fake,
    )
    assert sandbox.seccomp_mode == "auto"
    # "auto" must not fail closed when libseccomp is available.
    assert sandbox.seccomp_metadata["available"] is True
    assert sandbox.seccomp_metadata["enabled"] is True
    assert sandbox.seccomp_metadata["degraded"] is False
    assert sandbox.seccomp_warnings == ()

    argv = sandbox.build_command(_request(root))
    assert "--seccomp" in argv
    fd = int(argv[argv.index("--seccomp") + 1])
    assert fd in fake.exported_fds
    # Public build keeps the exported fd alive until close().
    os.fstat(fd)
    assert fake.exported_fds[-1] == fd
    assert ("init", SCMP_ACT_ALLOW) in fake.calls
    assert len(fake.rules) == len(DEFAULT_SECCOMP_DENY_SYSCALLS)
    assert all(rule[1] == SCMP_ACT_ERRNO_EPERM for rule in fake.rules)
    assert all(rule[3] == 0 for rule in fake.rules)
    assert set(fake.resolved) == set(DEFAULT_SECCOMP_DENY_SYSCALLS)
    assert set(SYSCALL_NUMBERS).issuperset(set(DEFAULT_SECCOMP_DENY_SYSCALLS))
    assert len(fake.released) == 1
    assert fake.released[0] == "ctx-1"
    sandbox.close()
    with pytest.raises(OSError):
        os.fstat(fd)


def test_seccomp_custom_deny_skips_unknown_and_releases_on_rule_error(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    fake = FakeLibSeccomp(unknown_syscalls=("gone_syscall",))
    sandbox = BwrapSandbox(
        which=_which,
        runner=lambda *args, **kwargs: SandboxResult(),
        seccomp_lib=fake,
        seccomp_deny=("ptrace", "gone_syscall"),
    )
    assert sandbox.seccomp_denied_syscalls == ("ptrace", "gone_syscall")
    argv = sandbox.build_command(_request(root))
    assert "--seccomp" in argv
    assert len(fake.rules) == 1
    sandbox.close()

    bad = FakeLibSeccomp(fail_rule="ptrace")
    degraded = BwrapSandbox(
        which=_which,
        runner=lambda *args, **kwargs: SandboxResult(),
        seccomp_lib=bad,
        seccomp_deny=("ptrace",),
    )
    degraded_argv = degraded.build_command(_request(root))
    assert "--seccomp" not in degraded_argv
    assert degraded.seccomp_degraded is True
    assert any("seccomp" in warning for warning in degraded.hardening_warnings)
    assert bad.released  # context released even when rule_add fails


def test_seccomp_run_pass_fds_and_fd_cleanup(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    fake = FakeLibSeccomp()
    seen: list[tuple[list[str], dict[str, Any]]] = []

    def runner(argv: list[str], **kwargs: Any) -> SandboxResult:
        seen.append((list(argv), dict(kwargs)))
        return SandboxResult(exit_code=0, stdout="ok")

    sandbox = BwrapSandbox(
        which=_which,
        runner=runner,
        seccomp_lib=fake,
    )
    result = __import__("asyncio").run(sandbox.run(_request(root)))
    assert result.exit_code == 0
    assert len(seen) == 1
    argv, kwargs = seen[0]
    assert "--seccomp" in argv
    fd = int(argv[argv.index("--seccomp") + 1])
    assert kwargs["pass_fds"] == (fd,)
    assert fd in fake.exported_fds
    # run() closes the inherited FD in the parent after the call.
    with pytest.raises(OSError):
        os.fstat(fd)
    sandbox.close()

    # Runner failure also closes the seccomp FD.
    def broken(argv: list[str], **kwargs: Any) -> SandboxResult:
        del argv, kwargs
        raise RuntimeError("runner boom")

    broken_backend = BwrapSandbox(
        which=_which,
        runner=broken,
        seccomp_lib=FakeLibSeccomp(),
    )
    with pytest.raises(RuntimeError):
        __import__("asyncio").run(broken_backend.run(_request(root)))
    broken_backend.close()


def test_seccomp_probe_uses_fd_and_probe_runner_receives_pass_fds(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    fake = FakeLibSeccomp()
    probe_calls: list[tuple[list[str], dict[str, Any]]] = []

    def probe_runner(argv: list[str], **kwargs: Any) -> SandboxResult:
        probe_calls.append((list(argv), dict(kwargs)))
        return SandboxResult(exit_code=0)

    sandbox = BwrapSandbox(
        which=_which,
        probe_runner=probe_runner,
        seccomp_lib=fake,
    )
    assert sandbox.probe() is True
    assert probe_calls
    argv, kwargs = probe_calls[0]
    assert "--seccomp" in argv
    fd = int(argv[argv.index("--seccomp") + 1])
    assert kwargs["pass_fds"] == (fd,)
    assert fd in fake.exported_fds
    with pytest.raises(OSError):
        os.fstat(fd)
    assert sandbox.seccomp_metadata["enabled"] is True
    assert sandbox.hardening_warnings == ()


def test_seccomp_unavailable_auto_degrades_and_required_fails_closed(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()

    def missing_loader(name: str) -> Any:
        raise OSError(f"missing {name}")

    auto = BwrapSandbox(
        which=_which,
        runner=lambda *args, **kwargs: SandboxResult(),
        seccomp_loader=missing_loader,
    )
    assert auto.probe() is True  # injected-runner shortcut, auto degradation only
    assert auto.seccomp_enabled is False
    assert auto.seccomp_degraded is True
    assert auto.seccomp_metadata["available"] is False
    assert auto.seccomp_metadata["degraded"] is True
    assert any("seccomp" in warning for warning in auto.seccomp_warnings)
    assert any("seccomp" in warning for warning in auto.hardening_warnings)
    assert "--seccomp" not in auto.build_command(_request(root))
    auto.close()

    required = BwrapSandbox(
        which=_which,
        runner=lambda *args, **kwargs: SandboxResult(),
        seccomp="required",
        seccomp_loader=missing_loader,
    )
    assert required.probe() is False
    assert "seccomp" in (required.last_probe_error or "").lower()
    with pytest.raises(SandboxUnavailableError, match="seccomp"):
        required.build_command(_request(root))

    required_alias = BwrapSandbox(
        which=_which,
        runner=lambda *args, **kwargs: SandboxResult(),
        require_seccomp=True,
        seccomp_lib=False,
    )
    assert required_alias.probe() is False
    assert "seccomp" in (required_alias.last_probe_error or "").lower()

    explicit_off = BwrapSandbox(
        which=_which,
        runner=lambda *args, **kwargs: SandboxResult(),
        seccomp=False,
    )
    assert explicit_off.probe() is True
    assert explicit_off.seccomp_enabled is False
    assert explicit_off.seccomp_degraded is False
    assert explicit_off.seccomp_metadata["mode"] == "off"
    assert "--seccomp" not in explicit_off.build_command(_request(root))
    explicit_off.close()

    # Export failure degrades in auto, fails closed in required.
    export_fail = BwrapSandbox(
        which=_which,
        runner=lambda *args, **kwargs: SandboxResult(),
        seccomp_lib=FakeLibSeccomp(fail_export=True),
    )
    assert "--seccomp" not in export_fail.build_command(_request(root))
    assert export_fail.seccomp_degraded is True
    assert any("seccomp failed" in warning for warning in export_fail.seccomp_warnings)
    export_fail.close()

    export_required = BwrapSandbox(
        which=_which,
        runner=lambda *args, **kwargs: SandboxResult(),
        seccomp="required",
        seccomp_lib=FakeLibSeccomp(fail_export=True),
    )
    assert export_required.probe() is False
    assert "seccomp" in (export_required.last_probe_error or "").lower()


@pytest.mark.skipif(
    shutil.which("bwrap") is None or not shutil.which("python3"),
    reason="real bwrap/seccomp smoke requires bwrap and python3",
)
async def test_real_bwrap_seccomp_smoke_if_available(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox()
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable: {sandbox.last_probe_error}")
    if not sandbox.seccomp_metadata.get("available"):
        pytest.skip("libseccomp unavailable in environment")
    if not sandbox.seccomp_metadata.get("enabled"):
        pytest.skip("seccomp not enabled by environment")
    assert "--seccomp" in sandbox.build_command(_request(root))
    sandbox.close()

    ok = await sandbox.run(
        _request(
            root,
            "python3 -c 'print(\"py-ok\")' && echo bash-ok",
        )
    )
    assert ok.exit_code == 0, ok.stderr
    assert "py-ok" in ok.stdout
    assert "bash-ok" in ok.stdout

    denied = await sandbox.run(
        _request(
            root,
            "python3 -c 'import ctypes; libc=ctypes.CDLL(None); "
            "rc=libc.ptrace(0,0,0,0); raise SystemExit(0 if rc == -1 else 1)'",
        )
    )
    assert denied.exit_code == 0, denied.stderr


def test_seccomp_degradation_metadata_shape_and_required_error_code() -> None:
    sandbox = BwrapSandbox(seccomp_lib=False)
    metadata = sandbox.seccomp_metadata
    assert metadata["mode"] == "auto"
    assert metadata["available"] is False
    assert metadata["enabled"] is False
    assert metadata["degraded"] is True
    assert metadata["warnings"]
    assert metadata["denied_syscalls"] == list(DEFAULT_SECCOMP_DENY_SYSCALLS)
    required = BwrapSandbox(seccomp_required=True, seccomp_lib=False)
    with contextlib.suppress(Exception):
        required.probe()
    with pytest.raises(SandboxUnavailableError) as exc_info:
        required._new_seccomp_fd()  # noqa: SLF001
    assert exc_info.value.error_code == "sandbox_unavailable"
