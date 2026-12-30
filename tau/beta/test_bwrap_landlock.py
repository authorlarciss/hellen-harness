"""tau/beta: optional Landlock write-only layer for BwrapSandbox."""

from __future__ import annotations

import asyncio
import ctypes
import shutil
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public import landlock_helper as lh
from hellen_harness.beta.public.sandbox import (
    LANDLOCK_HELPER_INSIDE_PATH,
    LANDLOCK_HELPER_PATH,
    LANDLOCK_WRITE_ONLY_ACCESS_FS,
    BwrapSandbox,
    SandboxCommand,
    SandboxMode,
    SandboxResult,
    SandboxRlimits,
    SandboxUnavailableError,
    minimal_sandbox_env,
)


def _which(name: str) -> str | None:
    return {
        "bwrap": "/usr/bin/bwrap",
        "bash": "/bin/bash",
        "prlimit": "/usr/bin/prlimit",
        "python3": "/usr/bin/python3",
    }.get(name)


def _which_no_python(name: str) -> str | None:
    return {
        "bwrap": "/usr/bin/bwrap",
        "bash": "/bin/bash",
        "prlimit": "/usr/bin/prlimit",
    }.get(name)


def _request(
    root: Path,
    *,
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
        mode=mode,
    )


class FakeSyscall:
    def __init__(self, abi: int = 11) -> None:
        self.abi = abi
        self.calls: list[tuple[int, tuple[Any, ...]]] = []
        self.handled: int | None = None
        self.rules: list[tuple[int, int]] = []
        self.restricted: list[tuple[int, int]] = []
        self.rule_calls = 0

    def __call__(self, number: int, *args: Any) -> int:
        self.calls.append((number, args))
        if number == lh.SYS_LANDLOCK_CREATE_RULESET:
            if len(args) == 3 and args[2] == lh.LANDLOCK_CREATE_RULESET_VERSION:
                return self.abi
            ruleset_attr = ctypes.cast(args[0], ctypes.POINTER(lh._RulesetAttr)).contents
            self.handled = int(ruleset_attr.handled_access_fs)
            return 999_999
        if number == lh.SYS_LANDLOCK_ADD_RULE:
            rule_attr = ctypes.cast(args[2], ctypes.POINTER(lh._PathBeneathAttr)).contents
            self.rules.append((int(rule_attr.allowed_access), int(rule_attr.parent_fd)))
            self.rule_calls += 1
            return 0
        if number == lh.SYS_LANDLOCK_RESTRICT_SELF:
            self.restricted.append((int(args[0]), int(args[1])))
            return 0
        raise AssertionError(f"unexpected syscall {number}")


class FakeLibc:
    def __init__(self, prctl_result: int = 0) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.prctl_result = prctl_result

    def prctl(self, *args: Any) -> int:
        self.calls.append(args)
        return self.prctl_result


def test_landlock_helper_applies_write_only_mask_and_allowed_paths(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    fake = FakeSyscall(abi=11)
    libc = FakeLibc()
    abi = lh.apply_landlock_write_only(
        [str(workspace), "/tmp", str(workspace)],
        syscall=fake,
        libc=libc,
    )
    assert abi == 11
    assert fake.handled == lh.WRITE_ACCESS_FS
    assert fake.handled == LANDLOCK_WRITE_ONLY_ACCESS_FS
    # Write/remove/make/truncate/refer are handled; read/exec are NOT restricted.
    assert fake.handled & lh.LANDLOCK_ACCESS_FS_WRITE_FILE
    assert fake.handled & lh.LANDLOCK_ACCESS_FS_REMOVE_FILE
    assert fake.handled & lh.LANDLOCK_ACCESS_FS_MAKE_REG
    assert fake.handled & lh.LANDLOCK_ACCESS_FS_TRUNCATE
    assert fake.handled & lh.LANDLOCK_ACCESS_FS_REFER
    assert fake.handled & lh.NON_WRITE_ACCESS_FS == 0
    assert len(fake.rules) == 2  # duplicate workspace path deduplicated
    assert all(allowed == fake.handled for allowed, _fd in fake.rules)
    assert libc.calls == [((lh.PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))]
    assert fake.restricted == [(999_999, 0)]
    syscall_numbers = [number for number, _ in fake.calls]
    assert syscall_numbers.count(lh.SYS_LANDLOCK_CREATE_RULESET) == 2
    assert syscall_numbers.count(lh.SYS_LANDLOCK_ADD_RULE) == 2
    assert syscall_numbers.count(lh.SYS_LANDLOCK_RESTRICT_SELF) == 1
    assert lh.SYS_LANDLOCK_CREATE_RULESET == 444
    assert lh.SYS_LANDLOCK_ADD_RULE == 445
    assert lh.SYS_LANDLOCK_RESTRICT_SELF == 446


def test_landlock_helper_abi_masking_and_failures(tmp_path: Path, capsys: Any) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    for abi, expect_refer, expect_truncate in (
        (1, False, False),
        (2, True, False),
        (3, True, True),
    ):
        mask = lh.handled_access_for_abi(abi)
        assert bool(mask & lh.LANDLOCK_ACCESS_FS_REFER) is expect_refer
        assert bool(mask & lh.LANDLOCK_ACCESS_FS_TRUNCATE) is expect_truncate
        assert mask & lh.NON_WRITE_ACCESS_FS == 0

    class FailAt(FakeSyscall):
        def __init__(self, fail: str) -> None:
            super().__init__()
            self.fail = fail

        def __call__(self, number: int, *args: Any) -> int:
            if (
                self.fail == "version"
                and number == lh.SYS_LANDLOCK_CREATE_RULESET
                and len(args) == 3
                and args[2] == lh.LANDLOCK_CREATE_RULESET_VERSION
            ):
                return -1
            if (
                self.fail == "ruleset"
                and number == lh.SYS_LANDLOCK_CREATE_RULESET
                and not (len(args) == 3 and args[2] == lh.LANDLOCK_CREATE_RULESET_VERSION)
            ):
                return -1
            if self.fail == "add_rule" and number == lh.SYS_LANDLOCK_ADD_RULE:
                return -1
            if self.fail == "restrict" and number == lh.SYS_LANDLOCK_RESTRICT_SELF:
                return -1
            return super().__call__(number, *args)

    for fail in ("version", "ruleset", "add_rule", "restrict"):
        with pytest.raises(lh.LandlockError):
            lh.apply_landlock_write_only(
                [str(workspace)],
                syscall=FailAt(fail),
                libc=FakeLibc(),
            )
    with pytest.raises(lh.LandlockError):
        lh.apply_landlock_write_only(
            [str(workspace)],
            syscall=FakeSyscall(),
            libc=FakeLibc(prctl_result=-1),
        )
    with pytest.raises(lh.LandlockError):
        lh.apply_landlock_write_only(
            [str(tmp_path / "missing")],
            syscall=FakeSyscall(),
            libc=FakeLibc(),
        )

    assert lh.main(["--check"], syscall=FakeSyscall()) == 0
    captured = capsys.readouterr()
    assert "landlock-abi=11" in captured.out
    assert lh.main(["--check"], syscall=FailAt("version")) == 1
    assert "unavailable" in capsys.readouterr().err
    assert lh.main(["--write-path"]) == 2
    assert lh.main([]) == 2


def test_bwrap_build_command_landlock_binds_helper_and_wraps(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox(
        which=_which,
        runner=lambda *a, **k: SandboxResult(),
        landlock=True,
        landlock_checker=True,
        seccomp=False,
        rlimits=SandboxRlimits(),
    )
    assert sandbox.landlock_mode == "auto"
    assert sandbox.landlock_enabled is True
    assert sandbox.landlock_available is True
    assert sandbox.landlock_degraded is False
    assert sandbox.landlock_warnings == ()
    metadata = sandbox.landlock_metadata
    assert metadata["mode"] == "auto"
    assert metadata["enabled"] is True
    assert metadata["available"] is True
    assert metadata["handled_access_fs"] == LANDLOCK_WRITE_ONLY_ACCESS_FS
    assert metadata["syscalls"] == [444, 445, 446]
    assert sandbox.hardening_metadata["landlock"]["enabled"] is True

    argv = sandbox.build_command(_request(root))
    assert argv[0] == "/usr/bin/bwrap"
    # Helper is mounted via writable tmpfs /run, then read-only file bind.
    run_tmpfs = argv.index("--tmpfs", argv.index("--chdir"))
    assert argv[run_tmpfs : run_tmpfs + 2] == ["--tmpfs", "/run"]
    helper_bind = argv.index("--ro-bind", run_tmpfs)
    assert argv[helper_bind : helper_bind + 3] == [
        "--ro-bind",
        str(LANDLOCK_HELPER_PATH),
        LANDLOCK_HELPER_INSIDE_PATH,
    ]
    # Helper wraps command with workspace root and /tmp write allowances.
    sep = argv.index("/usr/bin/python3") - 1
    assert argv[sep] == "--"
    tail = argv[sep + 1 :]
    assert tail[:3] == [
        "/usr/bin/python3",
        LANDLOCK_HELPER_INSIDE_PATH,
        "--write-path",
    ]
    assert str(root.resolve()) in tail
    assert "/tmp" in tail
    assert tail.count("--write-path") == 2
    assert "--" in tail
    assert argv[-5:] == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]
    assert sandbox.landlock_metadata["allowed_write_paths"] == [
        str(root.resolve()),
        "/tmp",
    ]
    assert "--probe" not in argv
    sandbox.close()


def test_bwrap_landlock_preserves_rlimits_read_only_and_danger(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    limited = BwrapSandbox(
        which=_which,
        runner=lambda *a, **k: SandboxResult(),
        landlock=True,
        landlock_checker=True,
        seccomp=False,
    )
    argv = limited.build_command(_request(root))
    prlimit_index = argv.index("/usr/bin/prlimit")
    python_index = argv.index("/usr/bin/python3")
    bash_index = argv.index("/bin/bash")
    assert prlimit_index < python_index < bash_index
    assert argv[-5:] == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]
    limited.close()

    read_only = BwrapSandbox(
        which=_which,
        runner=lambda *a, **k: SandboxResult(),
        landlock=True,
        landlock_checker=True,
        seccomp=False,
        rlimits=SandboxRlimits(),
        mode=SandboxMode.READ_ONLY,
    )
    ro_argv = read_only.build_command(_request(root, mode=SandboxMode.READ_ONLY))
    assert "--ro-bind" in ro_argv
    assert str(root.resolve()) in ro_argv
    assert "--bind" not in ro_argv
    assert LANDLOCK_HELPER_INSIDE_PATH in ro_argv
    assert "/usr/bin/python3" in ro_argv
    read_only.close()

    danger = BwrapSandbox(
        which=lambda name: "/bin/bash" if name == "bash" else None,
        runner=lambda *a, **k: SandboxResult(),
        landlock="required",
        landlock_checker=False,
        seccomp=False,
        rlimits=SandboxRlimits(),
        mode=SandboxMode.DANGER_FULL_ACCESS,
        allow_danger_full_access=True,
    )
    danger_argv = danger.build_command(_request(root, mode=SandboxMode.DANGER_FULL_ACCESS))
    assert danger_argv == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]
    assert LANDLOCK_HELPER_INSIDE_PATH not in danger_argv
    danger.close()


def test_bwrap_probe_uses_landlock_helper_and_binds(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    seen: list[list[str]] = []

    def probe_runner(argv: list[str], **kwargs: Any) -> SandboxResult:
        del kwargs
        seen.append(list(argv))
        return SandboxResult(exit_code=0)

    sandbox = BwrapSandbox(
        which=_which,
        probe_runner=probe_runner,
        landlock=True,
        landlock_checker=True,
        seccomp=False,
    )
    assert sandbox.probe() is True
    assert seen
    argv = seen[0]
    assert "--tmpfs" in argv and "/run" in argv
    assert LANDLOCK_HELPER_PATH.as_posix() in argv
    assert LANDLOCK_HELPER_INSIDE_PATH in argv
    probe_index = argv.index("--probe")
    assert argv[probe_index - 2 : probe_index] == [
        "/usr/bin/python3",
        LANDLOCK_HELPER_INSIDE_PATH,
    ]
    assert argv[probe_index + 1 :] == ["--", "/bin/true"]
    assert sandbox.landlock_metadata["enabled"] is True
    assert sandbox.landlock_metadata["degraded"] is False
    sandbox.close()


def test_bwrap_landlock_auto_degrades_when_python3_or_checker_unavailable(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    no_py = BwrapSandbox(
        which=_which_no_python,
        runner=lambda *a, **k: SandboxResult(),
        landlock="auto",
        seccomp=False,
        rlimits=SandboxRlimits(),
    )
    assert no_py.probe() is True
    assert no_py.landlock_mode == "auto"
    assert no_py.landlock_available is False
    assert no_py.landlock_enabled is False
    assert no_py.landlock_degraded is True
    assert any("landlock" in warning for warning in no_py.landlock_warnings)
    assert any("landlock" in warning for warning in no_py.hardening_warnings)
    metadata = no_py.landlock_metadata
    assert metadata["degraded"] is True
    assert metadata["enabled"] is False
    assert metadata["warnings"]
    argv = no_py.build_command(_request(root))
    assert LANDLOCK_HELPER_INSIDE_PATH not in argv
    assert "--write-path" not in argv
    assert "--tmpfs" not in argv or "/run" not in argv
    assert argv[-5:] == ["/bin/bash", "--noprofile", "--norc", "-c", "echo ok"]
    no_py.close()

    checker_false = BwrapSandbox(
        which=_which,
        runner=lambda *a, **k: SandboxResult(),
        landlock="auto",
        landlock_checker=False,
        seccomp=False,
        rlimits=SandboxRlimits(),
    )
    assert checker_false.probe() is True
    assert checker_false.landlock_degraded is True
    assert any("checker" in warning for warning in checker_false.landlock_warnings)
    assert LANDLOCK_HELPER_INSIDE_PATH not in checker_false.build_command(_request(root))
    checker_false.close()

    # Default is auto: missing python3 degrades in metadata/landlock warnings
    # while preserving legacy hardening_warnings behavior.
    default = BwrapSandbox(
        which=_which_no_python,
        runner=lambda *a, **k: SandboxResult(),
        seccomp=False,
    )
    assert default.probe() is True
    assert default.landlock_mode == "auto"
    assert default.landlock_degraded is True
    assert default.landlock_metadata["warnings"]
    default.close()


def test_bwrap_landlock_required_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    cases = (
        {"which": _which_no_python},
        {"which": _which, "landlock_checker": False},
        {"which": _which, "landlock_helper": tmp_path / "missing-helper.py"},
    )
    for extra in cases:
        sandbox = BwrapSandbox(
            runner=lambda *a, **k: SandboxResult(),
            landlock="required",
            seccomp=False,
            **extra,
        )
        assert sandbox.probe() is False
        assert "landlock" in (sandbox.last_probe_error or "").lower()
        with pytest.raises(SandboxUnavailableError, match="landlock"):
            sandbox.build_command(_request(root))
        with pytest.raises(SandboxUnavailableError, match="landlock"):
            asyncio.run(sandbox.run(_request(root)))
        assert sandbox.landlock_enabled is False
        assert sandbox.landlock_degraded is True
        sandbox.close()

    alias = BwrapSandbox(
        which=_which,
        runner=lambda *a, **k: SandboxResult(),
        landlock_required=True,
        landlock_checker=True,
        seccomp=False,
    )
    assert alias.landlock_mode == "required"
    assert alias.landlock_enabled is True
    alias.close()

    with pytest.raises(ValueError):
        BwrapSandbox(landlock="bogus")
    with pytest.raises(ValueError):
        BwrapSandbox(landlock="off", landlock_required=True)

    off = BwrapSandbox(
        which=_which,
        runner=lambda *a, **k: SandboxResult(),
        landlock="off",
        landlock_checker=lambda: (_ for _ in ()).throw(AssertionError("must not probe")),
        seccomp=False,
        rlimits=SandboxRlimits(),
    )
    assert off.probe() is True
    assert off.landlock_mode == "off"
    assert off.landlock_enabled is False
    assert off.landlock_degraded is False
    assert off.landlock_warnings == ()
    assert LANDLOCK_HELPER_INSIDE_PATH not in off.build_command(_request(root))
    off.close()


def test_bwrap_landlock_probe_failure_inside_bwrap_degrades_or_fails_required(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    calls: list[list[str]] = []

    def reject_helper(argv: list[str], **kwargs: Any) -> SandboxResult:
        del kwargs
        calls.append(list(argv))
        if LANDLOCK_HELPER_INSIDE_PATH in argv:
            return SandboxResult(exit_code=1, stderr="helper exploded")
        return SandboxResult(exit_code=0)

    auto = BwrapSandbox(
        which=_which,
        probe_runner=reject_helper,
        landlock="auto",
        landlock_checker=True,
        seccomp=False,
    )
    assert auto.probe() is True
    assert auto.landlock_enabled is False
    assert auto.landlock_degraded is True
    assert any("probe failed" in warning for warning in auto.landlock_warnings)
    assert any("probe failed" in warning for warning in auto.hardening_warnings)
    assert LANDLOCK_HELPER_INSIDE_PATH not in auto.build_command(_request(root))
    assert any(LANDLOCK_HELPER_INSIDE_PATH in argv for argv in calls)
    auto.close()

    calls.clear()
    required = BwrapSandbox(
        which=_which,
        probe_runner=reject_helper,
        landlock="required",
        landlock_checker=True,
        seccomp=False,
    )
    assert required.probe() is False
    assert "landlock" in (required.last_probe_error or "").lower()
    with pytest.raises(SandboxUnavailableError, match="landlock"):
        required.build_command(_request(root))
    required.close()


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_real_bwrap_landlock_write_only_smoke_if_available(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    sandbox = BwrapSandbox(landlock="required")
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable in environment: {sandbox.last_probe_error}")
    if not sandbox.landlock_enabled:
        pytest.skip(f"landlock unavailable in environment: {sandbox.landlock_error}")
    assert sandbox.landlock_metadata["available"] is True
    assert sandbox.landlock_metadata["enabled"] is True
    assert sandbox.landlock_metadata["degraded"] is False

    # Workspace write/make/truncate/remove succeeds.
    ok = await sandbox.run(
        _request(
            root,
            command=("echo written > out.txt && echo more >> out.txt && cat out.txt && rm out.txt"),
        )
    )
    assert ok.exit_code == 0, ok.stderr
    assert "written" in ok.stdout
    assert "more" in ok.stdout

    # Writable mount outside workspace and /tmp is denied by Landlock.
    denied = await sandbox.run(
        _request(
            root,
            command=f"touch /dev/shm/hellen-landlock-denied-{root.name}",
        )
    )
    assert denied.exit_code != 0
    assert "Permission denied" in denied.stderr or "denied" in denied.stderr.lower()

    # Streaming preserves the Landlock wrapper.
    chunks: list[tuple[str, str]] = []
    streamed = await sandbox.run_stream(
        _request(root, command="echo stream-ok"),
        on_output=lambda stream, text: chunks.append((stream, text)),
    )
    assert streamed.exit_code == 0
    assert "stream-ok" in "".join(text for stream, text in chunks if stream == "stdout")
    sandbox.close()
