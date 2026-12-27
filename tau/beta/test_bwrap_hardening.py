"""tau/beta: ADR-0007 BwrapSandbox home masking/cap-drop/userns hardening."""

from __future__ import annotations

import os
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.sandbox import (
    BwrapSandbox,
    SandboxCommand,
    SandboxResult,
    minimal_sandbox_env,
)


def _request(root: Path) -> SandboxCommand:
    return SandboxCommand(
        command="echo ok",
        cwd=root,
        root=root,
        env=minimal_sandbox_env(),
        timeout_s=5.0,
        max_output_bytes=4096,
    )


def _write_script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_bwrap_build_command_hardening_home_mask_and_bind_order(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    sub = root / "sub"
    sub.mkdir(parents=True)
    sandbox = BwrapSandbox(
        which=lambda name: {
            "bwrap": "/usr/bin/bwrap",
            "bash": "/bin/bash",
        }.get(name),
        runner=lambda *args, **kwargs: SandboxResult(exit_code=0),
    )
    assert sandbox.probe() is True
    argv = sandbox.build_command(
        SandboxCommand(
            command="echo hi",
            cwd=sub,
            root=root,
            env=minimal_sandbox_env(),
            timeout_s=5.0,
            max_output_bytes=4096,
        )
    )
    assert argv[0] == "/usr/bin/bwrap"
    assert "--cap-drop" in argv
    assert argv[argv.index("--cap-drop") + 1] == "ALL"
    assert "--unshare-user" in argv
    assert "--disable-userns" in argv
    assert "--unshare-user-try" not in argv
    assert "--unshare-net" in argv
    assert argv.count("--unshare-pid") == 1
    assert "--tmpfs" in argv
    home_index = argv.index("--tmpfs", 0)
    assert argv[home_index : home_index + 4] == [
        "--tmpfs",
        "/home",
        "--tmpfs",
        "/root",
    ]
    bind_index = argv.index("--bind")
    assert bind_index > home_index + 3
    assert argv[bind_index + 1 : bind_index + 3] == [str(root), str(root)]
    chdir_index = argv.index("--chdir")
    assert argv[chdir_index + 1] == str(sub)
    assert argv[-5:] == [
        "/bin/bash",
        "--noprofile",
        "--norc",
        "-c",
        "echo hi",
    ]
    assert sandbox.selected_hardening_args == (
        "--cap-drop",
        "ALL",
        "--unshare-user",
        "--disable-userns",
    )
    assert sandbox.hardening_warnings == ()

    # Workspace under /home must re-bind after /home tmpfs and stay writable.
    home_root = Path("/home/example/project/ws")
    home_sub = home_root / "sub"
    home_argv = sandbox.build_command(
        SandboxCommand(
            command="pwd",
            cwd=home_sub,
            root=home_root,
            env=minimal_sandbox_env(),
            timeout_s=5.0,
            max_output_bytes=4096,
        )
    )
    home_tmpfs = home_argv.index("--tmpfs", home_argv.index("--dev"))
    home_bind = home_argv.index("--bind")
    assert home_argv[home_tmpfs : home_tmpfs + 2] == ["--tmpfs", "/home"]
    assert home_bind > home_tmpfs
    assert home_argv[home_bind + 1 : home_bind + 3] == [
        str(home_root),
        str(home_root),
    ]
    # Workspace under /tmp must not get a tmpfs /tmp masking it.
    pairs = list(zip(argv, argv[1:], strict=False))
    assert ("--tmpfs", "/tmp") not in pairs


def test_bwrap_probe_includes_hardening_flags_and_fails_closed(
    tmp_path: Path,
) -> None:
    calls_file = tmp_path / "calls.log"
    script = _write_script(
        tmp_path / "bwrap-log",
        f'printf "%s\\n" "$*" >> {shlex.quote(str(calls_file))}\n'
        'case " $* " in\n'
        '  *" /bin/true "*) exit 0;;\n'
        "esac\n"
        "exit 7\n",
    )
    sandbox = BwrapSandbox(executable=str(script))
    assert sandbox.probe() is True
    calls = calls_file.read_text(encoding="utf-8").splitlines()
    assert calls
    first = calls[0]
    assert "--cap-drop ALL" in first
    assert "--unshare-user" in first
    assert "--disable-userns" in first
    assert "--tmpfs /home" in first
    assert "--tmpfs /root" in first
    assert "/bin/true" in first
    assert sandbox.selected_hardening_args == (
        "--cap-drop",
        "ALL",
        "--unshare-user",
        "--disable-userns",
    )
    assert sandbox.hardening_warnings == ()

    bad = _write_script(tmp_path / "bad-bwrap", "exit 1\n")
    failing = BwrapSandbox(executable=str(bad))
    assert failing.probe() is False
    assert failing.last_probe_error is not None
    error = failing.last_probe_error.lower()
    assert "probe" in error
    for flag in (
        "--cap-drop",
        "--unshare-user",
        "--disable-userns",
        "--unshare-user-try",
    ):
        assert flag in failing.last_probe_error
    # Fail closed: run must not launch command after failed probe.
    with pytest.raises(Exception, match="probe|sandbox"):
        import asyncio

        asyncio.run(failing.run(_request(tmp_path)))


def test_bwrap_probe_fallback_when_flags_unavailable(tmp_path: Path) -> None:
    # disable-userns unsupported -> fallback to --unshare-user-try.
    script_disable = _write_script(
        tmp_path / "no-disable",
        'case " $* " in\n'
        '  *" --disable-userns "*) echo "unrecognized option --disable-userns" >&2; exit 1;;\n'
        '  *" /bin/true "*) exit 0;;\n'
        "esac\n"
        "exit 7\n",
    )
    sandbox_disable = BwrapSandbox(executable=str(script_disable))
    assert sandbox_disable.probe() is True
    assert "--disable-userns" not in sandbox_disable.selected_hardening_args
    assert "--unshare-user-try" in sandbox_disable.selected_hardening_args
    assert any("disable-userns" in warning for warning in sandbox_disable.hardening_warnings)
    fallback_argv = sandbox_disable.build_command(_request(tmp_path))
    assert "--unshare-user-try" in fallback_argv
    assert "--disable-userns" not in fallback_argv
    assert "--cap-drop" in fallback_argv

    # cap-drop unsupported -> fallback omits cap-drop explicitly.
    script_cap = _write_script(
        tmp_path / "no-cap-drop",
        'case " $* " in\n'
        '  *" --cap-drop "*) echo "unrecognized option --cap-drop" >&2; exit 1;;\n'
        '  *" /bin/true "*) exit 0;;\n'
        "esac\n"
        "exit 7\n",
    )
    sandbox_cap = BwrapSandbox(executable=str(script_cap))
    assert sandbox_cap.probe() is True
    assert "--cap-drop" not in sandbox_cap.selected_hardening_args
    assert any("cap-drop" in warning for warning in sandbox_cap.hardening_warnings)
    cap_argv = sandbox_cap.build_command(_request(tmp_path))
    assert "--cap-drop" not in cap_argv
    assert "--disable-userns" in cap_argv

    # Help-based feature detection for a fake bwrap executable.
    script_help = _write_script(
        tmp_path / "help-no-disable",
        'case " $* " in\n'
        '  *" --help "*) echo "usage: --help --cap-drop ALL --unshare-user-try"; exit 0;;\n'
        '  *" /bin/true "*) exit 0;;\n'
        "esac\n"
        "exit 7\n",
    )
    help_sandbox = BwrapSandbox(executable=str(script_help))
    assert help_sandbox.probe() is True
    assert "--cap-drop" in help_sandbox.selected_hardening_args
    assert "--unshare-user-try" in help_sandbox.selected_hardening_args
    assert "--disable-userns" not in help_sandbox.selected_hardening_args
    assert any("disable-userns" in w for w in help_sandbox.hardening_warnings)

    # probe_runner fallback also works and sees new flags.
    seen: list[list[str]] = []

    def probe_runner(argv: list[str], **kwargs: Any) -> SandboxResult:
        seen.append(argv)
        if "--disable-userns" in argv:
            return SandboxResult(exit_code=1, stderr="userns disabled")
        return SandboxResult(exit_code=0)

    probe_sandbox = BwrapSandbox(
        which=lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
        runner=lambda *a, **k: SandboxResult(),
        probe_runner=probe_runner,
    )
    assert probe_sandbox.probe() is True
    assert len(seen) >= 2
    assert "--cap-drop" in seen[0]
    assert "--unshare-user-try" in seen[1]
    assert "--unshare-user-try" in probe_sandbox.selected_hardening_args
    assert probe_sandbox.hardening_warnings

    # If no variant works at all, probe is fail-closed with explicit error.
    all_bad = BwrapSandbox(
        which=lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
        runner=lambda *a, **k: SandboxResult(),
        probe_runner=lambda *a, **k: SandboxResult(
            exit_code=1,
            stderr="all flags rejected",
        ),
    )
    assert all_bad.probe() is False
    assert "all flags rejected" in (all_bad.last_probe_error or "")


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap not installed")
async def test_bwrap_real_smoke_home_hidden_workspace_writable_cap_drop(
    tmp_path: Path,
) -> None:
    sandbox = BwrapSandbox()
    if not sandbox.available() or not sandbox.probe():
        pytest.skip(f"bwrap unavailable in environment: {sandbox.last_probe_error}")
    assert "--cap-drop" in sandbox.selected_hardening_args
    assert (
        "--disable-userns" in sandbox.selected_hardening_args
        or "--unshare-user-try" in sandbox.selected_hardening_args
    )

    # Workspace under /tmp remains writable and home is hidden.
    tmp_root = tmp_path / "ws"
    tmp_root.mkdir()
    request = SandboxCommand(
        command=(
            "echo written > out.txt && cat out.txt && "
            "test ! -e /home/hidden-secret && "
            "test ! -e /root/hidden-secret && "
            "grep '^CapEff:' /proc/self/status"
        ),
        cwd=tmp_root,
        root=tmp_root,
        env=minimal_sandbox_env(),
        timeout_s=5.0,
        max_output_bytes=4096,
    )
    result = await sandbox.run(request)
    assert result.exit_code == 0, result.stderr
    assert "written" in result.stdout
    cap_line = next(line for line in result.stdout.splitlines() if line.startswith("CapEff:"))
    assert int(cap_line.split(":", 1)[1].strip(), 16) == 0
    assert (tmp_root / "out.txt").read_text(encoding="utf-8").strip() == "written"

    # Real workspace under /home: hidden home siblings, workspace re-bound & writable.
    home = Path.home()
    base: Path | None = None
    for candidate in (
        home / "Projects" / "Hellenic",
        home / ".cache",
        home,
    ):
        if candidate.is_dir() and os.access(candidate, os.W_OK | os.X_OK):
            base = candidate
            break
    if base is None:
        pytest.skip("no writable directory under $HOME for bwrap home smoke")
    home_workspace: Path | None = None
    secret_path: Path | None = None
    try:
        home_workspace = Path(tempfile.mkdtemp(prefix="hellen-bwrap-home-", dir=str(base)))
        secret_path = base / f".hellen-home-secret-{os.getpid()}"
        secret_path.write_text("top-secret\n", encoding="utf-8")
        if not str(home_workspace).startswith(str(home)):
            pytest.skip("workspace is not under $HOME")
        home_request = SandboxCommand(
            command=(
                "echo home-ok > home.txt && cat home.txt && "
                f"test ! -e {shlex.quote(str(secret_path))} && "
                "grep '^CapEff:' /proc/self/status"
            ),
            cwd=home_workspace,
            root=home_workspace,
            env=minimal_sandbox_env(),
            timeout_s=5.0,
            max_output_bytes=4096,
        )
        home_result = await sandbox.run(home_request)
        assert home_result.exit_code == 0, home_result.stderr
        assert "home-ok" in home_result.stdout
        cap_line = next(
            line for line in home_result.stdout.splitlines() if line.startswith("CapEff:")
        )
        assert int(cap_line.split(":", 1)[1].strip(), 16) == 0
        assert (home_workspace / "home.txt").read_text(encoding="utf-8").strip() == "home-ok"
    finally:
        if secret_path is not None:
            secret_path.unlink(missing_ok=True)
        if home_workspace is not None:
            shutil.rmtree(home_workspace, ignore_errors=True)
