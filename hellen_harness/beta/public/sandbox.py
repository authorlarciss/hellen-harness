"""Fail-closed sandbox abstraction и bubblewrap backend для shell.exec."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import os
import re
import shutil
import signal
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SANDBOX_TIMEOUT_S = 30.0
DEFAULT_MAX_OUTPUT_BYTES = 65536
DEFAULT_MIN_ENV_KEYS = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TERM",
    "HOME",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
)


class SandboxUnavailableError(RuntimeError):
    """Sandbox не доступен/не инициализировался: handler обязан не запускать process."""

    error_code = "sandbox_unavailable"


@dataclass(frozen=True, slots=True)
class SandboxCommand:
    """Параметры одного sandbox-запуска."""

    command: str
    cwd: Path
    root: Path
    env: Mapping[str, str]
    timeout_s: float
    max_output_bytes: int


SandboxRequest = SandboxCommand
SandboxExec = SandboxCommand


@dataclass(frozen=True, slots=True)
class SandboxResult:
    """Результат выполнения внутри sandbox."""

    exit_code: int | None = 0
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False
    timed_out: bool = False


class SandboxBackend(ABC):
    """Backend, который умеет fail-closed проверку и запуск команды."""

    @property
    def name(self) -> str:
        return type(self).__name__

    def available(self) -> bool:
        probe = getattr(self, "probe", None)
        if callable(probe):
            return bool(probe())
        return False

    def is_available(self) -> bool:
        return self.available()

    def probe(self) -> bool:
        return self.available()

    @abstractmethod
    async def run(self, request: SandboxCommand) -> SandboxResult: ...


def minimal_sandbox_env(
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Минимальный allowlist env; host secrets/proxy/ssh никогда не наследуются."""
    source = base_env if base_env is not None else {}
    path = source.get("PATH") or os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin"
    lang = source.get("LANG") or "C.UTF-8"
    return {
        "PATH": path,
        "LANG": lang,
        "LC_ALL": "C.UTF-8",
        "TERM": "dumb",
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "XDG_CONFIG_HOME": "/tmp/.config",
        "XDG_CACHE_HOME": "/tmp/.cache",
        "XDG_DATA_HOME": "/tmp/.local/share",
    }


scrubbed_env = minimal_sandbox_env


def _coerce_result(raw: Any) -> SandboxResult:
    if isinstance(raw, SandboxResult):
        return raw
    if isinstance(raw, Mapping):
        stdout = raw.get("stdout", "")
        stderr = raw.get("stderr", "")
        return SandboxResult(
            exit_code=raw.get("exit_code", raw.get("returncode")),
            stdout=_to_text(stdout),
            stderr=_to_text(stderr),
            truncated=bool(raw.get("truncated", False)),
            timed_out=bool(raw.get("timed_out", False)),
        )
    exit_code = getattr(raw, "exit_code", getattr(raw, "returncode", None))
    stdout = getattr(raw, "stdout", "")
    stderr = getattr(raw, "stderr", "")
    truncated = bool(getattr(raw, "truncated", False))
    timed_out = bool(getattr(raw, "timed_out", False))
    return SandboxResult(
        exit_code=exit_code,
        stdout=_to_text(stdout),
        stderr=_to_text(stderr),
        truncated=truncated,
        timed_out=timed_out,
    )


def _to_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


async def _read_stream(
    stream: asyncio.StreamReader | None,
    max_bytes: int,
) -> tuple[bytes, bool]:
    if stream is None:
        return b"", False
    chunks: list[bytes] = []
    total = 0
    truncated = False
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        remaining = max_bytes - total
        if remaining > 0:
            take = chunk[:remaining]
            chunks.append(take)
            total += len(take)
            if len(take) < len(chunk):
                truncated = True
        else:
            truncated = True
    return b"".join(chunks), truncated


async def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    pid = proc.pid
    if pid is not None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGKILL)
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()


async def _run_subprocess(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    max_output_bytes: int,
) -> SandboxResult:
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=dict(env),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as error:
        raise SandboxUnavailableError(f"sandbox process failed to start: {error}") from error

    stdout_task = asyncio.create_task(_read_stream(proc.stdout, max_output_bytes))
    stderr_task = asyncio.create_task(_read_stream(proc.stderr, max_output_bytes))
    timed_out = False
    try:
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout_s)
        except TimeoutError:
            timed_out = True
            await _kill_process_group(proc)
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                if proc.returncode is None:
                    proc.kill()
                await proc.wait()

        async def collect(task: asyncio.Task[tuple[bytes, bool]]) -> tuple[bytes, bool]:
            try:
                return await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
            except (TimeoutError, asyncio.CancelledError):
                task.cancel()
                return b"", True

        stdout_bytes, stdout_truncated = await collect(stdout_task)
        stderr_bytes, stderr_truncated = await collect(stderr_task)
    except asyncio.CancelledError:
        await _kill_process_group(proc)
        if proc.returncode is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)
        stdout_task.cancel()
        stderr_task.cancel()
        raise
    truncated = stdout_truncated or stderr_truncated
    if len(stdout_bytes) + len(stderr_bytes) > max_output_bytes:
        truncated = True
        remaining = max_output_bytes
        if len(stdout_bytes) > remaining:
            stdout_bytes = stdout_bytes[:remaining]
            remaining = 0
        else:
            remaining -= len(stdout_bytes)
        stderr_bytes = stderr_bytes[:remaining]
    return SandboxResult(
        exit_code=None if timed_out else proc.returncode,
        stdout=stdout_bytes.decode("utf-8", "replace"),
        stderr=stderr_bytes.decode("utf-8", "replace"),
        truncated=truncated,
        timed_out=timed_out,
    )


@dataclass(frozen=True, slots=True)
class _BwrapHardening:
    cap_drop: bool = True
    user_ns: str = "disable"  # disable | try | none


_DEFAULT_HARDENING = _BwrapHardening()
_HARDENING_VARIANTS = (
    _BwrapHardening(True, "disable"),
    _BwrapHardening(True, "try"),
    _BwrapHardening(True, "none"),
    _BwrapHardening(False, "disable"),
    _BwrapHardening(False, "try"),
    _BwrapHardening(False, "none"),
)
_HARDENING_FLAG_NAMES = (
    "--cap-drop",
    "--unshare-user",
    "--disable-userns",
    "--unshare-user-try",
)


class BwrapSandbox(SandboxBackend):
    """Fail-closed bubblewrap backend (Linux)."""

    def __init__(
        self,
        executable: str = "bwrap",
        *,
        bash: str | None = None,
        which: Callable[[str], str | None] | None = None,
        runner: Callable[..., Any] | None = None,
        probe_runner: Callable[..., Any] | None = None,
        ready: bool | None = None,
        probe_timeout_s: float = 5.0,
        allow_network: bool = False,
        tmpfs_tmp: bool = True,
        hide_home: bool = True,
    ) -> None:
        self._executable = executable
        self._bash = bash
        self._which = which
        self._runner = runner
        self._probe_runner = probe_runner
        self._ready_override = ready
        self._probe_timeout_s = float(probe_timeout_s)
        self._allow_network = allow_network
        self._tmpfs_tmp = tmpfs_tmp
        self._hide_home = hide_home
        self.last_probe_error: str | None = None
        self._selected_hardening: _BwrapHardening = _DEFAULT_HARDENING
        self._hardening_warnings: tuple[str, ...] = ()
        self._help_options: set[str] | None = None

    @property
    def name(self) -> str:
        return "bwrap"

    def _which_path(self, name: str) -> str | None:
        which = self._which or shutil.which
        return which(name)

    def available(self) -> bool:
        return self._which_path(self._executable) is not None

    @property
    def hardening_warnings(self) -> tuple[str, ...]:
        return self._hardening_warnings

    @property
    def selected_hardening_args(self) -> tuple[str, ...]:
        return tuple(self._hardening_args(self._selected_hardening))

    def _hardening_args(self, hardening: _BwrapHardening) -> list[str]:
        argv: list[str] = []
        if hardening.cap_drop:
            argv.extend(["--cap-drop", "ALL"])
        if hardening.user_ns == "disable":
            argv.extend(["--unshare-user", "--disable-userns"])
        elif hardening.user_ns == "try":
            argv.append("--unshare-user-try")
        return argv

    def _probe_command_for(
        self,
        bwrap: str,
        hardening: _BwrapHardening,
    ) -> list[str]:
        argv = [
            bwrap,
            "--die-with-parent",
            "--new-session",
            "--unshare-pid",
            "--unshare-uts",
            "--unshare-ipc",
        ]
        argv.extend(self._hardening_args(hardening))
        argv.extend(
            [
                "--ro-bind",
                "/",
                "/",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
            ]
        )
        if not self._allow_network:
            argv.append("--unshare-net")
        if self._hide_home:
            argv.extend(["--tmpfs", "/home", "--tmpfs", "/root"])
        argv.extend(["--", "/bin/true"])
        return argv

    def _probe_command(self, bwrap: str) -> list[str]:
        return self._probe_command_for(bwrap, self._selected_hardening)

    def _harness_warnings(self, hardening: _BwrapHardening) -> tuple[str, ...]:
        warnings: list[str] = []
        if not hardening.cap_drop:
            warnings.append(
                "hardening fallback: --cap-drop ALL unavailable; continuing without cap-drop"
            )
        if hardening.user_ns == "try":
            warnings.append(
                "hardening fallback: --disable-userns unavailable; using --unshare-user-try"
            )
        elif hardening.user_ns == "none":
            warnings.append(
                "hardening fallback: user namespace hardening unavailable; "
                "continuing without --disable-userns/--unshare-user-try"
            )
        return tuple(warnings)

    def _help_supported_flags(self, path: str) -> set[str] | None:
        if self._help_options is not None:
            return self._help_options
        try:
            raw_header = Path(path).read_bytes()[:4]
        except OSError:
            return None
        if raw_header != b"\x7fELF":
            try:
                if "--help" not in Path(path).read_text(
                    encoding="utf-8",
                    errors="ignore",
                ):
                    return None
            except OSError:
                return None
        try:
            completed = subprocess.run(  # noqa: S603 - internal bwrap help probe
                [path, "--help"],
                capture_output=True,
                timeout=2.0,
                check=False,
                start_new_session=True,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if completed.returncode != 0:
            return None
        text = completed.stdout.decode("utf-8", "replace") + completed.stderr.decode(
            "utf-8", "replace"
        )
        options = set(re.findall(r"--[a-z0-9-]+", text))
        if "--help" not in text and not options:
            return None
        if not options:
            return None
        self._help_options = options
        return options

    def _hardening_candidates(self, path: str) -> list[_BwrapHardening]:
        options = self._help_supported_flags(path)
        candidates: list[_BwrapHardening] = []
        for hardening in _HARDENING_VARIANTS:
            if options is not None:
                if hardening.cap_drop and "--cap-drop" not in options:
                    continue
                if hardening.user_ns == "disable" and not {
                    "--unshare-user",
                    "--disable-userns",
                }.issubset(options):
                    continue
                if hardening.user_ns == "try" and "--unshare-user-try" not in options:
                    continue
            candidates.append(hardening)
        if self._selected_hardening in candidates:
            candidates.remove(self._selected_hardening)
            candidates.insert(0, self._selected_hardening)
        if not candidates:
            candidates.append(_BwrapHardening(False, "none"))
        return candidates

    def _probe_variant_once(
        self,
        path: str,
        hardening: _BwrapHardening,
    ) -> tuple[bool, str | None]:
        argv = self._probe_command_for(path, hardening)
        if self._probe_runner is not None:
            try:
                raw = self._probe_runner(
                    argv,
                    cwd=Path("/"),
                    env=minimal_sandbox_env(),
                    timeout_s=self._probe_timeout_s,
                    max_output_bytes=4096,
                )
            except Exception as error:  # noqa: BLE001
                return False, f"sandbox probe failed: {error}"
            if isinstance(raw, bool):
                if not raw:
                    return False, "sandbox probe returned false"
                return True, None
            if isinstance(raw, Mapping):
                code = raw.get("exit_code", raw.get("returncode"))
                stderr = raw.get("stderr", "")
            else:
                code = getattr(raw, "exit_code", getattr(raw, "returncode", None))
                stderr = getattr(raw, "stderr", "")
            if code == 0:
                return True, None
            detail = str(stderr or "").strip()[-200:]
            return False, f"sandbox probe exited {code}" + (f": {detail}" if detail else "")
        try:
            completed = subprocess.run(  # noqa: S603 - readiness probe argv is internal
                argv,
                cwd="/",
                env=minimal_sandbox_env(),
                capture_output=True,
                timeout=self._probe_timeout_s,
                check=False,
                start_new_session=True,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return False, f"sandbox probe failed: {error}"
        if completed.returncode != 0:
            stderr = completed.stderr.decode("utf-8", "replace").strip()
            return False, f"sandbox probe exited {completed.returncode}" + (
                f": {stderr[-300:]}" if stderr else ""
            )
        return True, None

    def probe(self) -> bool:
        """Fail-closed readiness probe with hardening flag fallback."""
        self.last_probe_error = None
        self._hardening_warnings = ()
        if self._ready_override is not None:
            self._selected_hardening = _DEFAULT_HARDENING
            if not self._ready_override:
                self.last_probe_error = "sandbox probe override is false"
            return bool(self._ready_override)
        path = self._which_path(self._executable)
        if path is None:
            self.last_probe_error = f"sandbox executable {self._executable!r} not found"
            return False
        if self._probe_runner is None and self._runner is not None:
            # Injected runner is a transport double: assume initialized sandbox.
            self._selected_hardening = _DEFAULT_HARDENING
            return True
        candidates = self._hardening_candidates(path)
        failures: list[str] = []
        for hardening in candidates:
            ok, error = self._probe_variant_once(path, hardening)
            if ok:
                self._selected_hardening = hardening
                self._hardening_warnings = self._harness_warnings(hardening)
                return True
            label = f"cap-drop={'on' if hardening.cap_drop else 'off'},userns={hardening.user_ns}"
            failures.append(f"{label}: {error or 'probe failed'}")
        detail = " | ".join(failures[-3:])
        self.last_probe_error = (
            "sandbox probe failed for hardening variants "
            f"({', '.join(_HARDENING_FLAG_NAMES)}): {detail}"
        )
        return False

    is_ready = probe

    def _bash_path(self) -> str:
        if self._bash is not None:
            return self._bash
        return self._which_path("bash") or "/bin/bash"

    def build_command(self, request: SandboxCommand) -> list[str]:
        bwrap = self._which_path(self._executable)
        if bwrap is None:
            raise SandboxUnavailableError(f"sandbox executable {self._executable!r} not found")
        root = Path(request.root).expanduser().resolve()
        cwd = Path(request.cwd).expanduser().resolve()
        if cwd != root and root not in cwd.parents:
            raise ValueError(f"sandbox cwd {cwd} escapes root {root}")
        argv: list[str] = [
            bwrap,
            "--die-with-parent",
            "--new-session",
            "--unshare-pid",
            "--unshare-uts",
            "--unshare-ipc",
        ]
        argv.extend(self._hardening_args(self._selected_hardening))
        argv.extend(
            [
                "--ro-bind",
                "/",
                "/",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
            ]
        )
        if not self._allow_network:
            argv.append("--unshare-net")
        if self._hide_home:
            # Hide home/root contents first; workspace root is re-bound below
            # (also safe when workspace itself lives under /home or /root).
            argv.extend(["--tmpfs", "/home", "--tmpfs", "/root"])
        root_is_under_tmp = root == Path("/tmp") or Path("/tmp") in root.parents
        if self._tmpfs_tmp and not root_is_under_tmp:
            argv.extend(["--tmpfs", "/tmp"])
        argv.extend(
            [
                "--bind",
                str(root),
                str(root),
                "--chdir",
                str(cwd),
                "--",
                self._bash_path(),
                "--noprofile",
                "--norc",
                "-c",
                request.command,
            ]
        )
        return argv

    @property
    def supports_job_streaming(self) -> bool:
        return self._runner is None

    async def run_stream(
        self,
        request: SandboxCommand,
        *,
        on_output: Callable[[str, str], None],
    ) -> SandboxResult:
        """Spawn process group and stream output chunks to on_output(stream, text)."""
        if self._runner is not None:
            raise SandboxUnavailableError("custom sandbox runner does not support streaming")
        if not self.available():
            raise SandboxUnavailableError(f"sandbox executable {self._executable!r} not found")
        if not self.probe():
            raise SandboxUnavailableError(self.last_probe_error or "sandbox readiness probe failed")
        argv = self.build_command(request)
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(request.root),
                env=dict(request.env),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as error:
            raise SandboxUnavailableError(f"sandbox process failed to start: {error}") from error

        async def pump(
            stream: asyncio.StreamReader | None,
            stream_name: str,
        ) -> None:
            if stream is None:
                return
            try:
                while True:
                    chunk = await stream.read(65536)
                    if not chunk:
                        break
                    text = chunk.decode("utf-8", "replace")
                    with contextlib.suppress(Exception):
                        on_output(stream_name, text)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - output pump must not break job
                return

        stdout_task = asyncio.create_task(pump(proc.stdout, "stdout"))
        stderr_task = asyncio.create_task(pump(proc.stderr, "stderr"))
        timed_out = False
        try:
            try:
                await asyncio.wait_for(proc.wait(), timeout=request.timeout_s)
            except TimeoutError:
                timed_out = True
                await _kill_process_group(proc)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except TimeoutError:
                    if proc.returncode is None:
                        proc.kill()
                    await proc.wait()
            for task in (stdout_task, stderr_task):
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
                except (TimeoutError, asyncio.CancelledError):
                    task.cancel()
        except asyncio.CancelledError:
            await _kill_process_group(proc)
            if proc.returncode is None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
            stdout_task.cancel()
            stderr_task.cancel()
            raise
        return SandboxResult(
            exit_code=None if timed_out else proc.returncode,
            stdout="",
            stderr="",
            truncated=False,
            timed_out=timed_out,
        )

    async def run(self, request: SandboxCommand) -> SandboxResult:
        if not self.available():
            raise SandboxUnavailableError(f"sandbox executable {self._executable!r} not found")
        if not self.probe():
            raise SandboxUnavailableError(self.last_probe_error or "sandbox readiness probe failed")
        argv = self.build_command(request)
        runner = self._runner or _run_subprocess
        kwargs: dict[str, Any] = {
            "cwd": Path(request.root),
            "env": dict(request.env),
            "timeout_s": request.timeout_s,
            "max_output_bytes": request.max_output_bytes,
        }
        if self._runner is not None:
            parameters: Mapping[str, inspect.Parameter]
            try:
                parameters = inspect.signature(runner).parameters
            except (TypeError, ValueError):
                parameters = {}
            if "timeout_s" not in parameters and "timeout" in parameters:
                kwargs["timeout"] = kwargs.pop("timeout_s")
        raw = runner(argv, **kwargs)
        if inspect.isawaitable(raw):
            raw = await raw
        return _coerce_result(raw)


BwrapBackend = BwrapSandbox
BubblewrapSandbox = BwrapSandbox
BubblewrapBackend = BwrapSandbox
SandboxUnavailable = SandboxUnavailableError


__all__ = [
    "DEFAULT_MAX_OUTPUT_BYTES",
    "DEFAULT_MIN_ENV_KEYS",
    "DEFAULT_SANDBOX_TIMEOUT_S",
    "BubblewrapBackend",
    "BubblewrapSandbox",
    "BwrapBackend",
    "BwrapSandbox",
    "SandboxBackend",
    "SandboxCommand",
    "SandboxExec",
    "SandboxRequest",
    "SandboxResult",
    "SandboxUnavailable",
    "SandboxUnavailableError",
    "minimal_sandbox_env",
    "scrubbed_env",
]
