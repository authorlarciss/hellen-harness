"""Fail-closed sandbox abstraction и bubblewrap backend для shell.exec."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import inspect
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

DEFAULT_SANDBOX_TIMEOUT_S = 30.0
DEFAULT_MAX_OUTPUT_BYTES = 65536
#: Maximum UTF-8 stdin payload accepted by shell.exec/SandboxCommand.
DEFAULT_MAX_STDIN_BYTES = 1024 * 1024
MAX_STDIN_BYTES = DEFAULT_MAX_STDIN_BYTES
MAX_SANDBOX_STDIN_BYTES = MAX_STDIN_BYTES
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


class SandboxMode(StrEnum):
    """Режим sandbox для shell-контура (DSH-совместимые имена)."""

    READ_ONLY = "read-only"
    WORKSPACE_WRITE = "workspace-write"
    DANGER_FULL_ACCESS = "danger-full-access"


DEFAULT_SANDBOX_MODE = SandboxMode.WORKSPACE_WRITE
DEFAULT_RLIMIT_CPU_S = 30
DEFAULT_RLIMIT_AS_BYTES = 1024 * 1024 * 1024
DEFAULT_RLIMIT_NPROC = 256
DEFAULT_RLIMIT_NOFILE = 256
DEFAULT_RLIMIT_CPU = DEFAULT_RLIMIT_CPU_S
DEFAULT_RLIMIT_AS = DEFAULT_RLIMIT_AS_BYTES
SCMP_ACT_ALLOW = 0x7FFF0000
SCMP_ACT_ERRNO_EPERM = 0x00050001
DEFAULT_SECCOMP_DENY_SYSCALLS = (
    "ptrace",
    "mount",
    "umount2",
    "pivot_root",
    "chroot",
    "setns",
    "unshare",
    "kexec_load",
    "kexec_file_load",
    "reboot",
    "swapon",
    "swapoff",
    "init_module",
    "delete_module",
    "bpf",
    "keyctl",
    "add_key",
    "request_key",
    "io_uring_setup",
    "process_vm_readv",
    "process_vm_writev",
    "perf_event_open",
    "userfaultfd",
)

#: Landlock helper script shipped with harness (bound read-only inside bwrap).
LANDLOCK_HELPER_PATH = Path(__file__).resolve().with_name("landlock_helper.py")
LANDLOCK_HELPER_INSIDE_PATH = "/run/hellen-landlock-helper.py"
PTY_HELPER_PATH = Path(__file__).resolve().with_name("pty_helper.py")
PTY_HELPER_INSIDE_PATH = "/run/hellen-pty-helper.py"
LANDLOCK_SYSCALL_NUMBERS = (444, 445, 446)
LANDLOCK_CREATE_RULESET_SYSCALL = 444
LANDLOCK_ADD_RULE_SYSCALL = 445
LANDLOCK_RESTRICT_SELF_SYSCALL = 446
LANDLOCK_RULE_PATH_BENEATH = 1
LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 4
LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 5
LANDLOCK_ACCESS_FS_MAKE_CHAR = 1 << 6
LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 7
LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 8
LANDLOCK_ACCESS_FS_MAKE_SOCK = 1 << 9
LANDLOCK_ACCESS_FS_MAKE_FIFO = 1 << 10
LANDLOCK_ACCESS_FS_MAKE_BLOCK = 1 << 11
LANDLOCK_ACCESS_FS_MAKE_SYM = 1 << 12
LANDLOCK_ACCESS_FS_REFER = 1 << 13
LANDLOCK_ACCESS_FS_TRUNCATE = 1 << 14
LANDLOCK_WRITE_ONLY_ACCESS_FS = (
    LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_REMOVE_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_FILE
    | LANDLOCK_ACCESS_FS_MAKE_CHAR
    | LANDLOCK_ACCESS_FS_MAKE_DIR
    | LANDLOCK_ACCESS_FS_MAKE_REG
    | LANDLOCK_ACCESS_FS_MAKE_SOCK
    | LANDLOCK_ACCESS_FS_MAKE_FIFO
    | LANDLOCK_ACCESS_FS_MAKE_BLOCK
    | LANDLOCK_ACCESS_FS_MAKE_SYM
    | LANDLOCK_ACCESS_FS_REFER
    | LANDLOCK_ACCESS_FS_TRUNCATE
)


class _LandlockUnavailableError(RuntimeError):
    pass


def _parse_landlock_policy(value: bool | str | None) -> str:
    if value is None:
        return "auto"
    if isinstance(value, bool):
        return "auto" if value else "off"
    if isinstance(value, str):
        normalized = value.strip().lower().replace("_", "-")
        if normalized in {"auto", "on", "true", "warn", "warning"}:
            return "auto"
        if normalized in {
            "required",
            "require",
            "strict",
            "enforce",
            "fail-closed",
            "failclosed",
        }:
            return "required"
        if normalized in {"off", "false", "disabled", "disable", "none"}:
            return "off"
    raise ValueError(f"invalid landlock policy {value!r}")


_SANDBOX_MODE_ALIASES = {
    "read-only": SandboxMode.READ_ONLY,
    "readonly": SandboxMode.READ_ONLY,
    "workspace-write": SandboxMode.WORKSPACE_WRITE,
    "workspace": SandboxMode.WORKSPACE_WRITE,
    "danger-full-access": SandboxMode.DANGER_FULL_ACCESS,
    "danger": SandboxMode.DANGER_FULL_ACCESS,
}


class SandboxDangerFullAccessError(SandboxUnavailableError):
    """danger-full-access запрошен без явного opt-in."""

    error_code = "danger_full_access_denied"


SandboxDangerFullAccessDeniedError = SandboxDangerFullAccessError


def coerce_sandbox_mode(
    value: SandboxMode | str | None,
    *,
    default: SandboxMode | str | None = None,
) -> SandboxMode:
    if isinstance(value, SandboxMode):
        return value
    if value is None:
        if default is None:
            raise ValueError("sandbox mode is required")
        return coerce_sandbox_mode(default)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"invalid sandbox mode {value!r}")
    normalized = value.strip().lower().replace("_", "-")
    try:
        return _SANDBOX_MODE_ALIASES[normalized]
    except KeyError:
        raise ValueError(f"invalid sandbox mode {value!r}") from None


def _extract_mode_from_mapping(source: Mapping[str, Any] | None) -> SandboxMode | None:
    if not source:
        return None
    for key in (
        "sandbox_mode",
        "sandbox_permissions",
        "mode",
        "requested_sandbox_mode",
        "requested_mode",
        "sandbox",
    ):
        raw = source.get(key)
        if raw is None:
            continue
        if isinstance(raw, str) and not raw.strip():
            continue
        return coerce_sandbox_mode(raw)
    return None


def resolve_sandbox_mode(
    *,
    default: SandboxMode | str = DEFAULT_SANDBOX_MODE,
    arguments: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    context: Any | None = None,
    explicit: SandboxMode | str | None = None,
) -> SandboxMode:
    """Resolve sandbox mode: explicit arg > arguments > context > metadata > default."""
    if explicit is not None:
        return coerce_sandbox_mode(explicit)
    arg_mode = _extract_mode_from_mapping(arguments)
    if arg_mode is not None:
        return arg_mode
    if context is not None:
        raw_context = getattr(context, "sandbox_mode", None)
        if isinstance(raw_context, str) and raw_context.strip():
            return coerce_sandbox_mode(raw_context)
        meta_mode = _extract_mode_from_mapping(getattr(context, "metadata", None))
        if meta_mode is not None:
            return meta_mode
    meta_mode = _extract_mode_from_mapping(metadata)
    if meta_mode is not None:
        return meta_mode
    return coerce_sandbox_mode(default)


def _truthy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def metadata_allows_danger_full_access(metadata: Mapping[str, Any] | None) -> bool:
    """Explicit server-side opt-in from metadata (never model args)."""
    if not isinstance(metadata, Mapping):
        return False
    return any(
        _truthy_flag(metadata.get(key))
        for key in (
            "allow_danger_full_access",
            "danger_full_access",
            "allow_danger",
        )
    )


def context_allows_danger_full_access(context: Any | None) -> bool:
    """Explicit server-side opt-in from context metadata (never model args)."""
    if context is None:
        return False
    metadata = getattr(context, "metadata", None)
    if not isinstance(metadata, Mapping):
        return False
    return metadata_allows_danger_full_access(metadata)


def _normalize_limit(value: Any, *, what: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"rlimit {what} must be a positive integer or None")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"rlimit {what} must be a positive integer or None")
    if not numeric.is_integer():
        raise ValueError(f"rlimit {what} must be a positive integer")
    return int(numeric)


@dataclass(frozen=True, slots=True, init=False)
class SandboxRlimits:
    """Safe rlimits for shell processes (CPU/AS/NPROC/NOFILE)."""

    cpu_seconds: int | None = None
    address_space_bytes: int | None = None
    max_processes: int | None = None
    open_files: int | None = None

    def __init__(
        self,
        cpu_seconds: int | float | None = None,
        address_space_bytes: int | float | None = None,
        max_processes: int | float | None = None,
        open_files: int | float | None = None,
        *,
        cpu: int | float | None = None,
        cpu_s: int | float | None = None,
        cpu_limit_s: int | float | None = None,
        as_: int | float | None = None,
        as_bytes: int | float | None = None,
        address_space: int | float | None = None,
        address_space_mb: int | float | None = None,
        as_mb: int | float | None = None,
        memory_mb: int | float | None = None,
        memory_limit_mb: int | float | None = None,
        memory_limit_bytes: int | float | None = None,
        as_limit: int | float | None = None,
        nproc: int | float | None = None,
        max_nproc: int | float | None = None,
        nproc_limit: int | float | None = None,
        nofile: int | float | None = None,
        max_open_files: int | float | None = None,
        nofile_limit: int | float | None = None,
    ) -> None:
        cpu_values = [
            value for value in (cpu_seconds, cpu, cpu_s, cpu_limit_s) if value is not None
        ]
        if len(cpu_values) > 1:
            raise ValueError("conflicting CPU rlimit values")
        as_values = [
            value
            for value in (
                address_space_bytes,
                as_,
                as_bytes,
                address_space,
                memory_limit_bytes,
                as_limit,
            )
            if value is not None
        ]
        if len(as_values) > 1:
            raise ValueError("conflicting address-space rlimit values")
        as_mb_values = [
            value for value in (address_space_mb, as_mb, memory_mb) if value is not None
        ]
        if len(as_mb_values) > 1:
            raise ValueError("conflicting address-space MB rlimit values")
        if as_values and as_mb_values:
            raise ValueError("pass address-space bytes or MB, not both")
        nproc_values = [value for value in (max_processes, nproc, max_nproc) if value is not None]
        if len(nproc_values) > 1:
            raise ValueError("conflicting NPROC rlimit values")
        nofile_values = [
            value for value in (open_files, nofile, max_open_files) if value is not None
        ]
        if len(nofile_values) > 1:
            raise ValueError("conflicting NOFILE rlimit values")
        cpu_value = _normalize_limit(cpu_values[0] if cpu_values else None, what="CPU")
        if as_values:
            as_value = _normalize_limit(as_values[0], what="AS")
        elif as_mb_values:
            mb = _normalize_limit(as_mb_values[0], what="AS")
            as_value = None if mb is None else mb * 1024 * 1024
        else:
            as_value = None
        object.__setattr__(self, "cpu_seconds", cpu_value)
        object.__setattr__(self, "address_space_bytes", as_value)
        object.__setattr__(
            self,
            "max_processes",
            _normalize_limit(nproc_values[0] if nproc_values else None, what="NPROC"),
        )
        object.__setattr__(
            self,
            "open_files",
            _normalize_limit(nofile_values[0] if nofile_values else None, what="NOFILE"),
        )

    @property
    def cpu(self) -> int | None:
        return self.cpu_seconds

    @property
    def cpu_s(self) -> int | None:
        return self.cpu_seconds

    @property
    def as_bytes(self) -> int | None:
        return self.address_space_bytes

    @property
    def address_space(self) -> int | None:
        return self.address_space_bytes

    @property
    def nproc(self) -> int | None:
        return self.max_processes

    @property
    def nofile(self) -> int | None:
        return self.open_files

    def is_empty(self) -> bool:
        return all(
            value is None
            for value in (
                self.cpu_seconds,
                self.address_space_bytes,
                self.max_processes,
                self.open_files,
            )
        )

    def prlimit_args(self) -> list[str]:
        args: list[str] = []
        if self.cpu_seconds is not None:
            args.append(f"--cpu={self.cpu_seconds}")
        if self.address_space_bytes is not None:
            args.append(f"--as={self.address_space_bytes}")
        if self.max_processes is not None:
            args.append(f"--nproc={self.max_processes}")
        if self.open_files is not None:
            args.append(f"--nofile={self.open_files}")
        return args

    def ulimit_commands(self) -> list[str]:
        commands: list[str] = []
        if self.cpu_seconds is not None:
            commands.append(f"ulimit -t {self.cpu_seconds}")
        if self.address_space_bytes is not None:
            commands.append(f"ulimit -v {self.address_space_bytes // 1024}")
        if self.max_processes is not None:
            commands.append(f"ulimit -u {self.max_processes}")
        if self.open_files is not None:
            commands.append(f"ulimit -n {self.open_files}")
        return commands

    @classmethod
    def coerce(
        cls,
        value: SandboxRlimits | Mapping[str, Any] | None,
        *,
        default: SandboxRlimits | None = None,
    ) -> SandboxRlimits:
        if value is None:
            return default if default is not None else cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError("rlimits must be SandboxRlimits or mapping")
        normalized: dict[str, Any] = {}
        aliases = {
            "cpu": "cpu_seconds",
            "cpu_s": "cpu_seconds",
            "cpu_seconds": "cpu_seconds",
            "cpu_limit_s": "cpu_seconds",
            "as": "as_bytes",
            "as_": "as_bytes",
            "as_bytes": "as_bytes",
            "address_space": "as_bytes",
            "address_space_bytes": "as_bytes",
            "address_space_mb": "address_space_mb",
            "as_mb": "address_space_mb",
            "memory_mb": "address_space_mb",
            "memory_limit_mb": "address_space_mb",
            "memory_limit_bytes": "as_bytes",
            "as_limit": "as_bytes",
            "nproc": "max_processes",
            "max_processes": "max_processes",
            "max_nproc": "max_processes",
            "nproc_limit": "max_processes",
            "nofile": "open_files",
            "open_files": "open_files",
            "max_open_files": "open_files",
            "nofile_limit": "open_files",
        }
        for key, raw in value.items():
            canonical = aliases.get(str(key).strip().lower())
            if canonical is None:
                raise ValueError(f"unknown rlimit setting {key!r}")
            if canonical in normalized and normalized[canonical] != raw:
                raise ValueError(f"conflicting rlimit setting {key!r}")
            normalized[canonical] = raw
        return cls(**normalized)

    def to_dict(self) -> dict[str, int | None]:
        return {
            "cpu_seconds": self.cpu_seconds,
            "address_space_bytes": self.address_space_bytes,
            "max_processes": self.max_processes,
            "open_files": self.open_files,
        }


DEFAULT_RLIMITS = SandboxRlimits(
    cpu_seconds=DEFAULT_RLIMIT_CPU_S,
    address_space_bytes=DEFAULT_RLIMIT_AS_BYTES,
    max_processes=DEFAULT_RLIMIT_NPROC,
    open_files=DEFAULT_RLIMIT_NOFILE,
)


def validate_sandbox_stdin(value: Any) -> str | None:
    """Validate optional UTF-8 stdin string and enforce the 1 MiB byte cap."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("stdin must be a UTF-8 string")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ValueError("stdin must be valid UTF-8") from error
    if len(encoded) > MAX_STDIN_BYTES:
        raise ValueError(f"stdin exceeds max size {MAX_STDIN_BYTES} bytes (got {len(encoded)})")
    return value


@dataclass(frozen=True, slots=True)
class SandboxCommand:
    """Параметры одного sandbox-запуска."""

    command: str
    cwd: Path
    root: Path
    env: Mapping[str, str]
    timeout_s: float
    max_output_bytes: int
    mode: SandboxMode | str | None = None
    rlimits: SandboxRlimits | Mapping[str, Any] | None = None
    stdin: str | None = None
    pty: bool = False
    pty_rows: int | None = None
    pty_cols: int | None = None
    pty_raw: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "stdin", validate_sandbox_stdin(self.stdin))
        if not isinstance(self.pty, bool):
            raise ValueError("sandbox pty must be a boolean")
        for name, value in (("pty_rows", self.pty_rows), ("pty_cols", self.pty_cols)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > 1000
            ):
                raise ValueError(f"sandbox {name} must be an integer between 1 and 1000")
        if not isinstance(self.pty_raw, bool):
            raise ValueError("sandbox pty_raw must be a boolean")
        if not self.pty and (
            self.pty_rows is not None or self.pty_cols is not None or self.pty_raw
        ):
            raise ValueError("sandbox pty_rows/pty_cols/pty_raw require pty=True")
        if self.mode is not None:
            object.__setattr__(self, "mode", coerce_sandbox_mode(self.mode))
        if self.rlimits is not None and not isinstance(self.rlimits, SandboxRlimits):
            object.__setattr__(
                self,
                "rlimits",
                SandboxRlimits.coerce(self.rlimits),
            )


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


class _SeccompUnavailableError(RuntimeError):
    pass


def _parse_seccomp_policy(value: bool | str | None) -> str:
    if value is False:
        return "off"
    if value is True or value is None:
        return "auto"
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"invalid seccomp policy {value!r}")
    normalized = value.strip().lower().replace("_", "-")
    if normalized in {"off", "disabled", "disable", "none", "false"}:
        return "off"
    if normalized in {"auto", "optional", "on", "true"}:
        return "auto"
    if normalized in {"required", "strict", "enforce", "fail-closed", "failclosed"}:
        return "required"
    raise ValueError(f"invalid seccomp policy {value!r}")


def _fd_accepts_kwarg(callable_obj: Callable[..., Any], name: str) -> bool:
    try:
        parameters = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False
    if name in parameters:
        return True
    return any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())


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


async def _feed_stdin(
    stream: asyncio.StreamWriter | None,
    data: bytes,
) -> None:
    if stream is None:
        return
    try:
        for offset in range(0, len(data), 65536):
            stream.write(data[offset : offset + 65536])
            await stream.drain()
    except (BrokenPipeError, ConnectionResetError, OSError):
        return
    finally:
        with contextlib.suppress(Exception):
            stream.close()
        with contextlib.suppress(Exception):
            await stream.wait_closed()


async def _feed_stdin_queue(
    stream: asyncio.StreamWriter | None,
    queue: asyncio.Queue[str | None],
    errors: list[BaseException] | None = None,
) -> None:
    if stream is None:
        return
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            try:
                validated = validate_sandbox_stdin(item)
            except Exception as error:  # noqa: BLE001 - fail closed to caller
                if errors is not None:
                    errors.append(error)
                break
            if validated is None:
                continue
            data = validated.encode("utf-8")
            for offset in range(0, len(data), 65536):
                stream.write(data[offset : offset + 65536])
                await stream.drain()
    except (BrokenPipeError, ConnectionResetError, OSError):
        pass
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 - preserve writer failure
        if errors is not None:
            errors.append(error)
    finally:
        with contextlib.suppress(Exception):
            stream.close()
        with contextlib.suppress(Exception):
            await stream.wait_closed()


async def _cancel_stdin_task(task: asyncio.Task[None] | None) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    with contextlib.suppress(Exception, asyncio.CancelledError):
        await task


def _start_stdin_task(
    proc: asyncio.subprocess.Process,
    data: bytes | None,
) -> asyncio.Task[None] | None:
    if data is None or proc.stdin is None:
        return None
    return asyncio.create_task(_feed_stdin(proc.stdin, data))


async def _finish_stdin_task(task: asyncio.Task[None] | None) -> None:
    if task is None:
        return
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
    except (TimeoutError, asyncio.CancelledError, Exception):
        task.cancel()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await task


async def _run_subprocess(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
    max_output_bytes: int,
    pass_fds: Sequence[int] = (),
    stdin: str | None = None,
) -> SandboxResult:
    validated_stdin = validate_sandbox_stdin(stdin)
    stdin_bytes = validated_stdin.encode("utf-8") if validated_stdin is not None else None
    spawn_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": dict(env),
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "start_new_session": True,
        "pass_fds": tuple(pass_fds),
    }
    if stdin_bytes is not None:
        spawn_kwargs["stdin"] = asyncio.subprocess.PIPE
    try:
        proc = await asyncio.create_subprocess_exec(*argv, **spawn_kwargs)
    except OSError as error:
        raise SandboxUnavailableError(f"sandbox process failed to start: {error}") from error

    stdout_task = asyncio.create_task(_read_stream(proc.stdout, max_output_bytes))
    stderr_task = asyncio.create_task(_read_stream(proc.stderr, max_output_bytes))
    stdin_task = _start_stdin_task(proc, stdin_bytes)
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
        await _finish_stdin_task(stdin_task)
    except asyncio.CancelledError:
        await _kill_process_group(proc)
        if proc.returncode is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)
        stdout_task.cancel()
        stderr_task.cancel()
        if stdin_task is not None:
            stdin_task.cancel()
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
    """Fail-closed bubblewrap backend (Linux) with optional Landlock write-only layer.

    Landlock mode is selected by ``landlock=`` ("auto"/True default, "off",
    "required").  When enabled, a helper Python script is bound read-only
    under /run and executed inside bwrap before the command: it restricts ONLY
    write/remove/make/truncate/refer filesystem access (read/exec remain
    unrestricted), allows such writes beneath the workspace root and /tmp, and
    denies writes everywhere else.  Auto mode degrades with a warning when
    python3/helper/Landlock/probe are unavailable; required fails closed; off
    disables the layer.  Danger-full-access bypasses bwrap/Landlock; seccomp,
    rlimits, stdin, modes and hardening flags are preserved.  Residual:
    Landlock is write-confinement only (reads/exec/network are governed by
    other layers), feature bits are masked to the kernel ABI, and bwrap mount
    restrictions (e.g. /tmp when workspace is under /tmp) can deny writes
    independently.
    """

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
        mode: SandboxMode | str = SandboxMode.WORKSPACE_WRITE,
        sandbox_mode: SandboxMode | str | None = None,
        allow_danger_full_access: bool = False,
        danger_full_access: bool | None = None,
        rlimits: SandboxRlimits | Mapping[str, Any] | None = None,
        ulimits: SandboxRlimits | Mapping[str, Any] | None = None,
        seccomp: bool | str = True,
        seccomp_policy: bool | str | None = None,
        seccomp_lib: Any | None = None,
        libseccomp: Any | None = None,
        seccomp_loader: Callable[[str], Any] | None = None,
        seccomp_required: bool = False,
        require_seccomp: bool = False,
        seccomp_deny: Sequence[str] | None = None,
        landlock: bool | str | None = None,
        landlock_helper: str | Path | None = None,
        landlock_python3: str | None = None,
        python3: str | None = None,
        landlock_checker: Callable[[], bool] | bool | None = None,
        landlock_required: bool = False,
        require_landlock: bool = False,
        script: str | None = None,
        pty_script: str | None = None,
        pty_helper: str | Path | None = None,
        pty_python3: str | None = None,
    ) -> None:
        if seccomp_lib is not None and libseccomp is not None:
            raise ValueError("pass seccomp_lib or libseccomp, not both")
        if sandbox_mode is not None:
            mode = sandbox_mode
        self._mode = coerce_sandbox_mode(mode)
        if danger_full_access is not None:
            if not isinstance(danger_full_access, bool):
                raise ValueError("danger_full_access must be bool")
            allow_danger_full_access = allow_danger_full_access or danger_full_access
        if not isinstance(allow_danger_full_access, bool):
            raise ValueError("allow_danger_full_access must be bool")
        self._allow_danger_full_access = allow_danger_full_access
        if rlimits is not None and ulimits is not None:
            raise ValueError("pass rlimits or ulimits, not both")
        selected_rlimits = rlimits if rlimits is not None else ulimits
        self._rlimits = SandboxRlimits.coerce(selected_rlimits, default=DEFAULT_RLIMITS)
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
        if seccomp_policy is not None:
            seccomp = seccomp_policy
        self._seccomp_mode = _parse_seccomp_policy(seccomp)
        if seccomp_required or require_seccomp:
            if self._seccomp_mode == "off" and seccomp is False:
                raise ValueError("seccomp required conflicts with seccomp=False")
            self._seccomp_mode = "required"
        if not isinstance(seccomp_required, bool) or not isinstance(require_seccomp, bool):
            raise ValueError("seccomp_required/require_seccomp must be bool")
        self._seccomp_required = self._seccomp_mode == "required"
        self._seccomp_lib_injected = seccomp_lib if seccomp_lib is not None else libseccomp
        self._seccomp_loader = seccomp_loader or ctypes.CDLL
        deny = DEFAULT_SECCOMP_DENY_SYSCALLS if seccomp_deny is None else tuple(seccomp_deny)
        for name in deny:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("seccomp_deny must contain non-empty syscall names")
        self._seccomp_deny = tuple(name.strip() for name in deny)
        self._seccomp_checked = False
        self._seccomp_available = False
        self._seccomp_enabled = False
        self._seccomp_degraded = False
        self._seccomp_warnings: tuple[str, ...] = ()
        self._seccomp_error: str | None = None
        self._seccomp_bindings: dict[str, Any] = {}
        self._seccomp_build_fds: list[int] = []
        if landlock_python3 is not None and python3 is not None and landlock_python3 != python3:
            raise ValueError("pass landlock_python3 or python3, not conflicting both")
        if not isinstance(landlock_required, bool) or not isinstance(require_landlock, bool):
            raise ValueError("landlock_required/require_landlock must be bool")
        landlock_explicit = landlock is not None or landlock_required or require_landlock
        mode_value = _parse_landlock_policy(landlock)
        if (landlock_required or require_landlock) and mode_value == "off":
            raise ValueError("landlock required conflicts with landlock=off")
        if landlock_required or require_landlock:
            mode_value = "required"
        self._landlock_mode = mode_value
        self._landlock_explicit = landlock_explicit
        self._landlock_helper_path = (
            Path(landlock_helper) if landlock_helper is not None else LANDLOCK_HELPER_PATH
        )
        self._landlock_python3_override = landlock_python3 or python3
        self._landlock_checker = landlock_checker
        self._landlock_checked = False
        self._landlock_available = False
        self._landlock_enabled = False
        self._landlock_degraded = False
        self._landlock_warnings: tuple[str, ...] = ()
        self._landlock_error: str | None = None
        self._landlock_abi_version: int | None = None
        self._landlock_python3_path: str | None = None
        self._landlock_allowed_write_paths: tuple[str, ...] = ()
        self._landlock_allowed_write_files: tuple[str, ...] = ()
        if script is not None and pty_script is not None and script != pty_script:
            raise ValueError("pass script or pty_script, not conflicting both")
        self._pty_script_override = script or pty_script
        self._pty_helper_path = Path(pty_helper) if pty_helper is not None else PTY_HELPER_PATH
        self._pty_python3_override = pty_python3
        self._pty_checked = False
        self._pty_available = False
        self._pty_script_path: str | None = None
        self._pty_python3_path: str | None = None
        self._pty_helper_available = False
        self._pty_script_available = False
        self._pty_backend = "none"
        self._pty_degraded = False
        self._pty_warnings: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return "bwrap"

    @property
    def mode(self) -> SandboxMode:
        return self._mode

    @property
    def sandbox_mode(self) -> SandboxMode:
        return self._mode

    @property
    def allow_danger_full_access(self) -> bool:
        return self._allow_danger_full_access

    @property
    def rlimits(self) -> SandboxRlimits:
        return self._rlimits

    @property
    def seccomp_mode(self) -> str:
        return self._seccomp_mode

    @property
    def seccomp_enabled(self) -> bool:
        if self._seccomp_mode == "off":
            return False
        if not self._seccomp_checked:
            with contextlib.suppress(Exception):
                self._prepare_seccomp_policy()
        return self._seccomp_enabled

    @property
    def seccomp(self) -> bool:
        return self.seccomp_enabled

    @property
    def seccomp_degraded(self) -> bool:
        return self._seccomp_degraded

    @property
    def seccomp_warnings(self) -> tuple[str, ...]:
        return self._seccomp_warnings

    @property
    def seccomp_denied_syscalls(self) -> tuple[str, ...]:
        return self._seccomp_deny

    @property
    def seccomp_metadata(self) -> dict[str, Any]:
        if self._seccomp_mode != "off" and not self._seccomp_checked:
            with contextlib.suppress(Exception):
                self._prepare_seccomp_policy()
        return {
            "mode": self._seccomp_mode,
            "available": self._seccomp_available,
            "enabled": self._seccomp_enabled,
            "degraded": self._seccomp_degraded,
            "warnings": list(self._seccomp_warnings),
            "denied_syscalls": list(self._seccomp_deny),
        }

    @property
    def landlock_mode(self) -> str:
        return self._landlock_mode

    @property
    def landlock_enabled(self) -> bool:
        if self._landlock_mode == "off":
            return False
        if not self._landlock_checked:
            with contextlib.suppress(Exception):
                self._prepare_landlock_policy()
        return self._landlock_enabled

    @property
    def landlock(self) -> bool:
        return self.landlock_enabled

    @property
    def landlock_available(self) -> bool:
        if self._landlock_mode != "off" and not self._landlock_checked:
            with contextlib.suppress(Exception):
                self._prepare_landlock_policy()
        return self._landlock_available

    @property
    def landlock_degraded(self) -> bool:
        return self._landlock_degraded

    @property
    def landlock_error(self) -> str | None:
        return self._landlock_error

    @property
    def landlock_warnings(self) -> tuple[str, ...]:
        return self._landlock_warnings

    @property
    def landlock_abi_version(self) -> int | None:
        return self._landlock_abi_version

    @property
    def landlock_python3_path(self) -> str | None:
        return self._landlock_python3_path

    @property
    def landlock_helper_path(self) -> Path:
        return self._landlock_helper_path

    @property
    def landlock_metadata(self) -> dict[str, Any]:
        if self._landlock_mode != "off" and not self._landlock_checked:
            with contextlib.suppress(Exception):
                self._prepare_landlock_policy()
        return {
            "mode": self._landlock_mode,
            "available": self._landlock_available,
            "enabled": self._landlock_enabled,
            "degraded": self._landlock_degraded,
            "warnings": list(self._landlock_warnings),
            "error": self._landlock_error,
            "abi_version": self._landlock_abi_version,
            "python3": self._landlock_python3_path,
            "helper": str(self._landlock_helper_path),
            "helper_inside": LANDLOCK_HELPER_INSIDE_PATH,
            "allowed_write_paths": list(self._landlock_allowed_write_paths),
            "allowed_write_files": list(self._landlock_allowed_write_files),
            "handled_access_fs": LANDLOCK_WRITE_ONLY_ACCESS_FS,
            "syscalls": list(LANDLOCK_SYSCALL_NUMBERS),
        }

    @property
    def pty_available(self) -> bool:
        if not self._pty_checked:
            with contextlib.suppress(Exception):
                self._prepare_pty_policy()
        return self._pty_available

    @property
    def pty_backend(self) -> str:
        if not self._pty_checked:
            with contextlib.suppress(Exception):
                self._prepare_pty_policy()
        return self._pty_backend

    @property
    def pty_script_path(self) -> str | None:
        return self._pty_script_path

    @property
    def pty_helper_path(self) -> Path:
        return self._pty_helper_path

    @property
    def pty_python3_path(self) -> str | None:
        return self._pty_python3_path

    @property
    def pty_helper_available(self) -> bool:
        if not self._pty_checked:
            with contextlib.suppress(Exception):
                self._prepare_pty_policy()
        return self._pty_helper_available

    @property
    def pty_script_available(self) -> bool:
        if not self._pty_checked:
            with contextlib.suppress(Exception):
                self._prepare_pty_policy()
        return self._pty_script_available

    @property
    def pty_degraded(self) -> bool:
        return self._pty_degraded

    @property
    def pty_warnings(self) -> tuple[str, ...]:
        return self._pty_warnings

    @property
    def pty_metadata(self) -> dict[str, Any]:
        if not self._pty_checked:
            with contextlib.suppress(Exception):
                self._prepare_pty_policy()
        return {
            "backend": self._pty_backend,
            "available": self._pty_available,
            "enabled": self._pty_available,
            "degraded": self._pty_degraded,
            "fallback": self._pty_backend == "script",
            "warnings": list(self._pty_warnings),
            "script": self._pty_script_path,
            "script_available": self._pty_script_available,
            "helper_available": self._pty_helper_available,
            "helper": str(self._pty_helper_path),
            "helper_inside": PTY_HELPER_INSIDE_PATH,
            "python3": self._pty_python3_path,
            "wrapper": (
                "pty_helper control-fd"
                if self._pty_backend == "helper"
                else "script -qefc <command> /dev/null"
                if self._pty_backend == "script"
                else None
            ),
        }

    @property
    def hardening_metadata(self) -> dict[str, Any]:
        return {
            "cap_drop": self._selected_hardening.cap_drop,
            "user_ns": self._selected_hardening.user_ns,
            "warnings": list(self.hardening_warnings),
            "seccomp": dict(self.seccomp_metadata),
            "landlock": dict(self.landlock_metadata),
            "landlock_warnings": list(self._landlock_warnings),
            "pty": dict(self.pty_metadata),
        }

    def _add_seccomp_warning(self, message: str) -> None:
        if message not in self._seccomp_warnings:
            self._seccomp_warnings = (*self._seccomp_warnings, message)
        if message not in self._hardening_warnings:
            self._hardening_warnings = (*self._hardening_warnings, message)

    def _configure_seccomp_symbol(
        self,
        lib: Any,
        name: str,
        argtypes: list[Any] | None,
        restype: Any,
    ) -> Any:
        try:
            fn = getattr(lib, name)
        except AttributeError:
            raise _SeccompUnavailableError(f"libseccomp missing symbol {name}") from None
        if not callable(fn):
            raise _SeccompUnavailableError(f"libseccomp symbol {name} is not callable")
        if argtypes is not None:
            with contextlib.suppress(AttributeError, TypeError):
                fn.argtypes = argtypes
                fn.restype = restype
        return fn

    def _load_seccomp_lib(self) -> None:
        if self._seccomp_bindings:
            return
        injected = self._seccomp_lib_injected
        if injected is False:
            raise _SeccompUnavailableError("libseccomp unavailable")
        lib = injected
        if lib is None:
            errors: list[str] = []
            for name in ("libseccomp.so.2", "libseccomp.so"):
                try:
                    lib = self._seccomp_loader(name)
                    break
                except OSError as error:
                    errors.append(f"{name}: {error}")
            if lib is None:
                raise _SeccompUnavailableError("libseccomp is unavailable: " + "; ".join(errors))
        disp = ctypes.c_void_p
        uint = ctypes.c_uint
        int_type = ctypes.c_int
        specs: dict[str, tuple[list[Any] | None, Any]] = {
            "seccomp_init": ([uint], disp),
            "seccomp_rule_add": ([disp, uint, int_type, uint], int_type),
            "seccomp_syscall_resolve_name": ([ctypes.c_char_p], int_type),
            "seccomp_export_bpf": ([disp, int_type], int_type),
            "seccomp_release": ([disp], None),
        }
        bindings: dict[str, Any] = {}
        for name, (argtypes, restype) in specs.items():
            bindings[name] = self._configure_seccomp_symbol(lib, name, argtypes, restype)
        self._seccomp_bindings = bindings

    def _prepare_seccomp_policy(self) -> bool:
        if self._seccomp_mode == "off":
            self._seccomp_enabled = False
            self._seccomp_degraded = False
            return False
        if self._seccomp_checked:
            if self._seccomp_available:
                self._seccomp_enabled = True
                return True
            if self._seccomp_required:
                raise SandboxUnavailableError(
                    f"seccomp required but unavailable: "
                    f"{self._seccomp_error or 'libseccomp is unavailable'}"
                )
            return False
        self._seccomp_checked = True
        try:
            self._load_seccomp_lib()
        except Exception as error:  # noqa: BLE001 - fallback metadata
            self._seccomp_available = False
            self._seccomp_enabled = False
            self._seccomp_degraded = True
            self._seccomp_error = str(error)
            warning = f"hardening fallback: seccomp unavailable ({error})"
            self._add_seccomp_warning(warning)
            if self._seccomp_required:
                raise SandboxUnavailableError(
                    f"seccomp required but unavailable: {error}"
                ) from error
            return False
        self._seccomp_available = True
        self._seccomp_enabled = True
        self._seccomp_degraded = False
        return True

    def _create_export_fd(self) -> int:
        if hasattr(os, "memfd_create"):
            fd = os.memfd_create("hellen-seccomp", 0)
        else:
            import tempfile

            with tempfile.TemporaryFile() as tmp:
                fd = os.dup(tmp.fileno())
        os.set_inheritable(fd, True)
        return fd

    def _new_seccomp_fd(self) -> int | None:
        if not self._prepare_seccomp_policy():
            return None
        fd: int | None = None
        ctx: Any | None = None
        try:
            fd = self._create_export_fd()
            init = self._seccomp_bindings["seccomp_init"]
            rule_add = self._seccomp_bindings["seccomp_rule_add"]
            resolve = self._seccomp_bindings["seccomp_syscall_resolve_name"]
            export_bpf = self._seccomp_bindings["seccomp_export_bpf"]
            ctx = init(SCMP_ACT_ALLOW)
            if not ctx:
                raise _SeccompUnavailableError("seccomp_init returned NULL")
            for name in self._seccomp_deny:
                try:
                    number = int(resolve(name.encode("utf-8")))
                except Exception as error:  # noqa: BLE001
                    raise _SeccompUnavailableError(
                        f"seccomp syscall resolve failed for {name!r}: {error}"
                    ) from error
                if number < 0:
                    continue
                try:
                    result = int(rule_add(ctx, SCMP_ACT_ERRNO_EPERM, number, 0))
                except Exception as error:  # noqa: BLE001
                    raise _SeccompUnavailableError(
                        f"seccomp rule add failed for {name!r}: {error}"
                    ) from error
                if result != 0:
                    raise _SeccompUnavailableError(
                        f"seccomp rule add failed for {name!r}: code {result}"
                    )
            try:
                export_result = int(export_bpf(ctx, fd))
            except Exception as error:  # noqa: BLE001
                raise _SeccompUnavailableError(f"seccomp_export_bpf failed: {error}") from error
            if export_result != 0:
                raise _SeccompUnavailableError(f"seccomp_export_bpf failed: code {export_result}")
            os.lseek(fd, 0, os.SEEK_SET)
            return fd
        except Exception as error:  # noqa: BLE001
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
            self._seccomp_enabled = False
            self._seccomp_degraded = True
            self._seccomp_error = str(error)
            self._add_seccomp_warning(f"hardening fallback: seccomp failed ({error})")
            if self._seccomp_required:
                raise SandboxUnavailableError(f"seccomp required but failed: {error}") from error
            return None
        finally:
            if ctx is not None:
                with contextlib.suppress(Exception):
                    self._seccomp_bindings["seccomp_release"](ctx)

    def _release_build_seccomp_fds(self) -> None:
        for fd in self._seccomp_build_fds:
            with contextlib.suppress(OSError):
                os.close(fd)
        self._seccomp_build_fds.clear()

    def close(self) -> None:
        self._release_build_seccomp_fds()

    aclose = close
    shutdown = close

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self._release_build_seccomp_fds()

    def _add_landlock_warning(self, message: str) -> None:
        if message not in self._landlock_warnings:
            self._landlock_warnings = (*self._landlock_warnings, message)

    def _resolve_landlock_python3(self) -> str | None:
        candidate = self._landlock_python3_override or self._which_path("python3")
        if candidate is None:
            return None
        path = Path(candidate).expanduser()
        try:
            absolute = path.resolve(strict=False)
        except OSError:
            absolute = path.absolute()
        masked = False
        if self._hide_home:
            for hidden in (Path("/home"), Path("/root")):
                if absolute == hidden or hidden in absolute.parents:
                    masked = True
                    break
        if masked:
            for fallback in ("/usr/bin/python3", "/usr/local/bin/python3", "/bin/python3"):
                fallback_path = Path(fallback)
                if fallback_path.is_file() and os.access(fallback_path, os.X_OK):
                    return fallback
            return None
        if not absolute.is_file() or not os.access(absolute, os.X_OK):
            return None
        return str(path)

    def _prepare_landlock_policy(self) -> bool:
        if self._landlock_mode == "off":
            self._landlock_available = False
            self._landlock_enabled = False
            self._landlock_degraded = False
            self._landlock_checked = True
            return False
        if self._landlock_checked:
            if self._landlock_enabled:
                return True
            if self._landlock_mode == "required":
                raise SandboxUnavailableError(
                    f"landlock required but unavailable: "
                    f"{self._landlock_error or 'landlock is unavailable'}"
                )
            return False
        self._landlock_checked = True
        try:
            python3 = self._resolve_landlock_python3()
            if python3 is None:
                raise _LandlockUnavailableError("python3 is unavailable")
            if not self._landlock_helper_path.is_file():
                raise _LandlockUnavailableError(
                    f"landlock helper script not found: {self._landlock_helper_path}"
                )
            abi_version: int | None = None
            checker = self._landlock_checker
            if checker is not None:
                ok = bool(checker() if callable(checker) else checker)
                if not ok:
                    raise _LandlockUnavailableError("landlock checker returned false")
            else:
                try:
                    completed = subprocess.run(  # noqa: S603 - internal helper probe
                        [python3, str(self._landlock_helper_path), "--check"],
                        capture_output=True,
                        timeout=2.0,
                        check=False,
                        start_new_session=True,
                        env=minimal_sandbox_env(),
                    )
                except (OSError, subprocess.TimeoutExpired) as error:
                    raise _LandlockUnavailableError(
                        f"landlock helper probe failed: {error}"
                    ) from error
                if completed.returncode != 0:
                    detail = (
                        completed.stderr.decode("utf-8", "replace").strip()
                        or completed.stdout.decode("utf-8", "replace").strip()
                    )
                    raise _LandlockUnavailableError(
                        "landlock helper probe failed" + (f": {detail[-200:]}" if detail else "")
                    )
                match = re.search(
                    r"landlock-abi=(\d+)",
                    completed.stdout.decode("utf-8", "replace"),
                )
                if match is not None:
                    abi_version = int(match.group(1))
            self._landlock_python3_path = python3
            self._landlock_abi_version = abi_version
            self._landlock_available = True
            self._landlock_enabled = True
            self._landlock_degraded = False
            self._landlock_error = None
            return True
        except Exception as error:  # noqa: BLE001 - fallback metadata
            self._landlock_available = False
            self._landlock_enabled = False
            self._landlock_degraded = True
            self._landlock_error = str(error)
            self._add_landlock_warning(f"hardening fallback: landlock unavailable ({error})")
            if self._landlock_mode == "required":
                raise SandboxUnavailableError(
                    f"landlock required but unavailable: {error}"
                ) from error
            return False

    def _degrade_landlock(self, error: str) -> None:
        self._landlock_enabled = False
        self._landlock_degraded = True
        self._landlock_error = error
        self._add_landlock_warning(f"hardening fallback: landlock probe failed ({error})")
        if self._landlock_mode == "required":
            raise SandboxUnavailableError(f"landlock required but failed inside probe: {error}")

    def _add_pty_warning(self, message: str) -> None:
        if message not in self._pty_warnings:
            self._pty_warnings = (*self._pty_warnings, message)

    def _resolve_pty_python3(self) -> str | None:
        candidate = self._pty_python3_override or self._which_path("python3")
        if candidate is None:
            return None
        path = Path(candidate).expanduser()
        try:
            absolute = path.resolve(strict=False)
        except OSError:
            absolute = path.absolute()
        masked = False
        if self._hide_home:
            for hidden in (Path("/home"), Path("/root")):
                if absolute == hidden or hidden in absolute.parents:
                    masked = True
                    break
        if masked:
            for fallback in ("/usr/bin/python3", "/usr/local/bin/python3", "/bin/python3"):
                fallback_path = Path(fallback)
                if fallback_path.is_file() and os.access(fallback_path, os.X_OK):
                    return fallback
            return None
        if not absolute.is_file() or not os.access(absolute, os.X_OK):
            return None
        return str(path)

    def _prepare_pty_policy(self) -> bool:
        """Resolve PTY backend: helper preferred, script fallback, else degrade."""
        if self._pty_checked:
            return self._pty_available
        self._pty_checked = True
        python3 = self._resolve_pty_python3()
        helper_ok = False
        if python3 is not None:
            try:
                helper_ok = self._pty_helper_path.is_file()
            except OSError:
                helper_ok = False
        script_candidate: str | None
        if self._pty_script_override is not None:
            script_candidate = self._pty_script_override
        else:
            script_candidate = self._which_path("script")
        script_path: str | None = None
        if script_candidate is not None:
            path = Path(script_candidate)
            try:
                if path.is_file() and os.access(path, os.X_OK):
                    script_path = str(path)
            except OSError:
                script_path = None
        self._pty_python3_path = python3
        self._pty_helper_available = helper_ok
        self._pty_script_available = script_path is not None
        self._pty_script_path = script_path
        if helper_ok:
            self._pty_backend = "helper"
            self._pty_available = True
            self._pty_degraded = False
            return True
        if script_path is not None:
            self._pty_backend = "script"
            self._pty_available = True
            self._pty_degraded = False
            self._add_pty_warning(
                "pty fallback: pty helper/python3 unavailable; using util-linux script"
            )
            return True
        self._pty_backend = "none"
        self._pty_available = False
        self._pty_degraded = True
        self._add_pty_warning(
            "pty fallback: neither pty helper/python3 nor util-linux script is "
            "available; running without PTY"
        )
        return False

    def _pty_helper_command(
        self,
        command_argv: Sequence[str],
        request: SandboxCommand,
        control_fd: int | None,
        *,
        inside_bwrap: bool,
    ) -> list[str]:
        python3 = self._pty_python3_path
        if python3 is None:
            raise SandboxUnavailableError("pty helper python3 path is unavailable")
        helper_path = PTY_HELPER_INSIDE_PATH if inside_bwrap else str(self._pty_helper_path)
        result = [python3, helper_path]
        if control_fd is not None:
            result.extend(["--control-fd", str(control_fd)])
        if request.pty_rows is not None:
            result.extend(["--rows", str(request.pty_rows)])
        if request.pty_cols is not None:
            result.extend(["--cols", str(request.pty_cols)])
        if request.pty_raw:
            result.append("--raw")
        result.append("--")
        result.extend(command_argv)
        return result

    def _pty_command(
        self,
        command_argv: Sequence[str],
        *,
        rows: int | None = None,
        cols: int | None = None,
        raw: bool = False,
    ) -> list[str]:
        script = self._pty_script_path or self._which_path("script") or "script"
        base_inner = shlex.join(list(command_argv))
        setup: list[str] = []
        if rows is not None or cols is not None:
            stty_args = ["stty"]
            if rows is not None:
                stty_args.extend(["rows", str(rows)])
            if cols is not None:
                stty_args.extend(["cols", str(cols)])
            setup.append(shlex.join(stty_args))
        if raw:
            setup.append(shlex.join(["stty", "raw", "-echo"]))
        inner = " && ".join(setup) + " && exec " + base_inner if setup else base_inner
        return [script, "-qefc", inner, "/dev/null"]

    def _effective_mode(self, request: SandboxCommand) -> SandboxMode:
        if request.mode is None:
            return self._mode
        return coerce_sandbox_mode(request.mode)

    def _effective_rlimits(self, request: SandboxCommand) -> SandboxRlimits:
        if request.rlimits is None:
            return self._rlimits
        return SandboxRlimits.coerce(request.rlimits)

    def _require_danger_allowed(self, mode: SandboxMode) -> None:
        if mode is SandboxMode.DANGER_FULL_ACCESS and not self._allow_danger_full_access:
            raise SandboxDangerFullAccessError(
                "danger-full-access requires explicit opt-in "
                "(allow_danger_full_access=True); refusal is fail-closed"
            )

    def _rlimit_prefix(self, rlimits: SandboxRlimits) -> list[str]:
        if rlimits.is_empty():
            return []
        prlimit = self._which_path("prlimit") or "prlimit"
        return [prlimit, *rlimits.prlimit_args()]

    def _which_path(self, name: str) -> str | None:
        which = self._which or shutil.which
        return which(name)

    def available(self) -> bool:
        if self._mode is SandboxMode.DANGER_FULL_ACCESS and self._allow_danger_full_access:
            return True
        return self._which_path(self._executable) is not None

    @property
    def hardening_warnings(self) -> tuple[str, ...]:
        warnings = list(self._hardening_warnings)
        if self._landlock_explicit:
            for warning in self._landlock_warnings:
                if warning not in warnings:
                    warnings.append(warning)
        for warning in self._pty_warnings:
            if warning not in warnings:
                warnings.append(warning)
        return tuple(warnings)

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
        mode: SandboxMode | None = None,
        seccomp_fd: int | None = None,
    ) -> list[str]:
        effective_mode = self._mode if mode is None else mode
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
        if effective_mode is SandboxMode.READ_ONLY or not self._allow_network:
            argv.append("--unshare-net")
        if self._hide_home:
            argv.extend(["--tmpfs", "/home", "--tmpfs", "/root"])
        landlock_active = self._landlock_enabled and self._landlock_python3_path is not None
        if landlock_active:
            argv.extend(
                [
                    "--tmpfs",
                    "/run",
                    "--ro-bind",
                    str(self._landlock_helper_path),
                    LANDLOCK_HELPER_INSIDE_PATH,
                ]
            )
        if seccomp_fd is not None:
            argv.extend(["--seccomp", str(seccomp_fd)])
        if landlock_active:
            argv.extend(
                [
                    "--",
                    self._landlock_python3_path or "python3",
                    LANDLOCK_HELPER_INSIDE_PATH,
                    "--probe",
                    "--",
                    "/bin/true",
                ]
            )
        else:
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
        seccomp_fd: int | None = None
        try:
            seccomp_fd = self._new_seccomp_fd()
        except SandboxUnavailableError as error:
            return False, str(error)
        try:
            argv = self._probe_command_for(path, hardening, seccomp_fd=seccomp_fd)
            if self._probe_runner is not None:
                kwargs: dict[str, Any] = {
                    "cwd": Path("/"),
                    "env": minimal_sandbox_env(),
                    "timeout_s": self._probe_timeout_s,
                    "max_output_bytes": 4096,
                }
                if seccomp_fd is not None and _fd_accepts_kwarg(self._probe_runner, "pass_fds"):
                    kwargs["pass_fds"] = (seccomp_fd,)
                try:
                    raw = self._probe_runner(argv, **kwargs)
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
                    pass_fds=(seccomp_fd,) if seccomp_fd is not None else (),
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                return False, f"sandbox probe failed: {error}"
            if completed.returncode != 0:
                stderr = completed.stderr.decode("utf-8", "replace").strip()
                return False, f"sandbox probe exited {completed.returncode}" + (
                    f": {stderr[-300:]}" if stderr else ""
                )
            return True, None
        finally:
            if seccomp_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(seccomp_fd)

    def probe(self) -> bool:
        """Fail-closed readiness probe with hardening flag fallback."""
        self.last_probe_error = None
        self._hardening_warnings = ()
        if self._mode is SandboxMode.DANGER_FULL_ACCESS:
            if not self._allow_danger_full_access:
                self.last_probe_error = (
                    "danger-full-access requires explicit opt-in (allow_danger_full_access=True)"
                )
                return False
            # Explicit danger-full-access runs outside bwrap; no sandbox probe is needed.
            self._selected_hardening = _DEFAULT_HARDENING
            if self._ready_override is not None and not self._ready_override:
                self.last_probe_error = "sandbox probe override is false"
                return False
            return True
        try:
            self._prepare_landlock_policy()
        except Exception as landlock_error:  # noqa: BLE001 - required landlock fails closed
            self.last_probe_error = str(landlock_error)
            return False
        try:
            self._prepare_seccomp_policy()
        except Exception as seccomp_error:  # noqa: BLE001 - required seccomp fails closed
            self.last_probe_error = str(seccomp_error)
            return False
        if self._seccomp_enabled and (
            self._ready_override is not None
            or (self._probe_runner is None and self._runner is not None)
        ):
            # Transport doubles/ready overrides skip the real probe; validate
            # seccomp export explicitly so required failures stay fail-closed.
            try:
                check_fd = self._new_seccomp_fd()
            except SandboxUnavailableError as seccomp_error:
                self.last_probe_error = str(seccomp_error)
                return False
            if check_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(check_fd)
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

        def run_candidates() -> tuple[bool, list[str]]:
            failures: list[str] = []
            for hardening in candidates:
                ok, error = self._probe_variant_once(path, hardening)
                if ok:
                    self._selected_hardening = hardening
                    self._hardening_warnings = (
                        *self._harness_warnings(hardening),
                        *self._seccomp_warnings,
                    )
                    return True, failures
                label = (
                    f"cap-drop={'on' if hardening.cap_drop else 'off'},userns={hardening.user_ns}"
                )
                failures.append(f"{label}: {error or 'probe failed'}")
            return False, failures

        ok, failures = run_candidates()
        if not ok and self._landlock_enabled:
            try:
                self._degrade_landlock("landlock helper probe failed inside bwrap")
            except SandboxUnavailableError as error:
                self.last_probe_error = str(error)
                return False
            if self._landlock_mode == "auto":
                ok, failures = run_candidates()
        if not ok:
            detail = " | ".join(failures[-3:])
            if self._landlock_enabled and self._landlock_mode == "required":
                self.last_probe_error = f"landlock required probe failed: {detail}"
            else:
                self.last_probe_error = (
                    "sandbox probe failed for hardening variants "
                    f"({', '.join(_HARDENING_FLAG_NAMES)}): {detail}"
                )
            return False
        return True

    is_ready = probe

    def _bash_path(self) -> str:
        if self._bash is not None:
            return self._bash
        return self._which_path("bash") or "/bin/bash"

    def build_command(
        self,
        request: SandboxCommand,
        *,
        control_fd: int | None = None,
    ) -> list[str]:
        mode = self._effective_mode(request)
        self._require_danger_allowed(mode)
        if mode is SandboxMode.DANGER_FULL_ACCESS:
            return self._build_command_with_fd(request, None, control_fd=control_fd)
        self._prepare_landlock_policy()
        seccomp_fd = self._new_seccomp_fd()
        if seccomp_fd is not None:
            self._seccomp_build_fds.append(seccomp_fd)
        try:
            return self._build_command_with_fd(request, seccomp_fd, control_fd=control_fd)
        except Exception:
            if seccomp_fd is not None:
                with contextlib.suppress(ValueError):
                    self._seccomp_build_fds.remove(seccomp_fd)
                with contextlib.suppress(OSError):
                    os.close(seccomp_fd)
            raise

    def _build_command_with_fd(
        self,
        request: SandboxCommand,
        seccomp_fd: int | None,
        *,
        control_fd: int | None = None,
    ) -> list[str]:
        mode = self._effective_mode(request)
        self._require_danger_allowed(mode)
        root = Path(request.root).expanduser().resolve()
        cwd = Path(request.cwd).expanduser().resolve()
        if cwd != root and root not in cwd.parents:
            raise ValueError(f"sandbox cwd {cwd} escapes root {root}")
        bash = self._bash_path()
        rlimit_prefix = self._rlimit_prefix(self._effective_rlimits(request))
        pty_active = False
        if request.pty:
            pty_active = self._prepare_pty_policy()
        pty_backend = self._pty_backend if pty_active else "none"
        if mode is SandboxMode.DANGER_FULL_ACCESS:
            # Explicitly approved danger-full-access bypasses bwrap restrictions.
            danger_command = [
                bash,
                "--noprofile",
                "--norc",
                "-c",
                request.command,
            ]
            if pty_active:
                if pty_backend == "helper":
                    danger_command = self._pty_helper_command(
                        danger_command,
                        request,
                        control_fd,
                        inside_bwrap=False,
                    )
                elif pty_backend == "script":
                    danger_command = self._pty_command(
                        danger_command,
                        rows=request.pty_rows,
                        cols=request.pty_cols,
                        raw=request.pty_raw,
                    )
            return [
                *rlimit_prefix,
                *danger_command,
            ]
        self._prepare_landlock_policy()
        bwrap = self._which_path(self._executable)
        if bwrap is None:
            raise SandboxUnavailableError(f"sandbox executable {self._executable!r} not found")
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
        if mode is SandboxMode.READ_ONLY or not self._allow_network:
            argv.append("--unshare-net")
        if self._hide_home:
            # Hide home/root contents first; workspace root is re-bound below
            # (also safe when workspace itself lives under /home or /root).
            argv.extend(["--tmpfs", "/home", "--tmpfs", "/root"])
        root_is_under_tmp = root == Path("/tmp") or Path("/tmp") in root.parents
        if self._tmpfs_tmp and not root_is_under_tmp:
            argv.extend(["--tmpfs", "/tmp"])
        if mode is SandboxMode.READ_ONLY:
            argv.extend(["--ro-bind", str(root), str(root)])
        else:
            argv.extend(["--bind", str(root), str(root)])
        argv.extend(["--chdir", str(cwd)])
        landlock_active = self._landlock_enabled and self._landlock_python3_path is not None
        if landlock_active:
            allowed_write_paths = [str(root)]
            if str(Path("/tmp")) not in allowed_write_paths:
                allowed_write_paths.append("/tmp")
            self._landlock_allowed_write_paths = tuple(allowed_write_paths)
        pty_helper_active = pty_active and pty_backend == "helper"
        if landlock_active or pty_helper_active:
            argv.extend(["--tmpfs", "/run"])
            if landlock_active:
                argv.extend(
                    [
                        "--ro-bind",
                        str(self._landlock_helper_path),
                        LANDLOCK_HELPER_INSIDE_PATH,
                    ]
                )
            if pty_helper_active:
                argv.extend(
                    [
                        "--ro-bind",
                        str(self._pty_helper_path),
                        PTY_HELPER_INSIDE_PATH,
                    ]
                )
        if seccomp_fd is not None:
            argv.extend(["--seccomp", str(seccomp_fd)])
        command_argv = [
            bash,
            "--noprofile",
            "--norc",
            "-c",
            request.command,
        ]
        if pty_active:
            if pty_backend == "helper":
                command_argv = self._pty_helper_command(
                    command_argv,
                    request,
                    control_fd,
                    inside_bwrap=True,
                )
            elif pty_backend == "script":
                command_argv = self._pty_command(
                    command_argv,
                    rows=request.pty_rows,
                    cols=request.pty_cols,
                    raw=request.pty_raw,
                )
        if landlock_active:
            python3 = self._landlock_python3_path
            if python3 is None:
                raise SandboxUnavailableError("landlock python3 path is unavailable")
            wrapped: list[str] = [
                *rlimit_prefix,
                python3,
                LANDLOCK_HELPER_INSIDE_PATH,
            ]
            for path in self._landlock_allowed_write_paths:
                wrapped.extend(["--write-path", path])
            if pty_active:
                self._landlock_allowed_write_files = (
                    "/dev/null",
                    "/dev/pts",
                    "/dev/ptmx",
                )
                wrapped.extend(
                    [
                        "--write-file",
                        "/dev/null",
                        "--write-file",
                        "/dev/pts",
                        "--write-file",
                        "/dev/ptmx",
                    ]
                )
            else:
                self._landlock_allowed_write_files = ()
            wrapped.extend(["--", *command_argv])
            argv.extend(["--", *wrapped])
        else:
            self._landlock_allowed_write_files = ()
            argv.extend(["--", *rlimit_prefix, *command_argv])
        return argv

    @property
    def supports_job_streaming(self) -> bool:
        return self._runner is None

    async def run_stream(
        self,
        request: SandboxCommand,
        *,
        on_output: Callable[[str, str], None],
        stdin_queue: asyncio.Queue[str | None] | None = None,
        control_fd: int | None = None,
    ) -> SandboxResult:
        """Spawn process group and stream output chunks to on_output(stream, text).

        ``stdin_queue`` keeps stdin open across multiple chunks until ``None``
        (EOF), process exit, timeout or cancellation.  Without ``stdin_queue``
        the one-shot ``request.stdin`` behavior is unchanged.
        """
        if self._runner is not None:
            if request.stdin is not None or stdin_queue is not None:
                raise SandboxUnavailableError(
                    "custom sandbox runner does not support streaming with stdin"
                )
            raise SandboxUnavailableError("custom sandbox runner does not support streaming")
        if stdin_queue is not None and request.stdin is not None:
            raise ValueError("pass request.stdin or stdin_queue, not both")
        if control_fd is not None:
            if isinstance(control_fd, bool) or not isinstance(control_fd, int) or control_fd < 0:
                raise ValueError("PTY control_fd must be a non-negative integer")
            if not request.pty:
                raise ValueError("PTY control_fd requires pty=True")
            try:
                os.fstat(control_fd)
            except OSError as error:
                raise ValueError(f"PTY control_fd is invalid or closed: {error}") from error
        mode = self._effective_mode(request)
        self._require_danger_allowed(mode)
        seccomp_fd: int | None = None
        if mode is not SandboxMode.DANGER_FULL_ACCESS:
            if not self.available():
                raise SandboxUnavailableError(f"sandbox executable {self._executable!r} not found")
            if not self.probe():
                raise SandboxUnavailableError(
                    self.last_probe_error or "sandbox readiness probe failed"
                )
            seccomp_fd = self._new_seccomp_fd()
        try:
            argv = self._build_command_with_fd(request, seccomp_fd, control_fd=control_fd)
            helper_control_fd = (
                control_fd
                if control_fd is not None and request.pty and self._pty_backend == "helper"
                else None
            )
            pass_fds: list[int] = []
            for fd in (seccomp_fd, helper_control_fd):
                if fd is not None and fd not in pass_fds:
                    pass_fds.append(fd)
            spawn_cwd = request.cwd if mode is SandboxMode.DANGER_FULL_ACCESS else request.root
            spawn_kwargs: dict[str, Any] = {
                "cwd": str(spawn_cwd),
                "env": dict(request.env),
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.PIPE,
                "start_new_session": True,
                "pass_fds": tuple(pass_fds),
            }
            stdin_bytes = request.stdin.encode("utf-8") if request.stdin is not None else None
            interactive_stdin = stdin_queue is not None
            if stdin_bytes is not None or interactive_stdin:
                spawn_kwargs["stdin"] = asyncio.subprocess.PIPE
            try:
                proc = await asyncio.create_subprocess_exec(*argv, **spawn_kwargs)
            except OSError as error:
                raise SandboxUnavailableError(
                    f"sandbox process failed to start: {error}"
                ) from error
        finally:
            if seccomp_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(seccomp_fd)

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
        stdin_errors: list[BaseException] = []
        if interactive_stdin and stdin_queue is not None:
            stdin_task: asyncio.Task[None] | None = asyncio.create_task(
                _feed_stdin_queue(proc.stdin, stdin_queue, stdin_errors)
            )
        else:
            stdin_task = _start_stdin_task(proc, stdin_bytes)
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
            if interactive_stdin:
                await _cancel_stdin_task(stdin_task)
            else:
                await _finish_stdin_task(stdin_task)
        except asyncio.CancelledError:
            await _kill_process_group(proc)
            if proc.returncode is None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
            stdout_task.cancel()
            stderr_task.cancel()
            await _cancel_stdin_task(stdin_task)
            raise
        if stdin_errors and not timed_out:
            stdin_error = stdin_errors[0]
            raise SandboxUnavailableError(
                f"interactive stdin failed: {stdin_error}"
            ) from stdin_error
        return SandboxResult(
            exit_code=None if timed_out else proc.returncode,
            stdout="",
            stderr="",
            truncated=False,
            timed_out=timed_out,
        )

    async def run(self, request: SandboxCommand) -> SandboxResult:
        mode = self._effective_mode(request)
        self._require_danger_allowed(mode)
        seccomp_fd: int | None = None
        if mode is not SandboxMode.DANGER_FULL_ACCESS:
            if not self.available():
                raise SandboxUnavailableError(f"sandbox executable {self._executable!r} not found")
            if not self.probe():
                raise SandboxUnavailableError(
                    self.last_probe_error or "sandbox readiness probe failed"
                )
            seccomp_fd = self._new_seccomp_fd()
        try:
            argv = self._build_command_with_fd(request, seccomp_fd)
            runner = self._runner or _run_subprocess
            spawn_cwd = request.cwd if mode is SandboxMode.DANGER_FULL_ACCESS else request.root
            kwargs: dict[str, Any] = {
                "cwd": Path(spawn_cwd),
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
                if seccomp_fd is not None and _fd_accepts_kwarg(runner, "pass_fds"):
                    kwargs["pass_fds"] = (seccomp_fd,)
                if request.stdin is not None:
                    if _fd_accepts_kwarg(runner, "stdin"):
                        kwargs["stdin"] = request.stdin
                    elif _fd_accepts_kwarg(runner, "input"):
                        kwargs["input"] = request.stdin
                    else:
                        raise SandboxUnavailableError(
                            "custom sandbox runner does not support stdin"
                        )
            else:
                if seccomp_fd is not None:
                    kwargs["pass_fds"] = (seccomp_fd,)
                if request.stdin is not None:
                    kwargs["stdin"] = request.stdin
            raw = runner(argv, **kwargs)
            if inspect.isawaitable(raw):
                raw = await raw
            return _coerce_result(raw)
        finally:
            if seccomp_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(seccomp_fd)


BwrapBackend = BwrapSandbox
BubblewrapSandbox = BwrapSandbox
BubblewrapBackend = BwrapSandbox
SandboxUnavailable = SandboxUnavailableError


__all__ = [
    "LANDLOCK_HELPER_PATH",
    "LANDLOCK_HELPER_INSIDE_PATH",
    "PTY_HELPER_PATH",
    "PTY_HELPER_INSIDE_PATH",
    "LANDLOCK_SYSCALL_NUMBERS",
    "LANDLOCK_WRITE_ONLY_ACCESS_FS",
    "DEFAULT_MAX_OUTPUT_BYTES",
    "DEFAULT_SECCOMP_DENY_SYSCALLS",
    "DEFAULT_MAX_STDIN_BYTES",
    "DEFAULT_MIN_ENV_KEYS",
    "DEFAULT_RLIMITS",
    "DEFAULT_RLIMIT_AS",
    "DEFAULT_RLIMIT_AS_BYTES",
    "DEFAULT_RLIMIT_CPU",
    "DEFAULT_RLIMIT_CPU_S",
    "DEFAULT_RLIMIT_NOFILE",
    "DEFAULT_RLIMIT_NPROC",
    "DEFAULT_SANDBOX_MODE",
    "DEFAULT_SANDBOX_TIMEOUT_S",
    "BubblewrapBackend",
    "BubblewrapSandbox",
    "BwrapBackend",
    "BwrapSandbox",
    "SandboxBackend",
    "SandboxCommand",
    "SandboxDangerFullAccessDeniedError",
    "SandboxDangerFullAccessError",
    "SandboxExec",
    "SandboxMode",
    "SandboxRequest",
    "SandboxResult",
    "SandboxRlimits",
    "SCMP_ACT_ALLOW",
    "SCMP_ACT_ERRNO_EPERM",
    "SandboxUnavailable",
    "MAX_SANDBOX_STDIN_BYTES",
    "MAX_STDIN_BYTES",
    "SandboxUnavailableError",
    "coerce_sandbox_mode",
    "context_allows_danger_full_access",
    "metadata_allows_danger_full_access",
    "minimal_sandbox_env",
    "validate_sandbox_stdin",
    "resolve_sandbox_mode",
    "scrubbed_env",
]
