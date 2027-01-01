"""Background shell jobs over fail-closed SandboxBackend with optional PTY control."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import math
import re
import socket
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from hellen_harness.beta.public.sandbox import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_RLIMITS,
    DEFAULT_SANDBOX_TIMEOUT_S,
    MAX_STDIN_BYTES,
    BwrapSandbox,
    SandboxBackend,
    SandboxCommand,
    SandboxDangerFullAccessError,
    SandboxMode,
    SandboxResult,
    SandboxRlimits,
    SandboxUnavailableError,
    coerce_sandbox_mode,
    metadata_allows_danger_full_access,
    minimal_sandbox_env,
    resolve_sandbox_mode,
    validate_sandbox_stdin,
)
from hellen_harness.psi.contracts.alpha import (
    DynOwner,
    SessionId,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)

DEFAULT_JOB_TTL_S = 300.0
DEFAULT_MAX_JOBS = 128
JobId = str
ShellJobId = str


class ShellJobStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    KILLED = "killed"


_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_DEFAULT_SANDBOX = object()


def _clock() -> datetime:
    return datetime.now(UTC)


def _validate_timeout(raw: Any, *, what: str = "timeout") -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{what} must be a positive number")
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{what} must be a positive finite number")
    return value


def _validate_positive_int(raw: Any, *, what: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(f"{what} must be a positive integer")
    return raw


def _as_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _normalize_result(raw: Any) -> SandboxResult:
    if isinstance(raw, SandboxResult):
        return raw
    if isinstance(raw, Mapping):
        return SandboxResult(
            exit_code=raw.get("exit_code", raw.get("returncode")),
            stdout=_as_text(raw.get("stdout", "")),
            stderr=_as_text(raw.get("stderr", "")),
            truncated=bool(raw.get("truncated", False)),
            timed_out=bool(raw.get("timed_out", False)),
        )
    return SandboxResult(
        exit_code=getattr(raw, "exit_code", getattr(raw, "returncode", None)),
        stdout=_as_text(getattr(raw, "stdout", "")),
        stderr=_as_text(getattr(raw, "stderr", "")),
        truncated=bool(getattr(raw, "truncated", False)),
        timed_out=bool(getattr(raw, "timed_out", False)),
    )


def _bound_output(
    stdout: str,
    stderr: str,
    max_bytes: int,
    truncated: bool,
) -> tuple[str, str, bool]:
    out_bytes = stdout.encode("utf-8", "replace")
    err_bytes = stderr.encode("utf-8", "replace")
    if len(out_bytes) + len(err_bytes) <= max_bytes:
        return stdout, stderr, truncated
    remaining = max_bytes
    if len(out_bytes) > remaining:
        out_bytes = out_bytes[:remaining]
        remaining = 0
    else:
        remaining -= len(out_bytes)
    err_bytes = err_bytes[:remaining]
    return (
        out_bytes.decode("utf-8", "replace"),
        err_bytes.decode("utf-8", "replace"),
        True,
    )


def context_session_id(context: ToolContext) -> SessionId:
    if context.session_id is not None and str(context.session_id).strip():
        return SessionId(str(context.session_id))
    meta = context.metadata or {}
    for key in ("session_id", "job_session_id"):
        raw = meta.get(key)
        if raw is not None and str(raw).strip():
            return SessionId(str(raw))
    return SessionId("default")


def context_owner(context: ToolContext) -> DynOwner:
    meta = context.metadata or {}
    raw: Any = None
    for key in (
        "job_owner",
        "owner",
        "participant_id",
        "from_participant_id",
        "sender_participant_id",
    ):
        value = meta.get(key)
        if value is not None and str(value).strip():
            raw = value
            break
    if raw is None:
        return DynOwner.SHARED
    try:
        return DynOwner.coerce(str(raw))
    except ValueError:
        return DynOwner.participant(str(raw))


def _validate_pty_options(
    pty: Any,
    pty_rows: Any,
    pty_cols: Any,
    pty_raw: Any,
    *,
    prefix: str,
) -> None:
    if not isinstance(pty, bool):
        raise ValueError(f"{prefix} pty must be a boolean")
    for name, value in (("pty_rows", pty_rows), ("pty_cols", pty_cols)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > 1000
        ):
            raise ValueError(f"{prefix} {name} must be an integer between 1 and 1000")
    if not isinstance(pty_raw, bool):
        raise ValueError(f"{prefix} pty_raw must be a boolean")
    if not pty and (pty_rows is not None or pty_cols is not None or pty_raw):
        raise ValueError(f"{prefix} pty_rows/pty_cols/pty_raw require pty=True")


@dataclass(frozen=True, slots=True)
class ShellJob:
    id: JobId
    session_id: SessionId
    owner: DynOwner
    command: str
    cwd: str
    status: ShellJobStatus
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False
    timed_out: bool = False
    error: str | None = None
    error_code: str | None = None
    timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    sandbox_mode: SandboxMode = SandboxMode.WORKSPACE_WRITE
    created_at: datetime = datetime.min.replace(tzinfo=UTC)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    has_stdin: bool = False
    stdin_open: bool = False
    pty: bool = False
    pty_rows: int | None = None
    pty_cols: int | None = None
    pty_raw: bool = False
    pty_backend: str | None = None

    def __post_init__(self) -> None:
        if not str(self.id).strip():
            raise ValueError("shell job id must be non-empty")
        if self.created_at.tzinfo is None:
            raise ValueError("shell job created_at must be timezone-aware")
        if not isinstance(self.status, ShellJobStatus):
            object.__setattr__(self, "status", ShellJobStatus(self.status))
        if not isinstance(self.owner, DynOwner):
            object.__setattr__(self, "owner", DynOwner.coerce(self.owner))
        if not isinstance(self.sandbox_mode, SandboxMode):
            object.__setattr__(self, "sandbox_mode", coerce_sandbox_mode(self.sandbox_mode))
        if not isinstance(self.has_stdin, bool):
            raise ValueError("shell job has_stdin must be a boolean")
        if not isinstance(self.stdin_open, bool):
            raise ValueError("shell job stdin_open must be a boolean")
        _validate_pty_options(
            self.pty,
            self.pty_rows,
            self.pty_cols,
            self.pty_raw,
            prefix="shell job",
        )
        if self.pty_backend is not None and (
            not isinstance(self.pty_backend, str) or not self.pty_backend.strip()
        ):
            raise ValueError("shell job pty_backend must be a non-empty string or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "job_id": self.id,
            "session_id": str(self.session_id),
            "owner": str(self.owner),
            "command": self.command,
            "cwd": self.cwd,
            "status": self.status.value,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "truncated": self.truncated,
            "timed_out": self.timed_out,
            "error": self.error,
            "error_code": self.error_code,
            "timeout_s": self.timeout_s,
            "max_output_bytes": self.max_output_bytes,
            "sandbox_mode": self.sandbox_mode.value,
            "created_at": self.created_at.isoformat(),
            "started_at": (self.started_at.isoformat() if self.started_at is not None else None),
            "finished_at": (self.finished_at.isoformat() if self.finished_at is not None else None),
            "has_stdin": self.has_stdin,
            "stdin_open": self.stdin_open,
            "pty": self.pty,
            "pty_rows": self.pty_rows,
            "pty_cols": self.pty_cols,
            "pty_raw": self.pty_raw,
            "pty_backend": self.pty_backend,
        }


@dataclass(slots=True)
class _JobEntry:
    id: JobId
    session_id: SessionId
    owner: DynOwner
    command: str
    cwd: str
    root: Path
    timeout_s: float
    max_output_bytes: int
    sandbox_mode: SandboxMode
    created_at: datetime
    started_at: datetime
    status: ShellJobStatus = ShellJobStatus.RUNNING
    stdout: str = ""
    stderr: str = ""
    truncated: bool = False
    timed_out: bool = False
    exit_code: int | None = None
    error: str | None = None
    error_code: str | None = None
    finished_at: datetime | None = None
    has_stdin: bool = False
    stdin_open: bool = False
    pty: bool = False
    pty_rows: int | None = None
    pty_cols: int | None = None
    pty_raw: bool = False
    pty_backend: str | None = None
    pty_control_socket: socket.socket | None = None
    pty_control_peer: socket.socket | None = None
    pty_control_lock: asyncio.Lock | None = None
    stdin_queue: asyncio.Queue[str | None] | None = None
    task: asyncio.Task[None] | None = None

    def snapshot(self) -> ShellJob:
        return ShellJob(
            id=self.id,
            session_id=self.session_id,
            owner=self.owner,
            command=self.command,
            cwd=self.cwd,
            status=self.status,
            exit_code=self.exit_code,
            stdout=self.stdout,
            stderr=self.stderr,
            truncated=self.truncated,
            timed_out=self.timed_out,
            error=self.error,
            error_code=self.error_code,
            timeout_s=self.timeout_s,
            max_output_bytes=self.max_output_bytes,
            sandbox_mode=self.sandbox_mode,
            created_at=self.created_at,
            started_at=self.started_at,
            finished_at=self.finished_at,
            has_stdin=self.has_stdin,
            stdin_open=self.stdin_open,
            pty=self.pty,
            pty_rows=self.pty_rows,
            pty_cols=self.pty_cols,
            pty_raw=self.pty_raw,
            pty_backend=self.pty_backend,
        )

    def append_output(self, stream_name: str, text: str) -> None:
        if not text:
            return
        current_bytes = len(self.stdout.encode("utf-8", "replace")) + len(
            self.stderr.encode("utf-8", "replace")
        )
        remaining = self.max_output_bytes - current_bytes
        if remaining <= 0:
            self.truncated = True
            return
        encoded = text.encode("utf-8", "replace")
        if len(encoded) > remaining:
            self.truncated = True
            encoded = encoded[:remaining]
        decoded = encoded.decode("utf-8", "replace")
        if stream_name == "stderr":
            self.stderr += decoded
        else:
            self.stdout += decoded


class JobManager:
    """In-memory owner/session isolated background shell jobs."""

    def __init__(
        self,
        root: Path | str | None = None,
        *,
        sandbox: SandboxBackend | None | object = _DEFAULT_SANDBOX,
        runner: Any | None = None,
        default_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
        default_max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        job_ttl_s: float = DEFAULT_JOB_TTL_S,
        max_jobs: int = DEFAULT_MAX_JOBS,
        clock: Callable[[], datetime] = _clock,
        mode: SandboxMode | str = SandboxMode.WORKSPACE_WRITE,
        sandbox_mode: SandboxMode | str | None = None,
        allow_danger_full_access: bool = False,
        danger_full_access: bool | None = None,
        rlimits: SandboxRlimits | Mapping[str, Any] | None = None,
        ulimits: SandboxRlimits | Mapping[str, Any] | None = None,
    ) -> None:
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
        self._root = Path(root) if root is not None else None
        if sandbox is _DEFAULT_SANDBOX:
            self._sandbox: SandboxBackend | None = BwrapSandbox(
                runner=runner,
                mode=self._mode,
                allow_danger_full_access=self._allow_danger_full_access,
                rlimits=self._rlimits,
            )
        else:
            if runner is not None:
                raise ValueError("pass runner only with default bwrap sandbox")
            self._sandbox = cast(SandboxBackend | None, sandbox)
        self._default_timeout_s = _validate_timeout(
            default_timeout_s,
            what="default timeout",
        )
        self._default_max_output_bytes = _validate_positive_int(
            default_max_output_bytes,
            what="default_max_output_bytes",
        )
        self._job_ttl_s = _validate_timeout(job_ttl_s, what="job_ttl_s")
        self._max_jobs = _validate_positive_int(max_jobs, what="max_jobs")
        self._clock = clock
        self._jobs: dict[JobId, _JobEntry] = {}

    @property
    def sandbox(self) -> SandboxBackend | None:
        return self._sandbox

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
    def jobs(self) -> tuple[ShellJob, ...]:
        self.prune()
        return tuple(entry.snapshot() for entry in self._jobs.values())

    def _resolve_root(
        self,
        context_cwd: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        root_override: Path | str | None = None,
    ) -> Path:
        root_raw: Path | str | None = root_override
        if root_raw is None:
            root_raw = self._root
        if root_raw is None and metadata:
            root_raw = metadata.get("workspace_root") or metadata.get("root")
        if root_raw is None:
            root_raw = context_cwd
        if root_raw is None or not str(root_raw).strip():
            raise ValueError("shell jobs require root constructor or ToolContext cwd")
        root = Path(root_raw).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError(f"shell jobs workspace root {str(root)!r} is not a directory")
        return root

    def _resolve_cwd(
        self,
        *,
        root: Path,
        context_cwd: str | None,
        cwd_arg: str | None,
    ) -> Path:
        base = root
        if context_cwd is not None and str(context_cwd).strip():
            resolved_context = Path(context_cwd).expanduser().resolve()
            if resolved_context == root or root in resolved_context.parents:
                base = resolved_context
        raw_cwd = "." if cwd_arg is None else cwd_arg
        if not isinstance(raw_cwd, str) or not raw_cwd.strip():
            raise ValueError("shell jobs cwd must be a non-empty string")
        candidate = Path(raw_cwd).expanduser()
        if not candidate.is_absolute():
            candidate = base / candidate
        cwd = candidate.resolve()
        if cwd != root and root not in cwd.parents:
            raise PermissionError(f"shell jobs cwd {raw_cwd!r} escapes workspace root {root}")
        if not cwd.exists():
            raise ValueError(f"shell jobs cwd {raw_cwd!r} not found")
        if not cwd.is_dir():
            raise ValueError(f"shell jobs cwd {raw_cwd!r} is not a directory")
        return cwd

    async def _sandbox_available(self, sandbox: SandboxBackend) -> bool:
        for attr in ("probe", "is_ready", "ready", "available", "is_available"):
            value = getattr(sandbox, attr, None)
            if value is None:
                continue
            raw = value() if callable(value) else value
            if inspect.isawaitable(raw):
                raw = await raw
            return bool(raw)
        return callable(getattr(sandbox, "run", None)) or callable(
            getattr(sandbox, "execute", None)
        )

    def _prune_locked(self, now: datetime | None = None) -> int:
        current = self._clock() if now is None else now
        expired = [
            job_id
            for job_id, entry in self._jobs.items()
            if entry.finished_at is not None
            and entry.status is not ShellJobStatus.RUNNING
            and current - entry.finished_at >= timedelta(seconds=self._job_ttl_s)
        ]
        for job_id in expired:
            self._jobs.pop(job_id, None)
        return len(expired)

    def prune(self, *, now: datetime | None = None) -> int:
        return self._prune_locked(now)

    def cleanup_expired(self, *, now: datetime | None = None) -> int:
        return self._prune_locked(now)

    async def cleanup(self, *, now: datetime | None = None) -> int:
        return self._prune_locked(now)

    def _visible(
        self,
        session_id: SessionId | str,
        owner: DynOwner | str,
    ) -> tuple[SessionId, DynOwner]:
        return (
            SessionId(str(session_id)),
            owner if isinstance(owner, DynOwner) else DynOwner.coerce(str(owner)),
        )

    def get(
        self,
        session_id: SessionId | str,
        owner: DynOwner | str,
        job_id: str,
    ) -> ShellJob | None:
        self._prune_locked()
        resolved_session, resolved_owner = self._visible(session_id, owner)
        entry = self._jobs.get(str(job_id))
        if entry is None:
            return None
        if entry.session_id != resolved_session or entry.owner != resolved_owner:
            return None
        return entry.snapshot()

    def get_job(
        self,
        session_id: SessionId | str,
        owner: DynOwner | str,
        job_id: str,
    ) -> ShellJob | None:
        return self.get(session_id, owner, job_id)

    status = get_job

    def list(
        self,
        session_id: SessionId | str,
        owner: DynOwner | str,
        *,
        status_filter: ShellJobStatus | str | None = None,
    ) -> tuple[ShellJob, ...]:
        self._prune_locked()
        resolved_session, resolved_owner = self._visible(session_id, owner)
        desired = None
        if status_filter is not None:
            desired = (
                status_filter
                if isinstance(status_filter, ShellJobStatus)
                else ShellJobStatus(str(status_filter))
            )
        entries = [
            entry.snapshot()
            for entry in self._jobs.values()
            if entry.session_id == resolved_session
            and entry.owner == resolved_owner
            and (desired is None or entry.status is desired)
        ]
        return tuple(sorted(entries, key=lambda item: (item.created_at, item.id)))

    def list_jobs(
        self,
        session_id: SessionId | str,
        owner: DynOwner | str,
        *,
        status_filter: ShellJobStatus | str | None = None,
    ) -> tuple[ShellJob, ...]:
        return self.list(session_id, owner, status_filter=status_filter)

    async def start(
        self,
        session_id: SessionId | str,
        owner: DynOwner | str,
        command: str,
        *,
        cwd: str | None = None,
        context_cwd: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        root: Path | str | None = None,
        timeout_s: float | None = None,
        max_output_bytes: int | None = None,
        mode: SandboxMode | str | None = None,
        sandbox_mode: SandboxMode | str | None = None,
        stdin: str | None = None,
        interactive_stdin: bool = False,
        stdin_open: bool | None = None,
        pty: bool = False,
        pty_rows: int | None = None,
        pty_cols: int | None = None,
        pty_raw: bool = False,
    ) -> ShellJob:
        if not isinstance(command, str) or not command.strip():
            raise ValueError("shell.job_start requires non-empty command")
        try:
            validated_stdin = validate_sandbox_stdin(stdin)
        except ValueError as error:
            raise ValueError(f"shell.job_start {error}") from error
        if not isinstance(interactive_stdin, bool):
            raise ValueError("shell.job_start interactive_stdin must be bool")
        if stdin_open is not None and not isinstance(stdin_open, bool):
            raise ValueError("shell.job_start stdin_open must be bool")
        if stdin_open is not None:
            if interactive_stdin is not False and interactive_stdin != stdin_open:
                raise ValueError("shell.job_start interactive_stdin and stdin_open conflict")
            interactive = stdin_open
        else:
            interactive = interactive_stdin
        if interactive and validated_stdin is not None:
            raise ValueError("shell.job_start interactive stdin conflicts with one-shot stdin")
        if (
            mode is not None
            and sandbox_mode is not None
            and coerce_sandbox_mode(mode) is not coerce_sandbox_mode(sandbox_mode)
        ):
            raise ValueError("shell job mode and sandbox_mode conflict")
        selected_mode = mode if mode is not None else sandbox_mode
        resolved_mode = resolve_sandbox_mode(
            default=self._mode,
            metadata=metadata,
            explicit=selected_mode,
        )
        if resolved_mode is SandboxMode.DANGER_FULL_ACCESS and not (
            self._allow_danger_full_access or metadata_allows_danger_full_access(metadata)
        ):
            raise SandboxDangerFullAccessError(
                "danger-full-access requires explicit opt-in "
                "(allow_danger_full_access=True); refusal is fail-closed"
            )
        resolved_session, resolved_owner = self._visible(session_id, owner)
        resolved_root = self._resolve_root(
            context_cwd,
            metadata,
            root_override=root,
        )
        resolved_cwd = self._resolve_cwd(
            root=resolved_root,
            context_cwd=context_cwd,
            cwd_arg=cwd,
        )
        effective_timeout = (
            self._default_timeout_s
            if timeout_s is None
            else _validate_timeout(timeout_s, what="timeout")
        )
        effective_max_bytes = (
            self._default_max_output_bytes
            if max_output_bytes is None
            else _validate_positive_int(
                max_output_bytes,
                what="max_output_bytes",
            )
        )
        sandbox = self._sandbox
        if sandbox is None:
            raise SandboxUnavailableError("sandbox backend is not configured")
        try:
            available = await self._sandbox_available(sandbox)
        except Exception as error:  # noqa: BLE001 - fail closed
            raise SandboxUnavailableError(f"sandbox probe failed: {error}") from error
        if not available:
            detail = getattr(sandbox, "last_probe_error", None)
            if detail:
                raise SandboxUnavailableError(f"sandbox readiness probe failed: {detail}")
            raise SandboxUnavailableError("sandbox backend is unavailable")
        self._prune_locked()
        if len(self._jobs) >= self._max_jobs:
            raise ValueError("shell job capacity exhausted")
        now = self._clock()
        job_id = f"job_{uuid4().hex}"
        stdin_queue: asyncio.Queue[str | None] | None = asyncio.Queue() if interactive else None
        pty_backend: str | None = None
        pty_control_socket: socket.socket | None = None
        pty_control_peer: socket.socket | None = None
        pty_control_lock: asyncio.Lock | None = None
        if pty:
            raw_backend = getattr(sandbox, "pty_backend", None)
            if callable(raw_backend):
                with contextlib.suppress(Exception):
                    raw_backend = raw_backend()
            pty_backend = str(raw_backend) if raw_backend is not None else "unknown"
            pty_control_socket, pty_control_peer = socket.socketpair()
            pty_control_lock = asyncio.Lock()
        request = SandboxCommand(
            command=command,
            cwd=resolved_cwd,
            root=resolved_root,
            env=minimal_sandbox_env(),
            timeout_s=effective_timeout,
            max_output_bytes=effective_max_bytes,
            mode=resolved_mode,
            rlimits=self._rlimits,
            stdin=None if interactive else validated_stdin,
            pty=pty,
            pty_rows=pty_rows,
            pty_cols=pty_cols,
            pty_raw=pty_raw,
        )
        entry = _JobEntry(
            id=job_id,
            session_id=resolved_session,
            owner=resolved_owner,
            command=command,
            cwd=str(resolved_cwd),
            root=resolved_root,
            timeout_s=effective_timeout,
            max_output_bytes=effective_max_bytes,
            sandbox_mode=resolved_mode,
            created_at=now,
            started_at=now,
            has_stdin=interactive or validated_stdin is not None,
            stdin_open=interactive,
            pty=pty,
            pty_rows=pty_rows,
            pty_cols=pty_cols,
            pty_raw=pty_raw,
            pty_backend=pty_backend,
            pty_control_socket=pty_control_socket,
            pty_control_peer=pty_control_peer,
            pty_control_lock=pty_control_lock,
            stdin_queue=stdin_queue,
        )
        self._jobs[job_id] = entry
        entry.task = asyncio.create_task(self._run_job(entry, sandbox, request))
        return entry.snapshot()

    async def _invoke_sandbox(
        self,
        sandbox: SandboxBackend,
        request: SandboxCommand,
        *,
        on_output: Callable[[str, str], None],
        stdin_queue: asyncio.Queue[str | None] | None = None,
        control_fd: int | None = None,
    ) -> SandboxResult:
        if bool(getattr(sandbox, "supports_job_streaming", False)):
            method = getattr(sandbox, "run_stream", None)
            if callable(method):
                parameters: Mapping[str, inspect.Parameter]
                try:
                    parameters = inspect.signature(method).parameters
                except (TypeError, ValueError):
                    parameters = {}
                has_var_kwargs = any(
                    item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()
                )
                if stdin_queue is not None and not ("stdin_queue" in parameters or has_var_kwargs):
                    raise SandboxUnavailableError(
                        "sandbox backend does not support interactive stdin streaming"
                    )
                stream_kwargs: dict[str, Any] = {"on_output": on_output}
                if stdin_queue is not None:
                    stream_kwargs["stdin_queue"] = stdin_queue
                if control_fd is not None and ("control_fd" in parameters or has_var_kwargs):
                    stream_kwargs["control_fd"] = control_fd
                raw = method(request, **stream_kwargs)
                if inspect.isawaitable(raw):
                    raw = await raw
                return _normalize_result(raw)
        if stdin_queue is not None:
            raise SandboxUnavailableError(
                "sandbox backend does not support interactive stdin streaming"
            )
        run = getattr(sandbox, "run", None)
        if not callable(run):
            run = getattr(sandbox, "execute", None)
        if not callable(run):
            raise SandboxUnavailableError("sandbox backend has no run method")
        raw = run(request)
        if inspect.isawaitable(raw):
            raw = await raw
        return _normalize_result(raw)

    @staticmethod
    def _close_pty_control(entry: _JobEntry) -> None:
        for attr in ("pty_control_socket", "pty_control_peer"):
            sock = getattr(entry, attr, None)
            if sock is not None:
                with contextlib.suppress(OSError, Exception):
                    sock.close()
                setattr(entry, attr, None)

    async def _run_job(
        self,
        entry: _JobEntry,
        sandbox: SandboxBackend,
        request: SandboxCommand,
    ) -> None:
        try:
            await self._run_job_inner(entry, sandbox, request)
        finally:
            entry.stdin_open = False
            self._close_pty_control(entry)

    async def _run_job_inner(
        self,
        entry: _JobEntry,
        sandbox: SandboxBackend,
        request: SandboxCommand,
    ) -> None:
        try:
            control_fd = (
                entry.pty_control_peer.fileno() if entry.pty_control_peer is not None else None
            )
            result = await asyncio.wait_for(
                self._invoke_sandbox(
                    sandbox,
                    request,
                    on_output=entry.append_output,
                    stdin_queue=entry.stdin_queue,
                    control_fd=control_fd,
                ),
                timeout=entry.timeout_s,
            )
        except asyncio.CancelledError:
            if entry.status is ShellJobStatus.RUNNING:
                if entry.timed_out:
                    entry.status = ShellJobStatus.FAILED
                    entry.error = f"shell job timeout after {entry.timeout_s:g}s"
                    entry.error_code = "timeout"
                    entry.exit_code = None
                else:
                    entry.status = ShellJobStatus.KILLED
                    entry.error = "killed"
                    entry.error_code = "killed"
                    entry.exit_code = None
                entry.finished_at = self._clock()
            raise
        except TimeoutError:
            entry.timed_out = True
            entry.status = ShellJobStatus.FAILED
            entry.exit_code = None
            entry.error = f"shell job timeout after {entry.timeout_s:g}s"
            entry.error_code = "timeout"
            entry.finished_at = self._clock()
            return
        except SandboxUnavailableError as error:
            entry.status = ShellJobStatus.FAILED
            entry.error = str(error)
            entry.error_code = "sandbox_unavailable"
            entry.exit_code = None
            entry.finished_at = self._clock()
            return
        except Exception as error:  # noqa: BLE001 - job failure is state, not crash
            entry.status = ShellJobStatus.FAILED
            entry.error = str(error)
            entry.error_code = "handler_error"
            entry.exit_code = None
            entry.finished_at = self._clock()
            return
        if entry.status is not ShellJobStatus.RUNNING:
            return
        stdout, stderr, truncated = _bound_output(
            entry.stdout,
            entry.stderr,
            entry.max_output_bytes,
            entry.truncated,
        )
        if result.stdout or result.stderr:
            if not entry.stdout and not entry.stderr:
                stdout = result.stdout
                stderr = result.stderr
                stdout, stderr, truncated = _bound_output(
                    stdout,
                    stderr,
                    entry.max_output_bytes,
                    bool(result.truncated) or truncated,
                )
            else:
                entry.append_output("stdout", result.stdout)
                entry.append_output("stderr", result.stderr)
                stdout, stderr, truncated = _bound_output(
                    entry.stdout,
                    entry.stderr,
                    entry.max_output_bytes,
                    entry.truncated or bool(result.truncated),
                )
        elif result.truncated:
            truncated = True
        entry.stdout = stdout
        entry.stderr = stderr
        entry.truncated = truncated
        if result.timed_out:
            entry.timed_out = True
            entry.status = ShellJobStatus.FAILED
            entry.exit_code = None
            entry.error = f"shell job timeout after {entry.timeout_s:g}s"
            entry.error_code = "timeout"
            entry.finished_at = self._clock()
            return
        entry.exit_code = result.exit_code
        if result.exit_code == 0:
            entry.status = ShellJobStatus.COMPLETED
        else:
            entry.status = ShellJobStatus.FAILED
            entry.error = f"shell job exited with code {result.exit_code}"
            entry.error_code = "nonzero_exit"
        entry.finished_at = self._clock()

    async def input(
        self,
        *args: Any,
        job_id: str | None = None,
        data: str | None = None,
        eof: bool = False,
        session_id: SessionId | str | None = None,
        owner: DynOwner | str | None = None,
        session: SessionId | str | None = None,
    ) -> ShellJob | None:
        """Send UTF-8 data chunk and/or EOF to a running interactive job.

        Accepts ``input(session_id, owner, job_id, data, eof=False)`` (matching
        other JobManager methods) as well as keyword/``(job_id, data)`` forms.
        """
        if session is not None and session_id is None:
            session_id = session
        if len(args) >= 3:
            if job_id is None:
                first_text = str(args[0])
                third_text = str(args[2])
                second_text = str(args[1])
                second_owner_like = second_text == "shared" or second_text.startswith(
                    "participant:"
                )
                third_owner_like = third_text == "shared" or third_text.startswith("participant:")
                first_is_job = first_text.startswith("job_") or first_text in self._jobs
                third_is_job = third_text.startswith("job_") or third_text in self._jobs
                alt_layout = (first_is_job and not third_is_job) or (
                    not second_owner_like and third_owner_like
                )
                if alt_layout:
                    # (job_id, data, owner, session?) compatibility form.
                    job_id = first_text
                    if data is None:
                        data = args[1]
                    if owner is None:
                        owner = args[2]
                    if len(args) >= 4 and session_id is None:
                        session_id = str(args[3])
                else:
                    if session_id is None:
                        session_id = first_text
                    if owner is None:
                        owner = args[1]
                    job_id = third_text
                    if len(args) >= 4 and data is None:
                        data = args[3]
            elif len(args) == 1 and data is None:
                data = args[0]
        elif len(args) == 2:
            if job_id is None:
                job_id = str(args[0])
                if data is None:
                    data = args[1]
        elif len(args) == 1:
            if job_id is None:
                job_id = str(args[0])
            elif data is None:
                data = args[0]
        if job_id is None or not str(job_id).strip():
            raise ValueError("shell.job_input requires non-empty job_id")
        if not isinstance(eof, bool):
            raise ValueError("shell.job_input eof must be a boolean")
        if data is None:
            data = ""
        try:
            validated_data = validate_sandbox_stdin(data)
        except ValueError as error:
            raise ValueError(f"shell.job_input {error}") from error
        assert validated_data is not None
        self._prune_locked()
        entry = self._jobs.get(str(job_id))
        if entry is None:
            return None
        if session_id is not None or owner is not None:
            resolved_session, resolved_owner = self._visible(
                "default" if session_id is None else session_id,
                owner if owner is not None else DynOwner.SHARED,
            )
            if entry.session_id != resolved_session or entry.owner != resolved_owner:
                return None
        if entry.status is not ShellJobStatus.RUNNING:
            raise ValueError(f"shell job {job_id!r} is not running (status={entry.status.value})")
        if entry.stdin_queue is None or not entry.stdin_open:
            raise ValueError(f"shell job {job_id!r} stdin is not open")
        if validated_data:
            entry.stdin_queue.put_nowait(validated_data)
        if eof:
            entry.stdin_queue.put_nowait(None)
            entry.stdin_open = False
        return entry.snapshot()

    async def finish_stdin(
        self,
        session_id: SessionId | str,
        owner: DynOwner | str,
        job_id: str,
    ) -> ShellJob | None:
        return await self.input(session_id, owner, job_id, "", eof=True)

    write_stdin = input
    send_stdin = input

    async def _pty_control_request(
        self,
        entry: _JobEntry,
        request: Mapping[str, Any],
    ) -> dict[str, Any]:
        sock = entry.pty_control_socket
        if sock is None:
            raise ValueError("PTY control is not available for this job")
        if entry.status is not ShellJobStatus.RUNNING:
            raise ValueError(f"shell job {entry.id!r} is not running (status={entry.status.value})")
        lock = entry.pty_control_lock
        if lock is None:
            lock = asyncio.Lock()
            entry.pty_control_lock = lock

        def send_recv() -> dict[str, Any]:
            payload = (
                json.dumps(dict(request), separators=(",", ":"), ensure_ascii=False) + "\n"
            ).encode("utf-8")
            sock.settimeout(2.0)
            sock.sendall(payload)
            buffer = b""
            while b"\n" not in buffer:
                chunk = sock.recv(65536)
                if not chunk:
                    raise ConnectionError("PTY control closed")
                buffer += chunk
                if len(buffer) > 64 * 1024:
                    raise ValueError("PTY control response too large")
            line, _rest = buffer.split(b"\n", 1)
            response = json.loads(line.decode("utf-8"))
            if not isinstance(response, dict):
                raise ValueError("PTY control response must be a JSON object")
            return response

        async with lock:
            try:
                response = await asyncio.to_thread(send_recv)
            except (
                OSError,
                ConnectionError,
                TimeoutError,
                ValueError,
                json.JSONDecodeError,
            ) as error:
                raise ValueError(f"PTY control failed: {error}") from error
        if not response.get("ok"):
            raise ValueError(str(response.get("error", "PTY control request failed")))
        return response

    def _lookup_control_entry(
        self,
        job_id: str,
        session_id: SessionId | str | None,
        owner: DynOwner | str | None,
    ) -> _JobEntry | None:
        self._prune_locked()
        entry = self._jobs.get(str(job_id))
        if entry is None:
            return None
        if session_id is not None or owner is not None:
            resolved_session, resolved_owner = self._visible(
                "default" if session_id is None else session_id,
                owner if owner is not None else DynOwner.SHARED,
            )
            if entry.session_id != resolved_session or entry.owner != resolved_owner:
                return None
        return entry

    async def resize(
        self,
        *args: Any,
        job_id: str | None = None,
        rows: int | None = None,
        cols: int | None = None,
        session_id: SessionId | str | None = None,
        owner: DynOwner | str | None = None,
        session: SessionId | str | None = None,
    ) -> ShellJob | None:
        """Resize a running PTY job via the separate control fd.

        Supports ``resize(session_id, owner, job_id, rows, cols)`` and
        ``resize(job_id, rows, cols, session_id=..., owner=...)``.
        """
        if session is not None and session_id is None:
            session_id = session
        if len(args) >= 5:
            if session_id is None:
                session_id = args[0]
            if owner is None:
                owner = args[1]
            job_id = str(args[2])
            if rows is None:
                rows = args[3]
            if cols is None:
                cols = args[4]
        elif len(args) >= 3:
            if job_id is None:
                if (
                    isinstance(args[1], int)
                    and not isinstance(args[1], bool)
                    and isinstance(args[2], int)
                    and not isinstance(args[2], bool)
                ):
                    job_id = str(args[0])
                    if rows is None:
                        rows = args[1]
                    if cols is None:
                        cols = args[2]
                    if len(args) >= 4 and owner is None:
                        owner = args[3]
                    if len(args) >= 5 and session_id is None:
                        session_id = args[4]
                else:
                    if session_id is None:
                        session_id = args[0]
                    if owner is None:
                        owner = args[1]
                    job_id = str(args[2])
                    if len(args) >= 4 and rows is None:
                        rows = args[3]
                    if len(args) >= 5 and cols is None:
                        cols = args[4]
        elif len(args) == 2 and job_id is None:
            if isinstance(args[1], int) and not isinstance(args[1], bool):
                job_id = str(args[0])
                if cols is None:
                    cols = args[1]
            else:
                job_id = str(args[0])
        elif len(args) == 1 and job_id is None:
            job_id = str(args[0])
        if job_id is None or not str(job_id).strip():
            raise ValueError("shell.job_resize requires non-empty job_id")
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1 or rows > 1000:
            raise ValueError("shell.job_resize rows must be an integer between 1 and 1000")
        if isinstance(cols, bool) or not isinstance(cols, int) or cols < 1 or cols > 1000:
            raise ValueError("shell.job_resize cols must be an integer between 1 and 1000")
        entry = self._lookup_control_entry(job_id, session_id, owner)
        if entry is None:
            return None
        if not entry.pty:
            raise ValueError(f"shell job {job_id!r} is not a PTY job")
        response = await self._pty_control_request(
            entry,
            {"op": "resize", "rows": rows, "cols": cols},
        )
        actual_rows = response.get("rows", rows)
        actual_cols = response.get("cols", cols)
        if isinstance(actual_rows, int) and not isinstance(actual_rows, bool):
            entry.pty_rows = actual_rows
        if isinstance(actual_cols, int) and not isinstance(actual_cols, bool):
            entry.pty_cols = actual_cols
        return entry.snapshot()

    resize_pty = resize

    async def termios(
        self,
        *args: Any,
        job_id: str | None = None,
        raw: bool | None = None,
        echo: bool | None = None,
        canonical: bool | None = None,
        session_id: SessionId | str | None = None,
        owner: DynOwner | str | None = None,
        session: SessionId | str | None = None,
    ) -> ShellJob | None:
        """Modify PTY termios flags (raw/echo/canonical) via control fd."""
        if session is not None and session_id is None:
            session_id = session
        if len(args) >= 3:
            if (
                job_id is None
                and (args[1] is None or isinstance(args[1], bool))
                and (args[2] is None or isinstance(args[2], bool))
            ):
                job_id = str(args[0])
                if raw is None:
                    raw = args[1]
                if echo is None:
                    echo = args[2]
                if len(args) >= 4 and canonical is None:
                    canonical = args[3]
            else:
                if session_id is None:
                    session_id = args[0]
                if owner is None:
                    owner = args[1]
                job_id = str(args[2])
                if len(args) >= 4 and raw is None:
                    raw = args[3]
                if len(args) >= 5 and echo is None:
                    echo = args[4]
                if len(args) >= 6 and canonical is None:
                    canonical = args[5]
        elif len(args) == 2 and job_id is None:
            if args[1] is None or isinstance(args[1], bool):
                job_id = str(args[0])
                if raw is None:
                    raw = args[1]
            else:
                session_id = args[0]
                owner = args[1]
        elif len(args) == 1 and job_id is None:
            job_id = str(args[0])
        if job_id is None or not str(job_id).strip():
            raise ValueError("shell.job_termios requires non-empty job_id")
        for name, value in (
            ("raw", raw),
            ("echo", echo),
            ("canonical", canonical),
        ):
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"shell.job_termios {name} must be a boolean or null")
        if raw is None and echo is None and canonical is None:
            raise ValueError("shell.job_termios requires at least one of raw, echo, canonical")
        entry = self._lookup_control_entry(job_id, session_id, owner)
        if entry is None:
            return None
        if not entry.pty:
            raise ValueError(f"shell job {job_id!r} is not a PTY job")
        response = await self._pty_control_request(
            entry,
            {
                "op": "termios",
                "raw": raw,
                "echo": echo,
                "canonical": canonical,
            },
        )
        if raw is not None:
            entry.pty_raw = raw
        elif isinstance(response.get("is_raw"), bool):
            entry.pty_raw = bool(response["is_raw"])
        return entry.snapshot()

    set_termios = termios

    async def kill(
        self,
        session_id: SessionId | str,
        owner: DynOwner | str,
        job_id: str,
    ) -> ShellJob | None:
        self._prune_locked()
        resolved_session, resolved_owner = self._visible(session_id, owner)
        entry = self._jobs.get(str(job_id))
        if entry is None:
            return None
        if entry.session_id != resolved_session or entry.owner != resolved_owner:
            return None
        if entry.status is not ShellJobStatus.RUNNING:
            return entry.snapshot()
        entry.timed_out = False
        task = entry.task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._close_pty_control(entry)
        if entry.status is ShellJobStatus.RUNNING:
            entry.status = ShellJobStatus.KILLED
            entry.exit_code = None
            entry.error = "killed"
            entry.error_code = "killed"
            entry.finished_at = self._clock()
        return entry.snapshot()

    async def close(self) -> None:
        entries = list(self._jobs.values())
        tasks: list[asyncio.Task[None]] = []
        for entry in entries:
            if entry.task is not None and not entry.task.done():
                entry.task.cancel()
                tasks.append(entry.task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for entry in entries:
            self._close_pty_control(entry)
            if entry.status is ShellJobStatus.RUNNING:
                entry.status = ShellJobStatus.KILLED
                entry.exit_code = None
                entry.error = "killed"
                entry.error_code = "killed"
                entry.finished_at = self._clock()
        self._jobs.clear()

    aclose = close
    shutdown = close


def _validate_cwd_argument(arguments: Mapping[str, Any]) -> str | None:
    raw_cwd = arguments.get("cwd")
    raw_workdir = arguments.get("workdir")
    if raw_cwd is not None and raw_workdir is not None and raw_cwd != raw_workdir:
        raise ValueError("shell.job_start cwd and workdir conflict")
    if raw_cwd is None:
        raw_cwd = raw_workdir
    if raw_cwd is None:
        return None
    if not isinstance(raw_cwd, str) or not raw_cwd.strip():
        raise ValueError("shell.job_start cwd must be a non-empty string")
    return raw_cwd


def _parse_job_timeout(
    arguments: Mapping[str, Any],
    default: float,
) -> float:
    values: list[float] = []
    for key in ("timeout", "timeout_s"):
        if key in arguments and arguments[key] is not None:
            values.append(_validate_timeout(arguments[key], what=f"shell.job_start {key}"))
    if len(values) == 2 and values[0] != values[1]:
        raise ValueError("shell.job_start timeout and timeout_s conflict")
    return values[0] if values else default


def _parse_job_max_output(
    arguments: Mapping[str, Any],
    default: int,
) -> int:
    raw = arguments.get("max_output_bytes")
    if raw is None:
        return default
    return _validate_positive_int(raw, what="shell.job_start max_output_bytes")


def _parse_job_stdin(arguments: Mapping[str, Any]) -> str | None:
    raw = arguments.get("stdin")
    if raw is None:
        return None
    try:
        return validate_sandbox_stdin(raw)
    except ValueError as error:
        raise ValueError(f"shell.job_start {error}") from error


def _parse_job_interactive_flags(arguments: Mapping[str, Any]) -> bool:
    raw_interactive = arguments.get("interactive_stdin")
    raw_stdin_open = arguments.get("stdin_open")
    for key, value in (
        ("interactive_stdin", raw_interactive),
        ("stdin_open", raw_stdin_open),
    ):
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"shell.job_start {key} must be a boolean")
    if (
        raw_interactive is not None
        and raw_stdin_open is not None
        and raw_interactive != raw_stdin_open
    ):
        raise ValueError("shell.job_start interactive_stdin and stdin_open conflict")
    if raw_stdin_open is not None:
        return bool(raw_stdin_open)
    return bool(raw_interactive)


def _parse_job_pty_options(
    arguments: Mapping[str, Any],
) -> tuple[bool, int | None, int | None, bool]:
    raw_pty = arguments.get("pty", False)
    if raw_pty is None:
        raw_pty = False
    if not isinstance(raw_pty, bool):
        raise ValueError("shell.job_start pty must be a boolean")
    rows = arguments.get("pty_rows")
    cols = arguments.get("pty_cols")
    for key, value in (("pty_rows", rows), ("pty_cols", cols)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > 1000
        ):
            raise ValueError(f"shell.job_start {key} must be an integer between 1 and 1000")
    raw = arguments.get("pty_raw", False)
    if raw is None:
        raw = False
    if not isinstance(raw, bool):
        raise ValueError("shell.job_start pty_raw must be a boolean")
    if not raw_pty and (rows is not None or cols is not None or raw):
        raise ValueError("shell.job_start pty_rows/pty_cols/pty_raw require pty=True")
    return raw_pty, rows, cols, raw


def _parse_job_pty(arguments: Mapping[str, Any]) -> bool:
    return _parse_job_pty_options(arguments)[0]


def _parse_job_input_data(arguments: Mapping[str, Any]) -> str:
    raw = arguments.get("data", "")
    if raw is None:
        raw = ""
    if not isinstance(raw, str):
        raise ValueError("shell.job_input data must be a UTF-8 string")
    try:
        validated = validate_sandbox_stdin(raw)
    except ValueError as error:
        raise ValueError(f"shell.job_input {error}") from error
    assert validated is not None
    return validated


def _parse_job_id(arguments: Mapping[str, Any]) -> str:
    raw = arguments.get("job_id", arguments.get("id"))
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("shell job tool requires non-empty job_id")
    if not _JOB_ID_RE.fullmatch(raw.strip()):
        raise ValueError("shell job_id is invalid")
    return raw.strip()


def _parse_required_pty_dimension(arguments: Mapping[str, Any], key: str) -> int:
    raw = arguments.get(key)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1 or raw > 1000:
        raise ValueError(f"shell.job_resize {key} must be an integer between 1 and 1000")
    return raw


def _parse_optional_bool_argument(
    arguments: Mapping[str, Any],
    key: str,
    *,
    prefix: str,
) -> bool | None:
    raw = arguments.get(key)
    if raw is None:
        return None
    if not isinstance(raw, bool):
        raise ValueError(f"{prefix} {key} must be a boolean")
    return raw


def _build_jobs_manifest() -> ToolManifest:
    start_schema = {
        "type": "object",
        "properties": {
            "description": {"type": "string", "minLength": 1},
            "command": {"type": "string", "minLength": 1},
            "cwd": {"type": "string"},
            "workdir": {"type": "string"},
            "timeout": {"type": "number", "minimum": 0.01},
            "timeout_s": {"type": "number", "minimum": 0.01},
            "max_output_bytes": {"type": "integer", "minimum": 1},
            "stdin": {
                "type": "string",
                "maxLength": MAX_STDIN_BYTES,
                "description": "Optional UTF-8 stdin string (max 1 MiB)",
            },
            "interactive_stdin": {
                "type": "boolean",
                "description": "Keep stdin open for shell.job_input chunks until EOF",
            },
            "stdin_open": {
                "type": "boolean",
                "description": "Alias for interactive_stdin",
            },
            "pty": {
                "type": "boolean",
                "description": ("Run command with a persistent PTY (helper/control backend)"),
            },
            "pty_rows": {"type": "integer", "minimum": 1, "maximum": 1000},
            "pty_cols": {"type": "integer", "minimum": 1, "maximum": 1000},
            "pty_raw": {"type": "boolean"},
            "sandbox_permissions": {
                "type": "string",
                "enum": ["read-only", "workspace-write", "danger-full-access"],
            },
            "sandbox_mode": {
                "type": "string",
                "enum": ["read-only", "workspace-write", "danger-full-access"],
            },
            "mode": {
                "type": "string",
                "enum": ["read-only", "workspace-write", "danger-full-access"],
            },
            "justification": {"type": "string", "minLength": 1},
        },
        "required": ["command"],
        "additionalProperties": False,
    }
    job_id_schema = {
        "type": "object",
        "properties": {"job_id": {"type": "string", "minLength": 1}},
        "required": ["job_id"],
        "additionalProperties": False,
    }
    input_schema = {
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "minLength": 1},
            "data": {
                "type": "string",
                "maxLength": MAX_STDIN_BYTES,
                "description": "Optional UTF-8 stdin chunk (max 1 MiB)",
            },
            "eof": {
                "type": "boolean",
                "description": "Close stdin after optional data chunk",
            },
        },
        "required": ["job_id"],
        "additionalProperties": False,
    }
    resize_schema = {
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "minLength": 1},
            "rows": {"type": "integer", "minimum": 1, "maximum": 1000},
            "cols": {"type": "integer", "minimum": 1, "maximum": 1000},
        },
        "required": ["job_id", "rows", "cols"],
        "additionalProperties": False,
    }
    termios_schema = {
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "minLength": 1},
            "raw": {"type": "boolean"},
            "echo": {"type": "boolean"},
            "canonical": {"type": "boolean"},
        },
        "required": ["job_id"],
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "minLength": 1},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1},
            "max_bytes": {"type": "integer", "minimum": 1},
        },
        "required": ["job_id"],
        "additionalProperties": False,
    }
    list_schema = {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["running", "completed", "failed", "killed"],
            },
            "limit": {"type": "integer", "minimum": 1},
        },
        "additionalProperties": False,
    }
    return ToolManifest(
        name="shell.jobs",
        description="Background sandboxed shell jobs with optional PTY resize/termios control",
        tools=(
            ToolSpec(
                name="shell.job_start",
                description="Start a background shell job inside sandbox",
                input_schema=start_schema,
                risk=ToolRisk.EXECUTE,
                requires_approval=True,
                scopes=("shell.jobs",),
            ),
            ToolSpec(
                name="shell.job_status",
                description="Get background shell job status",
                input_schema=job_id_schema,
                risk=ToolRisk.EXECUTE,
                requires_approval=True,
                scopes=("shell.jobs",),
            ),
            ToolSpec(
                name="shell.job_input",
                description="Send UTF-8 stdin chunk or EOF to an interactive shell job",
                input_schema=input_schema,
                risk=ToolRisk.EXECUTE,
                requires_approval=True,
                scopes=("shell.jobs",),
            ),
            ToolSpec(
                name="shell.job_resize",
                description="Resize a running PTY shell job (rows/cols via control fd)",
                input_schema=resize_schema,
                risk=ToolRisk.EXECUTE,
                requires_approval=True,
                scopes=("shell.jobs",),
            ),
            ToolSpec(
                name="shell.job_termios",
                description="Change PTY termios flags (raw/echo/canonical) via control fd",
                input_schema=termios_schema,
                risk=ToolRisk.EXECUTE,
                requires_approval=True,
                scopes=("shell.jobs",),
            ),
            ToolSpec(
                name="shell.job_output",
                description="Read bounded background shell job output",
                input_schema=output_schema,
                risk=ToolRisk.EXECUTE,
                requires_approval=True,
                scopes=("shell.jobs",),
            ),
            ToolSpec(
                name="shell.job_kill",
                description="Kill background shell job process group",
                input_schema=job_id_schema,
                risk=ToolRisk.EXECUTE,
                requires_approval=True,
                scopes=("shell.jobs",),
            ),
            ToolSpec(
                name="shell.job_list",
                description="List owner/session visible background shell jobs",
                input_schema=list_schema,
                risk=ToolRisk.EXECUTE,
                requires_approval=True,
                scopes=("shell.jobs",),
            ),
        ),
    )


class ShellJobsTool:
    """Plugin exposing shell.job_* tools over JobManager."""

    manifest = _build_jobs_manifest()

    def __init__(
        self,
        manager: JobManager | None = None,
        *,
        job_manager: JobManager | None = None,
        sandbox: SandboxBackend | None | object = _DEFAULT_SANDBOX,
        root: Path | str | None = None,
        runner: Any | None = None,
        default_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
        default_max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        job_ttl_s: float = DEFAULT_JOB_TTL_S,
        max_jobs: int = DEFAULT_MAX_JOBS,
        clock: Callable[[], datetime] = _clock,
        mode: SandboxMode | str = SandboxMode.WORKSPACE_WRITE,
        sandbox_mode: SandboxMode | str | None = None,
        allow_danger_full_access: bool = False,
        danger_full_access: bool | None = None,
        rlimits: SandboxRlimits | Mapping[str, Any] | None = None,
        ulimits: SandboxRlimits | Mapping[str, Any] | None = None,
    ) -> None:
        if manager is not None and job_manager is not None:
            raise ValueError("pass manager or job_manager, not both")
        selected = manager if manager is not None else job_manager
        if selected is not None:
            self._manager = selected
        else:
            self._manager = JobManager(
                root,
                sandbox=sandbox,
                runner=runner,
                default_timeout_s=default_timeout_s,
                default_max_output_bytes=default_max_output_bytes,
                job_ttl_s=job_ttl_s,
                max_jobs=max_jobs,
                clock=clock,
                mode=mode,
                sandbox_mode=sandbox_mode,
                allow_danger_full_access=allow_danger_full_access,
                danger_full_access=danger_full_access,
                rlimits=rlimits,
                ulimits=ulimits,
            )

    @property
    def manager(self) -> JobManager:
        return self._manager

    @property
    def mode(self) -> SandboxMode:
        return self._manager.mode

    @property
    def sandbox_mode(self) -> SandboxMode:
        return self._manager.mode

    @property
    def allow_danger_full_access(self) -> bool:
        return self._manager.allow_danger_full_access

    @property
    def rlimits(self) -> SandboxRlimits:
        return self._manager.rlimits

    @staticmethod
    def _error(
        call: ToolCall,
        *,
        message: str,
        error_code: str,
        status: ToolResultStatus = ToolResultStatus.OK,
    ) -> ToolResult:
        return ToolResult(
            call_id=call.id,
            name=call.name,
            ok=False,
            error=message,
            error_code=error_code,
            status=status,
        )

    async def call(
        self,
        call: ToolCall | Mapping[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        if isinstance(call, Mapping):
            raw_arguments = dict(call)
            call = ToolCall(
                id=str(raw_arguments.pop("call_id", "call")),
                name=str(raw_arguments.pop("name", "shell.job_status")),
                arguments=raw_arguments,
            )
        arguments = call.arguments
        session_id = context_session_id(context)
        owner = context_owner(context)
        try:
            if call.name == "shell.job_start":
                command = arguments.get("command")
                if not isinstance(command, str) or not command.strip():
                    raise ValueError("shell.job_start requires non-empty command")
                cwd = _validate_cwd_argument(arguments)
                timeout_s = _parse_job_timeout(
                    arguments,
                    self._manager._default_timeout_s,  # noqa: SLF001
                )
                max_output_bytes = _parse_job_max_output(
                    arguments,
                    self._manager._default_max_output_bytes,  # noqa: SLF001
                )
                stdin = _parse_job_stdin(arguments)
                interactive_stdin = _parse_job_interactive_flags(arguments)
                pty, pty_rows, pty_cols, pty_raw = _parse_job_pty_options(arguments)
                mode = resolve_sandbox_mode(
                    default=self._manager.mode,
                    arguments=arguments,
                    context=context,
                )
                started_job = await self._manager.start(
                    session_id,
                    owner,
                    command,
                    cwd=cwd,
                    context_cwd=context.cwd,
                    metadata=context.metadata,
                    timeout_s=timeout_s,
                    max_output_bytes=max_output_bytes,
                    mode=mode,
                    stdin=stdin,
                    interactive_stdin=interactive_stdin,
                    pty=pty,
                    pty_rows=pty_rows,
                    pty_cols=pty_cols,
                    pty_raw=pty_raw,
                )
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    output=started_job.to_dict(),
                )
            if call.name == "shell.job_input":
                job_id = _parse_job_id(arguments)
                data = _parse_job_input_data(arguments)
                raw_eof = arguments.get("eof", False)
                if not isinstance(raw_eof, bool):
                    raise ValueError("shell.job_input eof must be a boolean")
                updated_job = await self._manager.input(
                    session_id,
                    owner,
                    job_id,
                    data,
                    eof=raw_eof,
                )
                if updated_job is None:
                    return self._error(
                        call,
                        message=f"shell job {job_id!r} not found",
                        error_code="not_found",
                    )
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    output=updated_job.to_dict(),
                )
            if call.name == "shell.job_resize":
                job_id = _parse_job_id(arguments)
                rows = _parse_required_pty_dimension(arguments, "rows")
                cols = _parse_required_pty_dimension(arguments, "cols")
                resized_job = await self._manager.resize(
                    session_id,
                    owner,
                    job_id,
                    rows,
                    cols,
                )
                if resized_job is None:
                    return self._error(
                        call,
                        message=f"shell job {job_id!r} not found",
                        error_code="not_found",
                    )
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    output=resized_job.to_dict(),
                )
            if call.name == "shell.job_termios":
                job_id = _parse_job_id(arguments)
                raw = _parse_optional_bool_argument(arguments, "raw", prefix="shell.job_termios")
                echo = _parse_optional_bool_argument(arguments, "echo", prefix="shell.job_termios")
                canonical = _parse_optional_bool_argument(
                    arguments, "canonical", prefix="shell.job_termios"
                )
                if raw is None and echo is None and canonical is None:
                    raise ValueError(
                        "shell.job_termios requires at least one of raw, echo, canonical"
                    )
                updated_job = await self._manager.termios(
                    session_id,
                    owner,
                    job_id,
                    raw=raw,
                    echo=echo,
                    canonical=canonical,
                )
                if updated_job is None:
                    return self._error(
                        call,
                        message=f"shell job {job_id!r} not found",
                        error_code="not_found",
                    )
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    output=updated_job.to_dict(),
                )
            if call.name == "shell.job_status":
                job_id = _parse_job_id(arguments)
                found_job = self._manager.get(session_id, owner, job_id)
                if found_job is None:
                    return self._error(
                        call,
                        message=f"shell job {job_id!r} not found",
                        error_code="not_found",
                    )
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    output=found_job.to_dict(),
                )
            if call.name == "shell.job_output":
                job_id = _parse_job_id(arguments)
                read_job = self._manager.get(session_id, owner, job_id)
                if read_job is None:
                    return self._error(
                        call,
                        message=f"shell job {job_id!r} not found",
                        error_code="not_found",
                    )
                output = read_job.to_dict()
                offset = arguments.get("offset", 0)
                if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                    raise ValueError("shell.job_output offset must be non-negative integer")
                limit = arguments.get("limit", arguments.get("max_bytes"))
                if limit is not None and (
                    isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
                ):
                    raise ValueError("shell.job_output limit must be positive integer")
                if offset or limit is not None:
                    end = None if limit is None else offset + limit
                    output["stdout"] = read_job.stdout[offset:end]
                    output["stderr"] = read_job.stderr[offset:end]
                    output["offset"] = offset
                    output["limit"] = limit
                    if end is not None and (
                        len(read_job.stdout) > end or len(read_job.stderr) > end
                    ):
                        output["truncated"] = True
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    output=output,
                )
            if call.name == "shell.job_kill":
                job_id = _parse_job_id(arguments)
                killed_job = await self._manager.kill(session_id, owner, job_id)
                if killed_job is None:
                    return self._error(
                        call,
                        message=f"shell job {job_id!r} not found",
                        error_code="not_found",
                    )
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    output=killed_job.to_dict(),
                )
            if call.name == "shell.job_list":
                raw_status = arguments.get("status")
                status_filter = None
                if raw_status is not None:
                    if not isinstance(raw_status, str):
                        raise ValueError("shell.job_list status must be a string")
                    status_filter = ShellJobStatus(raw_status)
                raw_limit = arguments.get("limit")
                limit = None
                if raw_limit is not None:
                    limit = _validate_positive_int(
                        raw_limit,
                        what="shell.job_list limit",
                    )
                jobs = self._manager.list(
                    session_id,
                    owner,
                    status_filter=status_filter,
                )
                if limit is not None:
                    jobs = jobs[:limit]
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    output={
                        "jobs": [job.to_dict() for job in jobs],
                        "count": len(jobs),
                    },
                )
            raise ValueError(f"unknown shell job tool {call.name!r}")
        except PermissionError as error:
            return self._error(
                call,
                message=str(error),
                error_code="permission_denied",
            )
        except SandboxDangerFullAccessError as error:
            return self._error(
                call,
                message=str(error),
                error_code="danger_full_access_denied",
            )
        except SandboxUnavailableError as error:
            return self._error(
                call,
                message=f"shell jobs sandbox unavailable: {error}",
                error_code="sandbox_unavailable",
            )
        except ValueError as error:
            return self._error(
                call,
                message=str(error),
                error_code="invalid_arguments",
            )

    async def close(self) -> None:
        await self._manager.close()

    aclose = close
    shutdown = close

    async def __aenter__(self) -> ShellJobsTool:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


ShellJobTool = ShellJobsTool
ShellJobTools = ShellJobsTool
JobTools = ShellJobsTool
JobManagerClass = JobManager

__all__ = [
    "DEFAULT_JOB_TTL_S",
    "DEFAULT_MAX_JOBS",
    "JobId",
    "JobManager",
    "JobManagerClass",
    "JobTools",
    "ShellJob",
    "ShellJobId",
    "ShellJobStatus",
    "ShellJobTool",
    "ShellJobTools",
    "ShellJobsTool",
    "context_owner",
    "context_session_id",
]
