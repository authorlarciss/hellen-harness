"""Product PTY helper for BwrapSandbox (ADR shell/PTY slice).

Runs inside bwrap (or directly in danger mode) and owns a real PTY:

    python3 /run/hellen-pty-helper.py \
        [--control-fd FD] [--rows N] [--cols M] [--raw] -- command [args...]

Responsibilities:
- openpty + initial rows/cols/raw termios;
- child setsid + TIOCSCTTY so command sees a controlling terminal;
- relay stdin <-> PTY master with canonical VEOF EOF semantics (raw/noncanonical
  close/hangup path), relay PTY master -> stdout;
- optional JSON-lines control protocol on a separate fd:
    {"op":"ping"}
    {"op":"resize","rows":R,"cols":C}
    {"op":"termios","raw":bool|null,"echo":bool|null,"canonical":bool|null}
- signal/parent-death cleanup: kill child process group/SIGHUP safely.

No dynamic resize API beyond this helper's control protocol; no termios
get/set DTO beyond the listed options.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import json
import os
import pty
import signal
import struct
import sys
import termios
import threading
import tty
from collections.abc import Sequence
from typing import Any

PR_SET_PDEATHSIG = 1
DEFAULT_ROWS = 24
DEFAULT_COLS = 80
MAX_DIMENSION = 1000
MAX_CONTROL_LINE_BYTES = 64 * 1024


class PtyHelperError(RuntimeError):
    """Fatal helper setup/control error."""


def _prctl(deathsig: int) -> None:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(PR_SET_PDEATHSIG, deathsig, 0, 0, 0)
    except Exception:  # noqa: BLE001 - best effort on non-Linux
        pass


def _validate_dimension(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > MAX_DIMENSION:
        raise PtyHelperError(f"{name} must be an integer between 1 and {MAX_DIMENSION}")
    return value


def _validate_bool_or_none(value: Any, name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise PtyHelperError(f"{name} must be a boolean or null")
    return value


def _set_winsize(fd: int, rows: int, cols: int) -> None:
    rows = _validate_dimension(rows, "rows")
    cols = _validate_dimension(cols, "cols")
    winsize = struct.pack("HHHH", rows, cols, 0, 0)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, winsize)


def _get_winsize(fd: int) -> tuple[int, int]:
    raw = fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\x00" * 8)
    rows, cols, _xpixel, _ypixel = struct.unpack("HHHH", raw)
    return int(rows), int(cols)


def _apply_termios(
    fd: int,
    *,
    initial_attrs: list[Any] | None = None,
    raw: bool | None = None,
    echo: bool | None = None,
    canonical: bool | None = None,
) -> tuple[bool, bool, bool]:
    if raw is True:
        tty.setraw(fd, termios.TCSANOW)
        attrs = termios.tcgetattr(fd)
    elif raw is False and initial_attrs is not None:
        attrs = list(initial_attrs)
    else:
        attrs = termios.tcgetattr(fd)
    if echo is True:
        attrs[3] |= termios.ECHO
    elif echo is False:
        attrs[3] &= ~termios.ECHO
    if canonical is True:
        attrs[3] |= termios.ICANON
    elif canonical is False:
        attrs[3] &= ~termios.ICANON
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    actual = termios.tcgetattr(fd)
    is_raw = not bool(actual[3] & termios.ICANON) and not bool(actual[3] & termios.ECHO)
    return (
        is_raw,
        bool(actual[3] & termios.ECHO),
        bool(actual[3] & termios.ICANON),
    )


class _TerminalState:
    def __init__(self, master_fd: int, initial_attrs: list[Any]) -> None:
        self.master_fd = master_fd
        self.initial_attrs = list(initial_attrs)
        self._lock = threading.Lock()

    def handle(self, request: Any) -> dict[str, Any]:
        if not isinstance(request, dict):
            raise PtyHelperError("control request must be a JSON object")
        op = request.get("op")
        if op == "ping":
            return {"ok": True, "op": "ping", "pong": True}
        if op == "resize":
            rows = _validate_dimension(request.get("rows"), "rows")
            cols = _validate_dimension(request.get("cols"), "cols")
            with self._lock:
                _set_winsize(self.master_fd, rows, cols)
                with contextlib.suppress(OSError, ProcessLookupError):
                    pgrp = os.tcgetpgrp(self.master_fd)
                    if pgrp > 0:
                        os.killpg(pgrp, signal.SIGWINCH)
            actual_rows, actual_cols = _get_winsize(self.master_fd)
            return {
                "ok": True,
                "op": "resize",
                "rows": actual_rows,
                "cols": actual_cols,
            }
        if op == "termios":
            raw = _validate_bool_or_none(request.get("raw"), "raw")
            echo = _validate_bool_or_none(request.get("echo"), "echo")
            canonical = _validate_bool_or_none(request.get("canonical"), "canonical")
            if raw is None and echo is None and canonical is None:
                raise PtyHelperError("termios requires raw, echo or canonical")
            with self._lock:
                actual = _apply_termios(
                    self.master_fd,
                    initial_attrs=self.initial_attrs,
                    raw=raw,
                    echo=echo,
                    canonical=canonical,
                )
            return {
                "ok": True,
                "op": "termios",
                "raw": raw,
                "echo": actual[1],
                "canonical": actual[2],
                "is_raw": actual[0],
            }
        raise PtyHelperError(f"unknown control op {op!r}")


def _control_loop(fd: int, state: _TerminalState, stop: threading.Event) -> None:
    buffer = b""
    while not stop.is_set():
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        buffer += chunk
        if len(buffer) > MAX_CONTROL_LINE_BYTES:
            break
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            if not line.strip():
                continue
            try:
                request = json.loads(line.decode("utf-8"))
                response = state.handle(request)
            except Exception as error:  # noqa: BLE001 - protocol error response
                response = {"ok": False, "error": str(error)}
            try:
                payload = (
                    json.dumps(response, separators=(",", ":"), ensure_ascii=False) + "\n"
                ).encode("utf-8")
                os.write(fd, payload)
            except OSError:
                return


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short write")
        view = view[written:]


def _read_all_stdin(master_fd: int, state: _TerminalState) -> None:
    try:
        while True:
            try:
                data = os.read(0, 65536)
            except OSError:
                data = b""
            if not data:
                break
            _write_all(master_fd, data)
        with state._lock:  # noqa: SLF001
            attrs = termios.tcgetattr(master_fd)
            canonical = bool(attrs[3] & termios.ICANON)
            if canonical:
                cc = attrs[6][termios.VEOF]
                eof_byte = cc if isinstance(cc, int) else ord(cc)
                _write_all(master_fd, bytes([eof_byte & 0xFF]))
            # Noncanonical/raw PTY has no EOF byte; closing stdin only stops
            # the input pump. The command completes naturally or via timeout/kill.
    except (OSError, ValueError):
        return


def _child_exec(
    command: Sequence[str],
    slave_fd: int,
    master_fd: int,
    control_fd: int | None,
) -> None:
    with contextlib.suppress(OSError):
        os.close(master_fd)
    if control_fd is not None:
        with contextlib.suppress(OSError):
            os.close(control_fd)
    os.setsid()
    fcntl.ioctl(slave_fd, termios.TIOCSCTTY, 0)
    os.dup2(slave_fd, 0)
    os.dup2(slave_fd, 1)
    os.dup2(slave_fd, 2)
    if slave_fd > 2:
        with contextlib.suppress(OSError):
            os.close(slave_fd)
    _prctl(signal.SIGKILL)
    try:
        os.execvp(command[0], list(command))
    except BaseException as error:  # noqa: BLE001
        with contextlib.suppress(OSError):
            os.write(2, f"pty helper exec failed: {error}\n".encode())
    os._exit(127)


def _parse_cli(argv: Sequence[str]) -> tuple[dict[str, Any], list[str]]:
    args = list(argv)
    options: dict[str, Any] = {
        "control_fd": None,
        "rows": DEFAULT_ROWS,
        "cols": DEFAULT_COLS,
        "raw": False,
    }
    command: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            command = args[index + 1 :]
            break
        if token == "--raw":
            options["raw"] = True
            index += 1
            continue
        if token in ("--control-fd", "--rows", "--cols"):
            if index + 1 >= len(args):
                raise PtyHelperError(f"{token} requires a value")
            value = args[index + 1]
            index += 2
            if token == "--control-fd":
                try:
                    options["control_fd"] = int(value)
                except ValueError as error:
                    raise PtyHelperError("control-fd must be an integer") from error
            elif token == "--rows":
                options["rows"] = _validate_dimension(int(value), "rows")
            else:
                options["cols"] = _validate_dimension(int(value), "cols")
            continue
        command = args[index:]
        break
    if not command:
        raise PtyHelperError("pty helper requires a command after --")
    return options, command


def main(argv: Sequence[str] | None = None) -> int:
    try:
        options, command = _parse_cli(sys.argv[1:] if argv is None else argv)
        rows = _validate_dimension(options["rows"], "rows")
        cols = _validate_dimension(options["cols"], "cols")
        raw = bool(options["raw"])
        control_fd = options["control_fd"]
        if control_fd is not None:
            if control_fd < 0:
                raise PtyHelperError("control-fd must be non-negative")
            try:
                os.fstat(control_fd)
            except OSError as error:
                raise PtyHelperError(f"invalid control-fd {control_fd}: {error}") from error
    except PtyHelperError as error:
        print(f"pty helper: {error}", file=sys.stderr)
        return 2

    parent_pid = os.getppid()
    _prctl(signal.SIGTERM)
    if os.getppid() != parent_pid:
        return 1

    master_fd = -1
    slave_fd = -1
    child_pid = -1
    try:
        master_fd, slave_fd = pty.openpty()
        baseline_attrs = termios.tcgetattr(slave_fd)
        _set_winsize(slave_fd, rows, cols)
        if raw:
            tty.setraw(slave_fd, termios.TCSANOW)
        initial_attrs = baseline_attrs
        child_pid = os.fork()
        if child_pid == 0:
            _child_exec(command, slave_fd, master_fd, control_fd)
        os.close(slave_fd)
        slave_fd = -1

        def _kill_child(_signum: int, _frame: Any) -> None:
            if child_pid > 0:
                with contextlib.suppress(OSError, ProcessLookupError):
                    os.killpg(child_pid, signal.SIGKILL)
            os._exit(128 + _signum)

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, _kill_child)

        state = _TerminalState(master_fd, initial_attrs)
        stop = threading.Event()
        if control_fd is not None:
            threading.Thread(
                target=_control_loop,
                args=(control_fd, state, stop),
                daemon=True,
            ).start()
        threading.Thread(
            target=_read_all_stdin,
            args=(master_fd, state),
            daemon=True,
        ).start()

        # Relay PTY master -> stdout until slave closes/EOF.
        while True:
            try:
                chunk = os.read(master_fd, 65536)
            except OSError as error:
                if error.errno in (errno.EIO, errno.EBADF):
                    break
                break
            if not chunk:
                break
            try:
                _write_all(1, chunk)
            except OSError:
                break
        try:
            _status = os.waitpid(child_pid, 0)[1]
            exit_code = os.waitstatus_to_exitcode(_status)
        except ChildProcessError:
            exit_code = 1
        stop.set()
        if control_fd is not None:
            with contextlib.suppress(OSError):
                os.close(control_fd)
        with contextlib.suppress(OSError):
            os.close(master_fd)
        return int(exit_code)
    except BaseException as error:  # noqa: BLE001
        if child_pid > 0:
            with contextlib.suppress(OSError, ProcessLookupError):
                os.killpg(child_pid, signal.SIGKILL)
            with contextlib.suppress(OSError):
                os.waitpid(child_pid, 0)
        if slave_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(slave_fd)
        if master_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(master_fd)
        print(f"pty helper: failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
