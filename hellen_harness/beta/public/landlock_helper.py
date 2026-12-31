"""Landlock write-only helper for BwrapSandbox.

Invoked as a standalone script inside bubblewrap before the shell command:

    python3 /run/hellen-landlock-helper.py \
        --write-path <workspace-root> --write-path /tmp -- <command...>

It applies a Landlock ABI ruleset that restricts ONLY write/remove/make/
truncate/refer filesystem operations, allowing such operations beneath the
explicitly given write roots and denying them everywhere else.  Read and
execute access are not handled by the ruleset.

Modes:
  --check                 probe Landlock ABI/ruleset availability (exit 0/1)
  --probe -- /bin/true    apply an empty write-only ruleset and exec command
  --write-path PATH ...   allowed write subtree (repeatable)
  -- COMMAND [ARGS...]    command to exec after restrict_self
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

# Linux x86_64 Landlock syscall numbers (uapi asm/unistd_64.h).
SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446
LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1
PR_SET_NO_NEW_PRIVS = 38

# landlock_access_fs flags (uapi linux/landlock.h).
LANDLOCK_ACCESS_FS_EXECUTE = 1 << 0
LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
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

#: Write/remove/make rights supported from ABI 1.
BASE_WRITE_ACCESS_FS = (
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
)
#: Full requested write-only mask (ABI >= 3): includes REFER and TRUNCATE.
WRITE_ACCESS_FS = BASE_WRITE_ACCESS_FS | LANDLOCK_ACCESS_FS_REFER | LANDLOCK_ACCESS_FS_TRUNCATE
#: File-only write access for explicit file targets such as /dev/null.
FILE_WRITE_ACCESS_FS = LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_TRUNCATE

#: Read/execute bits deliberately NOT handled (not restricted).
NON_WRITE_ACCESS_FS = (
    LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR
)


class LandlockError(RuntimeError):
    """Landlock setup failure."""


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    # UAPI struct landlock_path_beneath_attr is packed (u64 + s32 = 12 bytes).
    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


def handled_access_for_abi(abi: int) -> int:
    mask = BASE_WRITE_ACCESS_FS
    if abi >= 2:
        mask |= LANDLOCK_ACCESS_FS_REFER
    if abi >= 3:
        mask |= LANDLOCK_ACCESS_FS_TRUNCATE
    return mask


def _raw_syscall(number: int, *args: object) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return int(libc.syscall(number, *args))


def _errno_message(what: str) -> LandlockError:
    error = ctypes.get_errno()
    return LandlockError(f"{what} failed: {os.strerror(error)} (errno {error})")


def landlock_abi_version(
    syscall: Callable[..., int] | None = None,
) -> int:
    call = syscall or _raw_syscall
    result = int(
        call(
            SYS_LANDLOCK_CREATE_RULESET,
            None,
            0,
            LANDLOCK_CREATE_RULESET_VERSION,
        )
    )
    if result < 0:
        raise _errno_message("landlock_create_ruleset(VERSION)")
    return result


def _set_no_new_privs(libc: Any | None = None) -> None:
    library = libc if libc is not None else ctypes.CDLL(None, use_errno=True)
    prctl = library.prctl
    result = int(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
    if result != 0:
        raise _errno_message("prctl(PR_SET_NO_NEW_PRIVS)")


def apply_landlock_write_only(
    allowed_write_paths: Sequence[str],
    syscall: Callable[..., int] | None = None,
    libc: Any | None = None,
    allowed_write_files: Sequence[str] = (),
) -> int:
    """Restrict writes to allowed paths/files and return the Landlock ABI."""
    call = syscall or _raw_syscall
    abi = landlock_abi_version(call)
    handled = handled_access_for_abi(abi)
    ruleset_attr = _RulesetAttr(handled_access_fs=handled)
    ruleset_fd = int(
        call(
            SYS_LANDLOCK_CREATE_RULESET,
            ctypes.byref(ruleset_attr),
            ctypes.sizeof(ruleset_attr),
            0,
        )
    )
    if ruleset_fd < 0:
        raise _errno_message("landlock_create_ruleset")
    try:
        seen: set[str] = set()
        for raw_path in allowed_write_paths:
            resolved = os.path.abspath(str(raw_path))
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                parent_fd = os.open(
                    resolved,
                    getattr(os, "O_PATH", 0o10000000) | os.O_CLOEXEC,
                )
            except OSError as error:
                raise LandlockError(
                    f"cannot open allowed write path {resolved!r}: {error}"
                ) from error
            try:
                attribute = _PathBeneathAttr(
                    allowed_access=handled,
                    parent_fd=parent_fd,
                )
                result = int(
                    call(
                        SYS_LANDLOCK_ADD_RULE,
                        ruleset_fd,
                        LANDLOCK_RULE_PATH_BENEATH,
                        ctypes.byref(attribute),
                        0,
                    )
                )
                if result != 0:
                    raise _errno_message(f"landlock_add_rule({resolved!r})")
            finally:
                with contextlib.suppress(OSError):
                    os.close(parent_fd)
        for raw_path in allowed_write_files:
            resolved = os.path.abspath(str(raw_path))
            try:
                parent_fd = os.open(
                    resolved,
                    getattr(os, "O_PATH", 0o10000000) | os.O_CLOEXEC,
                )
            except OSError as error:
                raise LandlockError(
                    f"cannot open allowed write file {resolved!r}: {error}"
                ) from error
            try:
                file_access = handled & FILE_WRITE_ACCESS_FS
                if not file_access:
                    raise LandlockError(
                        f"no supported write access rights for allowed file {resolved!r}"
                    )
                attribute = _PathBeneathAttr(
                    allowed_access=file_access,
                    parent_fd=parent_fd,
                )
                result = int(
                    call(
                        SYS_LANDLOCK_ADD_RULE,
                        ruleset_fd,
                        LANDLOCK_RULE_PATH_BENEATH,
                        ctypes.byref(attribute),
                        0,
                    )
                )
                if result != 0:
                    raise _errno_message(f"landlock_add_rule({resolved!r})")
            finally:
                with contextlib.suppress(OSError):
                    os.close(parent_fd)
        _set_no_new_privs(libc)
        result = int(
            call(
                SYS_LANDLOCK_RESTRICT_SELF,
                ruleset_fd,
                0,
            )
        )
        if result != 0:
            raise _errno_message("landlock_restrict_self")
        return abi
    finally:
        with contextlib.suppress(OSError):
            os.close(ruleset_fd)


def _check(syscall: Callable[..., int] | None = None) -> tuple[int, int]:
    call = syscall or _raw_syscall
    abi = landlock_abi_version(call)
    handled = handled_access_for_abi(abi)
    attribute = _RulesetAttr(handled_access_fs=handled)
    ruleset_fd = int(
        call(
            SYS_LANDLOCK_CREATE_RULESET,
            ctypes.byref(attribute),
            ctypes.sizeof(attribute),
            0,
        )
    )
    if ruleset_fd < 0:
        raise _errno_message("landlock_create_ruleset")
    with contextlib.suppress(OSError):
        os.close(ruleset_fd)
    return abi, handled


def main(
    argv: Sequence[str] | None = None,
    *,
    syscall: Callable[..., int] | None = None,
    libc: Any | None = None,
) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    check = False
    probe = False
    allowed: list[str] = []
    allowed_files: list[str] = []
    command: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--check":
            check = True
            index += 1
            continue
        if token == "--probe":
            probe = True
            index += 1
            continue
        if token == "--write-path":
            if index + 1 >= len(args) or not args[index + 1]:
                print("landlock helper: --write-path requires a value", file=sys.stderr)
                return 2
            allowed.append(args[index + 1])
            index += 2
            continue
        if token == "--write-file":
            if index + 1 >= len(args) or not args[index + 1]:
                print("landlock helper: --write-file requires a value", file=sys.stderr)
                return 2
            allowed_files.append(args[index + 1])
            index += 2
            continue
        if token == "--":
            command = args[index + 1 :]
            break
        command = args[index:]
        break
    if check:
        try:
            abi, _mask = _check(syscall)
        except Exception as error:  # noqa: BLE001
            print(f"landlock helper: unavailable: {error}", file=sys.stderr)
            return 1
        print(f"landlock-abi={abi}")
        return 0
    if probe:
        target = command or ["/bin/true"]
        try:
            apply_landlock_write_only((), syscall, libc)
        except Exception as error:  # noqa: BLE001
            print(f"landlock helper: probe failed: {error}", file=sys.stderr)
            return 1
        try:
            os.execvp(target[0], target)
        except OSError as error:
            print(f"landlock helper: exec failed: {error}", file=sys.stderr)
            return 127
    if not command:
        print("landlock helper: command is required", file=sys.stderr)
        return 2
    try:
        apply_landlock_write_only(allowed, syscall, libc, allowed_files)
    except Exception as error:  # noqa: BLE001
        print(f"landlock helper: apply failed: {error}", file=sys.stderr)
        return 1
    try:
        os.execvp(command[0], command)
    except OSError as error:
        print(f"landlock helper: exec failed: {error}", file=sys.stderr)
        return 127
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
