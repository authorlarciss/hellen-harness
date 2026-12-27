"""Desktop tool family (first slice): window/screen observation + input.

Backend is a protocol; default UnavailableDesktopBackend fails closed. Desktop
outputs are untrusted metadata and are never auto-injected into prompts. Every
sensitive screen/window action is checked against optional allowlists and an
optional consent hook, plus normal ToolSpec approval/scopes in ToolDispatcher.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import fnmatch
import inspect
import math
import os
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

from hellen_storage.psi.contracts.alpha import IBlobStore

from hellen_harness.psi.contracts.alpha import (
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)

DEFAULT_DESKTOP_TIMEOUT_S = 30.0


class DesktopError(RuntimeError):
    """Base desktop adapter error."""


class DesktopUnavailableError(DesktopError):
    error_code = "desktop_unavailable"


class DesktopPolicyError(DesktopError):
    error_code = "permission_denied"


class DesktopSessionError(DesktopError):
    error_code = "handler_error"


@runtime_checkable
class DesktopBackend(Protocol):
    """Backend protocol for desktop window/screen operations."""

    async def ensure_available(self) -> None: ...

    async def list_windows(self, session_id: str) -> Sequence[Mapping[str, Any]]: ...

    async def screenshot(
        self,
        session_id: str,
        *,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> bytes: ...

    async def click(
        self,
        session_id: str,
        x: int,
        y: int,
        *,
        button: str = "left",
        screen: str | None = None,
        window_id: str | None = None,
    ) -> Mapping[str, Any] | None: ...

    async def type_text(
        self,
        session_id: str,
        *,
        text: str,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> Mapping[str, Any] | None: ...

    async def key(
        self,
        session_id: str,
        *,
        key: str,
        modifiers: Sequence[str] = (),
        screen: str | None = None,
        window_id: str | None = None,
    ) -> Mapping[str, Any] | None: ...

    async def abort(self, session_id: str) -> None: ...

    async def close(self) -> None: ...


class UnavailableDesktopBackend:
    """Fail-closed desktop backend used when no desktop integration exists."""

    async def ensure_available(self) -> None:
        raise DesktopUnavailableError("desktop backend is unavailable")

    async def list_windows(self, session_id: str) -> Sequence[Mapping[str, Any]]:
        del session_id
        raise DesktopUnavailableError("desktop backend is unavailable")

    async def screenshot(
        self,
        session_id: str,
        *,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> bytes:
        del session_id, screen, window_id
        raise DesktopUnavailableError("desktop backend is unavailable")

    async def click(
        self,
        session_id: str,
        x: int,
        y: int,
        *,
        button: str = "left",
        screen: str | None = None,
        window_id: str | None = None,
    ) -> Mapping[str, Any] | None:
        del session_id, x, y, button, screen, window_id
        raise DesktopUnavailableError("desktop backend is unavailable")

    async def type_text(
        self,
        session_id: str,
        *,
        text: str,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> Mapping[str, Any] | None:
        del session_id, text, screen, window_id
        raise DesktopUnavailableError("desktop backend is unavailable")

    async def key(
        self,
        session_id: str,
        *,
        key: str,
        modifiers: Sequence[str] = (),
        screen: str | None = None,
        window_id: str | None = None,
    ) -> Mapping[str, Any] | None:
        del session_id, key, modifiers, screen, window_id
        raise DesktopUnavailableError("desktop backend is unavailable")

    async def abort(self, session_id: str) -> None:
        del session_id
        return None

    async def close(self) -> None:
        return None


def _owner_key(context: ToolContext) -> str:
    meta = context.metadata or {}
    raw = meta.get("desktop_owner") or meta.get("owner")
    if raw is not None and str(raw).strip():
        return str(raw)
    actor = context.actor.value if hasattr(context.actor, "value") else str(context.actor)
    session = str(context.session_id) if context.session_id is not None else ""
    return f"{actor}:{session}"


def _normalize_patterns(
    raw: Sequence[str] | str | None,
    *,
    what: str,
) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = (raw,)
    patterns: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"desktop {what} must contain non-empty strings")
        patterns.append(item.strip())
    return tuple(patterns)


def _pattern_matches(pattern: str, value: str) -> bool:
    if pattern == "*":
        return True
    if pattern == value:
        return True
    if any(ch in pattern for ch in "*?[]"):
        return fnmatch.fnmatchcase(value, pattern)
    return False


def _json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return value
    if isinstance(value, bytes | bytearray | memoryview):
        return base64.b64encode(bytes(value)).decode("ascii")
    if isinstance(value, Mapping):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe_value(item) for item in value]
    return str(value)


def _validate_timeout(value: float | None, *, what: str = "timeout") -> float:
    if value is None:
        return DEFAULT_DESKTOP_TIMEOUT_S
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or value <= 0
    ):
        raise ValueError(f"{what} must be positive")
    return float(value)


@dataclass
class _DesktopSessionState:
    session_id: str
    owner: str
    created_at: float
    last_used_at: float


class DesktopTool:
    """Owner-scoped desktop.window/screenshot/input tool family."""

    _SPECS = (
        ToolSpec(
            name="desktop.list_windows",
            description="List visible desktop windows for an owner-scoped session",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "additionalProperties": False,
            },
            risk=ToolRisk.READ,
            requires_approval=False,
            scopes=("desktop.read",),
            metadata={"desktop": True, "untrusted": True, "trusted": False},
        ),
        ToolSpec(
            name="desktop.screenshot",
            description=(
                "Capture a desktop screen/window PNG screenshot as BlobRef "
                "(untrusted image; no base64 in output)"
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "screen": {"type": "string", "minLength": 1},
                    "window": {"type": "string", "minLength": 1},
                    "window_id": {"type": "string", "minLength": 1},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "additionalProperties": False,
            },
            risk=ToolRisk.READ,
            requires_approval=True,
            scopes=("desktop.read",),
            metadata={"desktop": True, "untrusted": True, "trusted": False},
        ),
        ToolSpec(
            name="desktop.click",
            description="Click a screen/window coordinate (desktop input)",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "x": {"type": "integer", "minimum": 0},
                    "y": {"type": "integer", "minimum": 0},
                    "button": {
                        "type": "string",
                        "enum": ["left", "right", "middle"],
                        "default": "left",
                    },
                    "screen": {"type": "string", "minLength": 1},
                    "window": {"type": "string", "minLength": 1},
                    "window_id": {"type": "string", "minLength": 1},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "required": ["x", "y"],
                "additionalProperties": False,
            },
            risk=ToolRisk.EXECUTE,
            requires_approval=True,
            scopes=("desktop.input",),
            metadata={"desktop": True, "untrusted": True, "trusted": False},
        ),
        ToolSpec(
            name="desktop.type",
            description="Type text into the focused desktop screen/window",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "text": {"type": "string"},
                    "screen": {"type": "string", "minLength": 1},
                    "window": {"type": "string", "minLength": 1},
                    "window_id": {"type": "string", "minLength": 1},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
            risk=ToolRisk.EXECUTE,
            requires_approval=True,
            scopes=("desktop.input",),
            metadata={"desktop": True, "untrusted": True, "trusted": False},
        ),
        ToolSpec(
            name="desktop.key",
            description="Press a key (optionally with modifiers) on the desktop",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "key": {"type": "string", "minLength": 1},
                    "modifiers": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "screen": {"type": "string", "minLength": 1},
                    "window": {"type": "string", "minLength": 1},
                    "window_id": {"type": "string", "minLength": 1},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "required": ["key"],
                "additionalProperties": False,
            },
            risk=ToolRisk.EXECUTE,
            requires_approval=True,
            scopes=("desktop.input",),
            metadata={"desktop": True, "untrusted": True, "trusted": False},
        ),
    )

    manifest = ToolManifest(
        name="desktop",
        description=(
            "Owner-scoped desktop window observation and input tools (untrusted desktop data)"
        ),
        tools=_SPECS,
    )

    def __init__(
        self,
        backend: DesktopBackend | None = None,
        *,
        blob_store: IBlobStore | None = None,
        allowed_windows: Sequence[str] | None = None,
        window_allowlist: Sequence[str] | None = None,
        allowed_screens: Sequence[str] | None = None,
        screen_allowlist: Sequence[str] | None = None,
        consent_hook: Callable[..., Any] | None = None,
        consent_provider: Callable[..., Any] | None = None,
        timeout_s: float = DEFAULT_DESKTOP_TIMEOUT_S,
        session_ttl_s: float | None = None,
        max_sessions: int = 8,
    ) -> None:
        self._backend: DesktopBackend = backend or UnavailableDesktopBackend()
        self._blob_store = blob_store
        if allowed_windows is not None and window_allowlist is not None:
            raise ValueError("pass allowed_windows or window_allowlist, not both")
        if allowed_screens is not None and screen_allowlist is not None:
            raise ValueError("pass allowed_screens or screen_allowlist, not both")
        if consent_hook is not None and consent_provider is not None:
            raise ValueError("pass consent_hook or consent_provider, not both")
        raw_windows = (
            allowed_windows
            if allowed_windows is not None
            else window_allowlist
            if window_allowlist is not None
            else getattr(self._backend, "allowed_windows", None)
        )
        raw_screens = (
            allowed_screens
            if allowed_screens is not None
            else screen_allowlist
            if screen_allowlist is not None
            else getattr(self._backend, "allowed_screens", None)
        )
        self._allowed_windows = _normalize_patterns(raw_windows, what="window allowlist")
        self._allowed_screens = _normalize_patterns(raw_screens, what="screen allowlist")
        self._consent_hook = (
            consent_hook
            if consent_hook is not None
            else consent_provider
            if consent_provider is not None
            else getattr(self._backend, "consent_hook", None)
            or getattr(self._backend, "request_consent", None)
        )
        self._timeout_s = _validate_timeout(timeout_s, what="desktop timeout_s")
        if session_ttl_s is not None and (
            isinstance(session_ttl_s, bool)
            or not isinstance(session_ttl_s, (int, float))
            or not math.isfinite(float(session_ttl_s))
            or session_ttl_s <= 0
        ):
            raise ValueError("desktop session_ttl_s must be positive or None")
        self._session_ttl_s = None if session_ttl_s is None else float(session_ttl_s)
        if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or max_sessions < 1:
            raise ValueError("desktop max_sessions must be positive")
        self._max_sessions = max_sessions
        self._sessions: dict[str, _DesktopSessionState] = {}
        self._last_session_by_owner: dict[str, str] = {}
        self._closed = False

    @property
    def backend(self) -> DesktopBackend:
        return self._backend

    @property
    def sessions(self) -> tuple[str, ...]:
        return tuple(sorted(self._sessions))

    @property
    def allowed_windows(self) -> tuple[str, ...] | None:
        return self._allowed_windows

    @property
    def allowed_screens(self) -> tuple[str, ...] | None:
        return self._allowed_screens

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    async def call(self, call: ToolCall, context: ToolContext) -> ToolResult:
        action = call.name
        if action not in {spec.name for spec in self._SPECS}:
            raise DesktopError(f"unknown desktop tool {action!r}")
        arguments = dict(call.arguments)
        owner = _owner_key(context)
        try:
            timeout_s = self._effective_timeout(arguments)
        except ValueError:
            raise
        try:
            session_id, newly_created = self._resolve_session(arguments, owner)
        except DesktopPolicyError as error:
            return self._error(
                call,
                "permission_denied",
                str(error),
                status=ToolResultStatus.OK,
            )
        if session_id is None:
            return self._error(
                call,
                "handler_error",
                "desktop session limit exceeded",
                status=ToolResultStatus.OK,
            )
        if self._closed:
            return self._error(
                call,
                "desktop_unavailable",
                "desktop tool is closed",
                status=ToolResultStatus.OK,
            )
        state = self._sessions.get(session_id)
        if state is None or state.owner != owner:
            return self._error(
                call,
                "permission_denied",
                f"desktop session {session_id!r} owner mismatch",
                status=ToolResultStatus.OK,
            )
        state.last_used_at = time.monotonic()
        try:
            target = self._resolve_target(action, arguments)
            if action == "desktop.list_windows":
                await self._check_consent(action, arguments, context, session_id, target)
            else:
                assert target is not None
                self._enforce_target_allowlist(target)
                await self._check_consent(action, arguments, context, session_id, target)
            async with _AbortOnCancel(self, session_id):
                result = await asyncio.wait_for(
                    self._execute(
                        action,
                        call,
                        arguments,
                        context,
                        session_id,
                        target,
                    ),
                    timeout=timeout_s,
                )
            return result
        except TimeoutError:
            await self._abort_session(session_id)
            return self._error(
                call,
                "timeout",
                f"{action} timeout after {timeout_s:g}s",
                status=ToolResultStatus.UNKNOWN,
            )
        except asyncio.CancelledError:
            await self._abort_session(session_id)
            raise
        except DesktopUnavailableError as error:
            return self._error(
                call,
                "desktop_unavailable",
                str(error),
                status=ToolResultStatus.OK,
            )
        except DesktopPolicyError as error:
            return self._error(
                call,
                "permission_denied",
                str(error),
                status=ToolResultStatus.OK,
            )
        except DesktopSessionError as error:
            return self._error(
                call,
                "handler_error",
                str(error),
                status=ToolResultStatus.UNKNOWN,
            )
        except DesktopError as error:
            return self._error(
                call,
                "handler_error",
                str(error),
                status=ToolResultStatus.UNKNOWN,
            )
        except ValueError:
            if newly_created:
                self._sessions.pop(session_id, None)
            raise
        except Exception as error:  # noqa: BLE001 - backend failure is fail-closed
            return self._error(
                call,
                "handler_error",
                str(error),
                status=ToolResultStatus.UNKNOWN,
            )

    async def _execute(
        self,
        action: str,
        call: ToolCall,
        arguments: Mapping[str, Any],
        context: ToolContext,
        session_id: str,
        target: _DesktopTarget | None,
    ) -> ToolResult:
        del context
        await self._ensure_available()
        if action == "desktop.list_windows":
            raw_windows = await self._call_backend(
                ("list_windows",),
                session_id,
                target=None,
            )
            windows = self._normalize_windows(raw_windows)
            filtered = [item for item in windows if self._window_allowed(item)]
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=True,
                status=ToolResultStatus.OK,
                output={
                    "session_id": session_id,
                    "windows": filtered,
                    "count": len(filtered),
                },
            )
        if target is None:
            raise DesktopSessionError("desktop target is missing")
        if action == "desktop.screenshot":
            if self._blob_store is None:
                return self._error(
                    call,
                    "handler_error",
                    "desktop.screenshot requires blob_store",
                    status=ToolResultStatus.OK,
                )
            raw = await self._call_backend(
                ("screenshot", "capture_screen"),
                session_id,
                target=target,
            )
            if isinstance(raw, bytearray):
                data = bytes(raw)
            elif isinstance(raw, bytes):
                data = raw
            else:
                raise DesktopSessionError("desktop screenshot must return bytes")
            blob_ref = await self._blob_store.put(data, "image/png")
            output: dict[str, Any] = {
                "session_id": session_id,
                "blob_ref": {
                    "sha256": blob_ref.sha256,
                    "media_type": blob_ref.media_type,
                    "size": blob_ref.size,
                },
                "sha256": blob_ref.sha256,
                "media_type": blob_ref.media_type,
                "size": blob_ref.size,
                "uri": f"blob://{blob_ref.sha256}",
                "bytes": blob_ref.size,
                "target_kind": target.kind,
                "screen": target.screen if target.kind == "screen" else None,
                "window_id": target.window_id if target.kind == "window" else None,
            }
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=True,
                status=ToolResultStatus.OK,
                output=output,
            )
        if action == "desktop.click":
            x = arguments.get("x")
            y = arguments.get("y")
            if isinstance(x, bool) or not isinstance(x, int) or x < 0:
                raise ValueError("desktop.click x must be a non-negative integer")
            if isinstance(y, bool) or not isinstance(y, int) or y < 0:
                raise ValueError("desktop.click y must be a non-negative integer")
            button = arguments.get("button", "left")
            if button not in {"left", "right", "middle"}:
                raise ValueError("desktop.click button must be left/right/middle")
            raw = await self._call_backend(
                ("click",),
                session_id,
                target=target,
                extra={"x": x, "y": y, "button": button},
            )
            output = self._normalize_action_output("clicked", session_id, report=raw, target=target)
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=True,
                status=ToolResultStatus.OK,
                output=output,
            )
        if action == "desktop.type":
            text = arguments.get("text")
            if not isinstance(text, str):
                raise ValueError("desktop.type requires string text")
            raw = await self._call_backend(
                ("type_text", "type"),
                session_id,
                target=target,
                extra={"text": text},
            )
            output = self._normalize_action_output("typed", session_id, report=raw, target=target)
            output["characters"] = len(text)
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=True,
                status=ToolResultStatus.OK,
                output=output,
            )
        if action == "desktop.key":
            key = arguments.get("key")
            if not isinstance(key, str) or not key.strip():
                raise ValueError("desktop.key requires non-empty string key")
            raw_modifiers = arguments.get("modifiers", ())
            if isinstance(raw_modifiers, str):
                raw_modifiers = (raw_modifiers,)
            if not isinstance(raw_modifiers, Sequence):
                raise ValueError("desktop.key modifiers must be an array of strings")
            modifiers: list[str] = []
            for item in raw_modifiers:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("desktop.key modifiers must contain non-empty strings")
                modifiers.append(item.strip())
            raw = await self._call_backend(
                ("key", "press_key"),
                session_id,
                target=target,
                extra={"key": key.strip(), "modifiers": tuple(modifiers)},
            )
            output = self._normalize_action_output("pressed", session_id, report=raw, target=target)
            output["key"] = key.strip()
            output["modifiers"] = modifiers
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=True,
                status=ToolResultStatus.OK,
                output=output,
            )
        raise DesktopSessionError(f"unsupported desktop action {action!r}")

    async def _ensure_available(self) -> None:
        method = getattr(self._backend, "ensure_available", None)
        if not callable(method):
            return
        try:
            value = method()
            if inspect.isawaitable(value):
                value = await value
        except DesktopUnavailableError:
            raise
        except Exception as error:  # noqa: BLE001
            raise DesktopUnavailableError(f"desktop backend unavailable: {error}") from error
        if value is False:
            raise DesktopUnavailableError("desktop backend is unavailable")

    async def _call_method(
        self,
        method: Callable[..., Any],
        session_id: str,
        *,
        target: _DesktopTarget | None,
        extra: Mapping[str, Any] | None,
    ) -> Any:
        values: dict[str, Any] = {
            "session_id": session_id,
            "session": session_id,
            "sid": session_id,
            "target": target.as_dict() if target is not None else None,
            "target_kind": target.kind if target is not None else None,
            "screen": target.screen if target is not None else None,
            "window": target.window_id if target is not None else None,
            "window_id": target.window_id if target is not None else None,
        }
        if extra:
            values.update(extra)
            if "modifiers" in extra:
                values["keys"] = extra["modifiers"]
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            return method(session_id)
        parameters = list(signature.parameters.values())
        positional_params = [
            item
            for item in parameters
            if item.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_var_kw = any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters)
        has_var_pos = any(item.kind is inspect.Parameter.VAR_POSITIONAL for item in parameters)
        args: list[Any] = []
        used_names: set[str] = set()
        for parameter in positional_params:
            name = parameter.name.lower()
            if name in values:
                args.append(values[name])
                used_names.add(name)
            elif parameter.default is not inspect.Parameter.empty:
                # Leave optional unknown parameters at their defaults; caller
                # may still inspect the session/target via kwargs below.
                continue
            elif not args and target is not None:
                args.append(session_id)
            else:
                raise DesktopSessionError(
                    f"desktop backend parameter {parameter.name!r} is not supported"
                )
        kwargs: dict[str, Any] = {}
        for parameter in parameters:
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
                name = parameter.name.lower()
                if name in values:
                    kwargs[name] = values[name]
                elif parameter.default is inspect.Parameter.empty:
                    raise DesktopSessionError(
                        f"desktop backend keyword {parameter.name!r} is not supported"
                    )
        if has_var_kw:
            for key, val in values.items():
                if key not in used_names and key not in kwargs and val is not None:
                    kwargs[key] = val
        if has_var_pos and target is not None:
            args.append(target.as_dict())
        raw = method(*args, **kwargs)
        if inspect.isawaitable(raw):
            return await raw
        return raw

    async def _call_backend(
        self,
        names: Sequence[str],
        session_id: str,
        *,
        target: _DesktopTarget | None,
        extra: Mapping[str, Any] | None = None,
    ) -> Any:
        method = None
        for name in names:
            candidate = getattr(self._backend, name, None)
            if callable(candidate):
                method = candidate
                break
        if method is None:
            raise DesktopSessionError(f"desktop backend has no {names[0]}() implementation")
        return await self._call_method(
            method,
            session_id,
            target=target,
            extra=extra,
        )

    async def _check_consent(
        self,
        action: str,
        arguments: Mapping[str, Any],
        context: ToolContext,
        session_id: str,
        target: _DesktopTarget | None,
    ) -> None:
        hook = self._consent_hook
        if hook is None:
            return
        request = {
            "action": action,
            "arguments": _json_safe_value(dict(arguments)),
            "context": context,
            "session_id": session_id,
            "target": target.as_dict() if target is not None else None,
        }
        try:
            raw = self._call_consent_hook(
                hook,
                action,
                arguments,
                context,
                session_id,
                target,
                request,
            )
            decision = await raw if inspect.isawaitable(raw) else raw
        except Exception as error:  # noqa: BLE001 - consent fails closed
            raise DesktopPolicyError(f"desktop consent hook failed: {error}") from error
        allowed = False
        reason = "desktop consent denied"
        if isinstance(decision, bool):
            allowed = decision
        elif isinstance(decision, Mapping):
            raw_allowed = decision.get(
                "allowed",
                decision.get("consent", decision.get("approved", False)),
            )
            allowed = raw_allowed is True
            if isinstance(decision.get("reason"), str) and decision["reason"]:
                reason = f"desktop consent denied: {decision['reason']}"
        if not allowed:
            raise DesktopPolicyError(reason)

    @staticmethod
    def _call_consent_hook(
        hook: Callable[..., Any],
        action: str,
        arguments: Mapping[str, Any],
        context: ToolContext,
        session_id: str,
        target: _DesktopTarget | None,
        request: Mapping[str, Any],
    ) -> Any:
        try:
            signature = inspect.signature(hook)
        except (TypeError, ValueError):
            return hook(action, dict(arguments), context)
        parameters = [
            item
            for item in signature.parameters.values()
            if item.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        has_varargs = any(
            item.kind is inspect.Parameter.VAR_POSITIONAL for item in signature.parameters.values()
        )
        has_var_kw = any(
            item.kind is inspect.Parameter.VAR_KEYWORD for item in signature.parameters.values()
        )
        values = {
            "action": action,
            "tool": action,
            "name": action,
            "arguments": dict(arguments),
            "args": dict(arguments),
            "input": dict(arguments),
            "payload": dict(arguments),
            "request": dict(request),
            "req": dict(request),
            "context": context,
            "ctx": context,
            "session_id": session_id,
            "session": session_id,
            "target": target.as_dict() if target is not None else None,
        }
        if has_varargs:
            return hook(action, dict(arguments), context)
        if not parameters:
            return hook()
        args: list[Any] = []
        kwargs: dict[str, Any] = {}
        for parameter in parameters:
            key = parameter.name.lower()
            if key in values:
                value = values[key]
            elif parameter.kind is inspect.Parameter.KEYWORD_ONLY:
                if parameter.default is not inspect.Parameter.empty:
                    continue
                value = dict(request)
            else:
                index = len(args)
                if index == 0:
                    value = action
                elif index == 1:
                    value = dict(arguments)
                else:
                    value = context
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
                kwargs[parameter.name] = value
            else:
                args.append(value)
        if has_var_kw:
            for key, value in values.items():
                if key not in {item.name.lower() for item in parameters}:
                    kwargs[key] = value
        return hook(*args, **kwargs)

    async def _abort_session(self, session_id: str) -> None:
        for name in ("abort", "cancel_action", "cancel"):
            method = getattr(self._backend, name, None)
            if callable(method):
                with contextlib.suppress(Exception):
                    value = self._call_method(
                        method,
                        session_id,
                        target=None,
                        extra=None,
                    )
                    if inspect.isawaitable(value):
                        await value
                return

    def _resolve_session(
        self,
        arguments: Mapping[str, Any],
        owner: str,
    ) -> tuple[str | None, bool]:
        self._cleanup_expired()
        raw_session = arguments.get("session_id")
        if raw_session is not None:
            if not isinstance(raw_session, str) or not raw_session.strip():
                raise ValueError("desktop session_id must be non-empty string")
            session_id = raw_session.strip()
            existing = self._sessions.get(session_id)
            if existing is not None:
                if existing.owner != owner:
                    raise DesktopPolicyError(f"desktop session {session_id!r} owner mismatch")
                return session_id, False
            if len(self._sessions) >= self._max_sessions:
                return None, False
            self._sessions[session_id] = _DesktopSessionState(
                session_id=session_id,
                owner=owner,
                created_at=time.monotonic(),
                last_used_at=time.monotonic(),
            )
            self._last_session_by_owner[owner] = session_id
            return session_id, True
        last = self._last_session_by_owner.get(owner)
        if last is not None and last in self._sessions:
            return last, False
        if len(self._sessions) >= self._max_sessions:
            return None, False
        session_id = f"desktop_{int(time.time() * 1000)}_{len(self._sessions)}"
        self._sessions[session_id] = _DesktopSessionState(
            session_id=session_id,
            owner=owner,
            created_at=time.monotonic(),
            last_used_at=time.monotonic(),
        )
        self._last_session_by_owner[owner] = session_id
        return session_id, True

    def _cleanup_expired(self) -> None:
        if self._session_ttl_s is None:
            return
        now = time.monotonic()
        expired = [
            sid
            for sid, state in self._sessions.items()
            if now - state.last_used_at > self._session_ttl_s
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
            for owner, value in list(self._last_session_by_owner.items()):
                if value == sid:
                    self._last_session_by_owner.pop(owner, None)

    def _effective_timeout(self, arguments: Mapping[str, Any]) -> float:
        values: list[float] = []
        for key in ("timeout", "timeout_s"):
            if key in arguments and arguments[key] is not None:
                value = arguments[key]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or value <= 0
                ):
                    raise ValueError("desktop timeout must be positive")
                values.append(float(value))
        if len(values) > 1:
            raise ValueError("desktop timeout and timeout_s conflict")
        return values[0] if values else self._timeout_s

    def _resolve_target(
        self,
        action: str,
        arguments: Mapping[str, Any],
    ) -> _DesktopTarget | None:
        if action == "desktop.list_windows":
            return None
        raw_screen = arguments.get("screen")
        raw_window = arguments.get("window", arguments.get("window_id"))
        if (
            "window" in arguments
            and "window_id" in arguments
            and arguments["window"] != arguments["window_id"]
        ):
            raise ValueError("desktop window and window_id conflict")
        if raw_screen is not None and raw_window is not None:
            raise ValueError("desktop target accepts screen or window, not both")
        if raw_screen is not None:
            if not isinstance(raw_screen, str) or not raw_screen.strip():
                raise ValueError("desktop screen must be a non-empty string")
            return _DesktopTarget(kind="screen", screen=raw_screen.strip())
        if raw_window is not None:
            if not isinstance(raw_window, str) or not raw_window.strip():
                raise ValueError("desktop window must be a non-empty string")
            return _DesktopTarget(kind="window", window_id=raw_window.strip())
        return _DesktopTarget(kind="screen", screen="primary")

    def _enforce_target_allowlist(self, target: _DesktopTarget) -> None:
        if (
            target.kind == "screen"
            and self._allowed_screens is not None
            and target.screen is not None
        ):
            if not any(
                _pattern_matches(pattern, target.screen) for pattern in self._allowed_screens
            ):
                raise DesktopPolicyError(f"desktop screen is not allowlisted: {target.screen!r}")
            return
        if (
            self._allowed_windows is not None
            and target.window_id is not None
            and not any(
                _pattern_matches(pattern, target.window_id) for pattern in self._allowed_windows
            )
        ):
            raise DesktopPolicyError(f"desktop window is not allowlisted: {target.window_id!r}")

    def _window_allowed(self, window: Mapping[str, Any]) -> bool:
        if self._allowed_windows is None:
            return True
        candidates: list[str] = []
        for key in ("id", "window_id", "name", "title", "app", "class"):
            value = window.get(key)
            if isinstance(value, str) and value:
                candidates.append(value)
        if not candidates:
            return False
        return any(
            _pattern_matches(pattern, value)
            for pattern in self._allowed_windows
            for value in candidates
        )

    @staticmethod
    def _normalize_windows(raw: Any) -> list[dict[str, Any]]:
        if isinstance(raw, Mapping):
            raw_items: Any = raw.get("windows", raw.get("items", ()))
        else:
            raw_items = raw
        if isinstance(raw_items, (str, bytes)) or not isinstance(raw_items, Sequence):
            raise DesktopSessionError("desktop list_windows must return a sequence")
        windows: list[dict[str, Any]] = []
        for item in raw_items:
            if isinstance(item, Mapping):
                windows.append(_json_safe_value(dict(item)))
            else:
                windows.append({"id": str(item)})
        return windows

    @staticmethod
    def _normalize_action_output(
        verb: str,
        session_id: str,
        *,
        report: Any,
        target: _DesktopTarget | None,
    ) -> dict[str, Any]:
        output = dict(report) if isinstance(report, Mapping) else {}
        output = _json_safe_value(output)
        assert isinstance(output, dict)
        output.setdefault("session_id", session_id)
        output.setdefault(verb, True)
        if target is not None:
            output.setdefault("target_kind", target.kind)
            if target.kind == "screen":
                output.setdefault("screen", target.screen)
            else:
                output.setdefault("window_id", target.window_id)
        return output

    async def close(self) -> None:
        if self._closed:
            return
        close_session = getattr(self._backend, "close_session", None)
        if callable(close_session):
            for session_id in list(self._sessions):
                with contextlib.suppress(Exception):
                    value = close_session(session_id)
                    if inspect.isawaitable(value):
                        await value
        self._sessions.clear()
        self._last_session_by_owner.clear()
        close = getattr(self._backend, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                value = close()
                if inspect.isawaitable(value):
                    await value
        self._closed = True

    aclose = close
    shutdown = close

    @staticmethod
    def _error(
        call: ToolCall,
        error_code: str,
        message: str,
        *,
        status: ToolResultStatus,
    ) -> ToolResult:
        return ToolResult(
            call_id=call.id,
            name=call.name,
            ok=False,
            error=message,
            status=status,
            error_code=error_code,
        )


class _XClassHint(ctypes.Structure):
    _fields_ = [("res_name", ctypes.c_void_p), ("res_class", ctypes.c_void_p)]


class X11DesktopBackend:
    """Linux/X11 desktop backend via libX11/libXtst ctypes (+ screenshot tool).

    Native Wayland is not supported; XWayland works when DISPLAY is available.
    macOS/Windows fail closed as unavailable. Screenshots try ImageMagick
    ``import`` first when available and fall back to ffmpeg x11grab on missing
    binary/failure/non-PNG/timeout; both return PNG bytes. ffmpeg x11grab
    captures the root display for the requested DISPLAY (ImageMagick handles
    window-specific targets). All X11/XTest/screenshot errors fail closed.
    """

    _MODIFIER_KEYSYMS = {
        "ctrl": "Control_L",
        "control": "Control_L",
        "shift": "Shift_L",
        "alt": "Alt_L",
        "meta": "Meta_L",
        "super": "Super_L",
        "win": "Super_L",
        "cmd": "Super_L",
    }
    _KEY_ALIASES = {
        "enter": "Return",
        "return": "Return",
        "esc": "Escape",
        "escape": "Escape",
        "tab": "Tab",
        "space": "space",
        "backspace": "BackSpace",
        "delete": "Delete",
        "del": "Delete",
        "insert": "Insert",
        "home": "Home",
        "end": "End",
        "pageup": "Prior",
        "pagedown": "Next",
        "up": "Up",
        "down": "Down",
        "left": "Left",
        "right": "Right",
        "printscreen": "Print",
    }

    def __init__(
        self,
        display: str | None = None,
        *,
        x11_lib: Any | None = None,
        xtst_lib: Any | None = None,
        libx11: Any | None = None,
        libxtst: Any | None = None,
        loader: Callable[[str], Any] | None = None,
        load_library: Callable[[str], Any] | None = None,
        which: Callable[[str], str | None] | None = None,
        runner: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        platform: str | None = None,
        screenshot_timeout_s: float | None = 2.0,
    ) -> None:
        if x11_lib is not None and libx11 is not None:
            raise ValueError("pass x11_lib or libx11, not both")
        if xtst_lib is not None and libxtst is not None:
            raise ValueError("pass xtst_lib or libxtst, not both")
        if loader is not None and load_library is not None:
            raise ValueError("pass loader or load_library, not both")
        self._display_name = display
        self._x11_injected = x11_lib if x11_lib is not None else libx11
        self._xtst_injected = xtst_lib if xtst_lib is not None else libxtst
        self._loader = loader or load_library or ctypes.CDLL
        self._which = which or shutil.which
        self._runner = runner
        self._env = dict(env) if env is not None else dict(os.environ)
        self._platform = platform or sys.platform
        if screenshot_timeout_s is not None and (
            isinstance(screenshot_timeout_s, bool)
            or not isinstance(screenshot_timeout_s, (int, float))
            or not math.isfinite(float(screenshot_timeout_s))
            or screenshot_timeout_s <= 0
        ):
            raise ValueError("X11 screenshot_timeout_s must be positive or None")
        self._screenshot_timeout_s = (
            None if screenshot_timeout_s is None else float(screenshot_timeout_s)
        )
        self._x11: Any | None = None
        self._xtst: Any | None = None
        self._display_handle: Any | None = None
        self._closed = False
        self._bindings: dict[str, dict[str, Any]] = {"x11": {}, "xtst": {}}

    @property
    def display(self) -> str | None:
        raw = self._display_name if self._display_name is not None else self._env.get("DISPLAY")
        if raw is None:
            return None
        return raw.strip() or None

    def _configure_symbol(
        self,
        lib: Any,
        name: str,
        *,
        argtypes: list[Any] | None = None,
        restype: Any = None,
        required: bool = False,
    ) -> Any | None:
        try:
            fn = getattr(lib, name)
        except AttributeError:
            if required:
                raise DesktopUnavailableError(f"X11 library is missing symbol {name}") from None
            return None
        if not callable(fn):
            if required:
                raise DesktopUnavailableError(f"X11 symbol {name} is not callable")
            return None
        if argtypes is not None:
            with contextlib.suppress(AttributeError, TypeError):
                fn.argtypes = argtypes
                fn.restype = restype
        return fn

    def _load_libraries(self) -> None:
        if self._x11 is not None and self._xtst is not None:
            return
        if self._x11_injected is not None:
            x11 = self._x11_injected
        else:
            x11 = None
            errors: list[str] = []
            for name in ("libX11.so.6", "libX11.so"):
                try:
                    x11 = self._loader(name)
                    break
                except OSError as error:
                    errors.append(f"{name}: {error}")
            if x11 is None:
                raise DesktopUnavailableError("libX11 is unavailable: " + "; ".join(errors))
        if self._xtst_injected is not None:
            xtst = self._xtst_injected
        else:
            xtst = None
            errors = []
            for name in ("libXtst.so.6", "libXtst.so"):
                try:
                    xtst = self._loader(name)
                    break
                except OSError as error:
                    errors.append(f"{name}: {error}")
            if xtst is None:
                raise DesktopUnavailableError("libXtst is unavailable: " + "; ".join(errors))
        bindings: dict[str, dict[str, Any]] = {"x11": {}, "xtst": {}}
        disp = ctypes.c_void_p
        ulong = ctypes.c_ulong
        int_type = ctypes.c_int
        uint = ctypes.c_uint
        char_p = ctypes.c_char_p
        x11_specs: dict[str, tuple[list[Any] | None, Any, bool]] = {
            "XOpenDisplay": ([char_p], disp, True),
            "XCloseDisplay": ([disp], int_type, True),
            "XDefaultRootWindow": ([disp], ulong, True),
            "XQueryTree": (
                [
                    disp,
                    ulong,
                    ctypes.POINTER(ulong),
                    ctypes.POINTER(ulong),
                    ctypes.POINTER(ctypes.POINTER(ulong)),
                    ctypes.POINTER(uint),
                ],
                int_type,
                True,
            ),
            "XFree": ([disp], int_type, True),
            "XGetGeometry": (
                [
                    disp,
                    ulong,
                    ctypes.POINTER(ulong),
                    ctypes.POINTER(int_type),
                    ctypes.POINTER(int_type),
                    ctypes.POINTER(uint),
                    ctypes.POINTER(uint),
                    ctypes.POINTER(uint),
                    ctypes.POINTER(uint),
                ],
                int_type,
                False,
            ),
            "XFetchName": (
                [disp, ulong, ctypes.POINTER(disp)],
                int_type,
                False,
            ),
            "XGetClassHint": ([disp, ulong, ctypes.POINTER(_XClassHint)], int_type, False),
            "XFlush": ([disp], int_type, False),
            "XSync": ([disp, int_type], int_type, False),
            "XStringToKeysym": ([char_p], ulong, False),
            "XKeysymToKeycode": ([disp, ulong], ctypes.c_ubyte, False),
            "XSetInputFocus": ([disp, ulong, int_type, ulong], int_type, False),
            "XRaiseWindow": ([disp, ulong], int_type, False),
            "XGetInputFocus": (
                [disp, ctypes.POINTER(ulong), ctypes.POINTER(int_type)],
                int_type,
                False,
            ),
            "XDefaultScreen": ([disp], int_type, False),
        }
        for name, (argtypes, restype, required) in x11_specs.items():
            fn = self._configure_symbol(
                x11,
                name,
                argtypes=argtypes,
                restype=restype,
                required=required,
            )
            if fn is not None:
                bindings["x11"][name] = fn
        xtst_specs: dict[str, tuple[list[Any] | None, Any, bool]] = {
            "XTestFakeMotionEvent": ([disp, int_type, int_type, int_type, ulong], int_type, False),
            "XTestFakeButtonEvent": ([disp, uint, int_type, ulong], int_type, False),
            "XTestFakeKeyEvent": ([disp, uint, int_type, ulong], int_type, False),
        }
        for name, (argtypes, restype, required) in xtst_specs.items():
            fn = self._configure_symbol(
                xtst,
                name,
                argtypes=argtypes,
                restype=restype,
                required=required,
            )
            if fn is not None:
                bindings["xtst"][name] = fn
        self._x11 = x11
        self._xtst = xtst
        self._bindings = bindings

    def _x11_fn(self, name: str) -> Callable[..., Any]:
        fn = self._bindings.get("x11", {}).get(name)
        if not callable(fn):
            raise DesktopUnavailableError(f"X11 symbol {name} is unavailable")
        return cast(Callable[..., Any], fn)

    def _xtst_fn(self, name: str) -> Callable[..., Any]:
        fn = self._bindings.get("xtst", {}).get(name)
        if not callable(fn):
            raise DesktopUnavailableError(f"XTest symbol {name} is unavailable")
        return cast(Callable[..., Any], fn)

    def _x11_optional(self, name: str) -> Callable[..., Any] | None:
        fn = self._bindings.get("x11", {}).get(name)
        return fn if callable(fn) else None

    async def ensure_available(self) -> None:
        await self._ensure_ready()

    async def _ensure_ready(self) -> None:
        if self._closed:
            raise DesktopUnavailableError("X11 desktop backend is closed")
        if self._display_handle is not None:
            return
        if not self._platform.startswith("linux"):
            raise DesktopUnavailableError(
                f"X11 desktop backend is only available on Linux (platform={self._platform})"
            )
        display = self.display
        if display is None:
            wayland = self._env.get("WAYLAND_DISPLAY")
            if wayland:
                raise DesktopUnavailableError(
                    "X11 desktop backend requires DISPLAY (native Wayland unsupported; "
                    "XWayland DISPLAY works)"
                )
            raise DesktopUnavailableError("X11 desktop backend requires DISPLAY")
        self._load_libraries()
        try:
            handle = self._x11_fn("XOpenDisplay")(display.encode("utf-8"))
        except DesktopError:
            raise
        except Exception as error:  # noqa: BLE001
            raise DesktopUnavailableError(f"X11 display open failed: {error}") from error
        if not handle:
            raise DesktopUnavailableError(f"X11 display is unavailable: {display!r}")
        self._display_handle = handle

    def _display_value(self) -> Any:
        if self._display_handle is None:
            raise DesktopUnavailableError("X11 display is not open")
        return self._display_handle

    def _root_window(self, display: Any) -> int:
        return int(self._x11_fn("XDefaultRootWindow")(display))

    def _query_window_children(self, display: Any, window: int) -> list[int]:
        root_return = ctypes.c_ulong()
        parent_return = ctypes.c_ulong()
        children = ctypes.POINTER(ctypes.c_ulong)()
        nchildren = ctypes.c_uint()
        try:
            ok = self._x11_fn("XQueryTree")(
                display,
                window,
                ctypes.byref(root_return),
                ctypes.byref(parent_return),
                ctypes.byref(children),
                ctypes.byref(nchildren),
            )
        except DesktopError:
            raise
        except Exception as error:  # noqa: BLE001
            raise DesktopSessionError(f"X11 XQueryTree failed: {error}") from error
        if not ok:
            raise DesktopSessionError("X11 XQueryTree failed")
        try:
            return [int(children[index]) for index in range(int(nchildren.value))]
        finally:
            if children:
                with contextlib.suppress(Exception):
                    self._x11_fn("XFree")(ctypes.cast(children, ctypes.c_void_p))

    def _fetch_window_title(self, display: Any, window: int) -> str:
        fn = self._x11_optional("XFetchName")
        if fn is None:
            return ""
        name_ptr = ctypes.c_void_p()
        try:
            ok = fn(display, window, ctypes.byref(name_ptr))
        except Exception:  # noqa: BLE001 - malformed X11 window title
            return ""
        try:
            if not ok or not name_ptr.value:
                return ""
            return ctypes.string_at(name_ptr.value).decode("utf-8", "replace")
        finally:
            if name_ptr.value:
                with contextlib.suppress(Exception):
                    self._x11_fn("XFree")(name_ptr)

    def _fetch_window_class(self, display: Any, window: int) -> str:
        fn = self._x11_optional("XGetClassHint")
        if fn is None:
            return ""
        hint = _XClassHint()
        try:
            ok = fn(display, window, ctypes.byref(hint))
        except Exception:  # noqa: BLE001 - malformed X11 class hint
            return ""
        if not ok:
            return ""
        try:
            res_name = (
                ctypes.string_at(hint.res_name).decode("utf-8", "replace") if hint.res_name else ""
            )
            res_class = (
                ctypes.string_at(hint.res_class).decode("utf-8", "replace")
                if hint.res_class
                else ""
            )
            return res_class or res_name
        finally:
            for ptr in (hint.res_name, hint.res_class):
                if ptr:
                    with contextlib.suppress(Exception):
                        self._x11_fn("XFree")(ctypes.c_void_p(ptr))

    def _fetch_window_geometry(
        self,
        display: Any,
        window: int,
    ) -> tuple[int, int, int, int] | None:
        fn = self._x11_optional("XGetGeometry")
        if fn is None:
            return None
        root_return = ctypes.c_ulong()
        x = ctypes.c_int()
        y = ctypes.c_int()
        width = ctypes.c_uint()
        height = ctypes.c_uint()
        border = ctypes.c_uint()
        depth = ctypes.c_uint()
        try:
            ok = fn(
                display,
                window,
                ctypes.byref(root_return),
                ctypes.byref(x),
                ctypes.byref(y),
                ctypes.byref(width),
                ctypes.byref(height),
                ctypes.byref(border),
                ctypes.byref(depth),
            )
        except Exception:  # noqa: BLE001 - skipped/unreadable window
            return None
        if not ok:
            return None
        return int(x.value), int(y.value), int(width.value), int(height.value)

    def _parse_xid(self, value: str | int) -> int:
        if isinstance(value, bool):
            raise DesktopSessionError("X11 window id must be an integer or hex string")
        if isinstance(value, int):
            if value < 0:
                raise DesktopSessionError("X11 window id must be non-negative")
            return value
        if not isinstance(value, str) or not value.strip():
            raise DesktopSessionError("X11 window id must be non-empty")
        try:
            parsed = int(value.strip(), 0)
        except ValueError as error:
            raise DesktopSessionError(f"invalid X11 window id: {value!r}") from error
        if parsed < 0:
            raise DesktopSessionError("X11 window id must be non-negative")
        return parsed

    @staticmethod
    def _window_id_text(window: int) -> str:
        return f"0x{window:x}"

    @staticmethod
    def _matches_pattern(pattern: str, value: str) -> bool:
        if pattern == "*":
            return True
        if pattern == value:
            return True
        if any(ch in pattern for ch in "*?[]"):
            return fnmatch.fnmatchcase(value, pattern)
        return pattern.lower() in value.lower()

    def _matches_filters(
        self,
        window: Mapping[str, Any],
        filters: Mapping[str, Any] | None,
    ) -> bool:
        if not filters:
            return True
        for key, raw_expected in filters.items():
            if raw_expected is None:
                continue
            if key in {"id", "window_id", "xid"}:
                if str(raw_expected).lower() not in {
                    str(window.get("id", "")).lower(),
                    str(window.get("window_id", "")).lower(),
                    str(window.get("xid", "")).lower(),
                }:
                    return False
            elif key in {"title", "title_contains", "title_pattern"}:
                if not self._matches_pattern(str(raw_expected), str(window.get("title", ""))):
                    return False
            elif key in {"class", "class_name", "app", "app_class"}:
                value = str(window.get("class", window.get("class_name", "")))
                if not self._matches_pattern(str(raw_expected), value):
                    return False
            elif key == "min_width":
                if int(window.get("width", 0)) < int(raw_expected):
                    return False
            elif key == "min_height":
                if int(window.get("height", 0)) < int(raw_expected):
                    return False
            elif key in {"width", "height", "x", "y"} and int(window.get(key, 0)) != int(
                raw_expected
            ):
                return False
        return True

    async def list_windows(
        self,
        session_id: str,
        *,
        filters: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        del session_id
        await self._ensure_ready()
        display = self._display_value()
        root = self._root_window(display)
        try:
            children = self._query_window_children(display, root)
        except DesktopError:
            raise
        except Exception as error:  # noqa: BLE001
            raise DesktopSessionError(f"X11 list windows failed: {error}") from error
        windows: list[dict[str, Any]] = []
        for child in children:
            if child == root:
                continue
            geometry = self._fetch_window_geometry(display, child)
            if geometry is None:
                continue
            x, y, width, height = geometry
            if width <= 0 or height <= 0:
                continue
            title = self._fetch_window_title(display, child)
            class_name = self._fetch_window_class(display, child)
            window_id = self._window_id_text(child)
            info: dict[str, Any] = {
                "id": window_id,
                "window_id": window_id,
                "xid": child,
                "title": title,
                "class": class_name,
                "class_name": class_name,
                "app": class_name,
                "geometry": {"x": x, "y": y, "width": width, "height": height},
                "x": x,
                "y": y,
                "width": width,
                "height": height,
            }
            if self._matches_filters(info, filters):
                windows.append(info)
        return windows

    def _focus_symbols_available(self) -> bool:
        return (
            self._x11_optional("XSetInputFocus") is not None
            and self._x11_optional("XRaiseWindow") is not None
        )

    def _focus_window_id(self, window_id: int) -> None:
        display = self._display_value()
        set_focus = self._x11_optional("XSetInputFocus")
        raise_window = self._x11_optional("XRaiseWindow")
        if set_focus is None or raise_window is None:
            raise DesktopUnavailableError("X11 focus API is unavailable")
        try:
            raise_window(display, window_id)
            set_focus(display, window_id, 2, 0)
            self._flush_display()
        except DesktopError:
            raise
        except Exception as error:  # noqa: BLE001
            raise DesktopSessionError(f"X11 focus failed: {error}") from error

    async def focus_window(self, window_id: str | int) -> dict[str, Any]:
        await self._ensure_ready()
        parsed = self._parse_xid(window_id)
        self._focus_window_id(parsed)
        return {"focused": True, "window_id": self._window_id_text(parsed)}

    def _get_active_window_id(self) -> int | None:
        display = self._display_value()
        get_focus = self._x11_optional("XGetInputFocus")
        if get_focus is None:
            raise DesktopUnavailableError("X11 active-window API is unavailable")
        focus = ctypes.c_ulong()
        revert = ctypes.c_int()
        try:
            get_focus(display, ctypes.byref(focus), ctypes.byref(revert))
        except DesktopError:
            raise
        except Exception as error:  # noqa: BLE001
            raise DesktopSessionError(f"X11 active window query failed: {error}") from error
        value = int(focus.value)
        if value in {0, 1}:
            return None
        return value

    async def active_window(self, session_id: str | None = None) -> str | None:
        del session_id
        await self._ensure_ready()
        value = self._get_active_window_id()
        if value in {None, 0, 1}:
            return None
        return self._window_id_text(value)

    get_active_window = active_window

    def _flush_display(self) -> None:
        display = self._display_value()
        sync = self._x11_optional("XSync")
        flush = self._x11_optional("XFlush")
        try:
            if sync is not None:
                sync(display, 0)
            elif flush is not None:
                flush(display)
        except Exception:  # noqa: BLE001 - best-effort flush; next X call fails closed
            return

    def _keycode_for_keysym(self, keysym_name: str) -> int:
        display = self._display_value()
        to_keysym = (
            self._x11_fn("XStringToKeysym") if self._x11_optional("XStringToKeysym") else None
        )
        if to_keysym is None:
            raise DesktopUnavailableError("X11 key mapping API is unavailable")
        to_keycode = self._x11_optional("XKeysymToKeycode")
        if to_keycode is None:
            raise DesktopUnavailableError("X11 key mapping API is unavailable")
        try:
            keysym = to_keysym(keysym_name.encode("utf-8"))
            if not keysym:
                raise DesktopSessionError(f"unsupported X11 key: {keysym_name!r}")
            keycode = int(to_keycode(display, keysym))
        except DesktopError:
            raise
        except Exception as error:  # noqa: BLE001
            raise DesktopSessionError(f"X11 key mapping failed: {error}") from error
        if keycode <= 0:
            raise DesktopSessionError(f"X11 key has no keycode: {keysym_name!r}")
        return keycode

    def _key_keysym_name(self, key: str) -> str:
        lowered = key.strip().lower()
        if lowered in self._KEY_ALIASES:
            return self._KEY_ALIASES[lowered]
        if len(key) == 1:
            return key
        if key.startswith("F") and key[1:].isdigit():
            return key
        for prefix in ("0x", "0X"):
            if key.startswith(prefix):
                return key
        return key

    def _modifier_keysym_names(self, modifiers: Sequence[str]) -> list[str]:
        names: list[str] = []
        for item in modifiers:
            if not isinstance(item, str) or not item.strip():
                raise DesktopSessionError("X11 modifiers must contain non-empty strings")
            lowered = item.strip().lower()
            mapped = self._MODIFIER_KEYSYMS.get(lowered, self._key_keysym_name(item.strip()))
            names.append(mapped)
        return names

    def _fake_key_event(self, keycode: int, *, press: bool) -> None:
        display = self._display_value()
        fake = self._xtst_fn("XTestFakeKeyEvent")
        try:
            ok = fake(display, keycode, 1 if press else 0, 0)
        except DesktopError:
            raise
        except Exception as error:  # noqa: BLE001
            raise DesktopSessionError(f"XTest key event failed: {error}") from error
        if ok == 0:
            raise DesktopSessionError("XTestFakeKeyEvent failed")

    def _send_click_events(self, x: int, y: int, button: str) -> None:
        display = self._display_value()
        button_codes = {"left": 1, "middle": 2, "right": 3}
        code = button_codes.get(button)
        if code is None:
            raise DesktopSessionError(f"unsupported X11 mouse button: {button!r}")
        screen_fn = self._x11_optional("XDefaultScreen")
        screen = int(screen_fn(display)) if screen_fn is not None else 0
        motion = self._xtst_fn("XTestFakeMotionEvent")
        button_fn = self._xtst_fn("XTestFakeButtonEvent")
        try:
            result = motion(display, screen, int(x), int(y), 0)
            if result == 0:
                raise DesktopSessionError("XTestFakeMotionEvent failed")
            result = button_fn(display, code, 1, 0)
            if result == 0:
                raise DesktopSessionError("XTestFakeButtonEvent press failed")
            result = button_fn(display, code, 0, 0)
            if result == 0:
                raise DesktopSessionError("XTestFakeButtonEvent release failed")
        except DesktopError:
            raise
        except Exception as error:  # noqa: BLE001
            raise DesktopSessionError(f"XTest click failed: {error}") from error
        self._flush_display()

    def _send_text_events(self, text: str) -> None:
        for char in text:
            if char == "\n":
                key_name = "Return"
                shift = False
            elif char == "	":
                key_name = "Tab"
                shift = False
            elif char == " ":
                key_name = "space"
                shift = False
            else:
                key_name = char
                shift = char.isupper() or char in '~!@#$%^&*()_+{}|:"<>?'
            keycode = self._keycode_for_keysym(key_name)
            shift_code: int | None = None
            if shift:
                shift_code = self._keycode_for_keysym("Shift_L")
            try:
                if shift_code is not None:
                    self._fake_key_event(shift_code, press=True)
                self._fake_key_event(keycode, press=True)
                self._fake_key_event(keycode, press=False)
                if shift_code is not None:
                    self._fake_key_event(shift_code, press=False)
            except DesktopError:
                raise
        self._flush_display()

    def _send_key_events(self, key: str, modifiers: Sequence[str]) -> None:
        key_name = self._key_keysym_name(key)
        keycode = self._keycode_for_keysym(key_name)
        modifier_codes = [
            self._keycode_for_keysym(name) for name in self._modifier_keysym_names(modifiers)
        ]
        try:
            for code in modifier_codes:
                self._fake_key_event(code, press=True)
            self._fake_key_event(keycode, press=True)
            self._fake_key_event(keycode, press=False)
            for code in reversed(modifier_codes):
                self._fake_key_event(code, press=False)
        except DesktopError:
            raise
        self._flush_display()

    async def _focus_target(self, window_id: str | None) -> None:
        if window_id is None:
            return
        parsed = self._parse_xid(window_id)
        if self._focus_symbols_available():
            self._focus_window_id(parsed)

    async def _call_input_focus(self, window_id: str | None) -> None:
        await self._focus_target(window_id)

    async def click(
        self,
        session_id: str,
        x: int,
        y: int,
        *,
        button: str = "left",
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        del session_id, screen
        await self._ensure_ready()
        if isinstance(x, bool) or not isinstance(x, int) or x < 0:
            raise DesktopSessionError("X11 click x must be non-negative integer")
        if isinstance(y, bool) or not isinstance(y, int) or y < 0:
            raise DesktopSessionError("X11 click y must be non-negative integer")
        if button not in {"left", "middle", "right"}:
            raise DesktopSessionError("X11 click button must be left/middle/right")
        await self._focus_target(window_id)
        self._send_click_events(x, y, button)
        return {"clicked": True, "x": x, "y": y, "button": button}

    async def type_text(
        self,
        session_id: str,
        *,
        text: str,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        del session_id, screen
        await self._ensure_ready()
        if not isinstance(text, str):
            raise DesktopSessionError("X11 type requires string text")
        await self._focus_target(window_id)
        self._send_text_events(text)
        return {"typed": True, "characters": len(text)}

    async def key(
        self,
        session_id: str,
        *,
        key: str,
        modifiers: Sequence[str] = (),
        screen: str | None = None,
        window_id: str | None = None,
    ) -> dict[str, Any]:
        del session_id, screen
        await self._ensure_ready()
        if not isinstance(key, str) or not key.strip():
            raise DesktopSessionError("X11 key requires non-empty string")
        await self._focus_target(window_id)
        self._send_key_events(key.strip(), modifiers)
        return {
            "pressed": True,
            "key": key.strip(),
            "modifiers": list(modifiers),
        }

    def _import_binary(self) -> str:
        path = self._which("import")
        if not path:
            raise DesktopUnavailableError("ImageMagick 'import' is unavailable for X11 screenshots")
        return path

    def _ffmpeg_binary(self) -> str:
        path = self._which("ffmpeg")
        if not path:
            raise DesktopUnavailableError("ffmpeg is unavailable for X11 x11grab screenshots")
        return path

    def _screenshot_argv(self, window_id: str | None) -> list[str]:
        display = self.display or ":0"
        target = window_id if window_id is not None else "root"
        return [
            self._import_binary(),
            "-display",
            display,
            "-window",
            target,
            "png:-",
        ]

    def _ffmpeg_argv(self) -> list[str]:
        display = self.display or ":0"
        return [
            self._ffmpeg_binary(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "x11grab",
            "-i",
            display,
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ]

    def _screenshot_candidates(
        self,
        window_id: str | None,
    ) -> list[tuple[str, list[str]]]:
        """Return provider attempts in order.

        ImageMagick ``import`` is tried first when available; its known
        hangs/failures/non-PNG output fall back to ffmpeg x11grab. If ffmpeg
        is the only available provider it is used directly. Missing both is
        fail-closed.
        """
        candidates: list[tuple[str, list[str]]] = []
        display = self.display or ":0"
        import_path = self._which("import")
        if import_path:
            target = window_id if window_id is not None else "root"
            candidates.append(
                (
                    "import",
                    [
                        import_path,
                        "-display",
                        display,
                        "-window",
                        target,
                        "png:-",
                    ],
                )
            )
        ffmpeg_path = self._which("ffmpeg")
        if ffmpeg_path:
            candidates.append(
                (
                    "ffmpeg",
                    [
                        ffmpeg_path,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "x11grab",
                        "-i",
                        display,
                        "-frames:v",
                        "1",
                        "-f",
                        "image2pipe",
                        "-vcodec",
                        "png",
                        "pipe:1",
                    ],
                )
            )
        if not candidates:
            raise DesktopUnavailableError(
                "X11 screenshot requires ImageMagick 'import' or ffmpeg x11grab"
            )
        return candidates

    def _invoke_runner(
        self,
        argv: list[str],
        env: dict[str, str],
    ) -> Any:
        runner = self._runner
        if runner is None:
            raise DesktopSessionError("X11 screenshot runner is not configured")
        try:
            signature = inspect.signature(runner)
        except (TypeError, ValueError):
            return runner(argv)
        parameters = list(signature.parameters.values())
        positional = [
            item
            for item in parameters
            if item.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if any(item.kind is inspect.Parameter.VAR_POSITIONAL for item in parameters):
            return runner(argv, env)
        args: list[Any] = []
        for index, item in enumerate(positional):
            name = item.name.lower()
            if name in {"env", "environment"}:
                args.append(env)
            elif index == 0 or name in {"argv", "args", "command"}:
                args.append(argv)
            else:
                args.append(env)
        kwargs: dict[str, Any] = {}
        for item in parameters:
            if item.kind is not inspect.Parameter.KEYWORD_ONLY:
                continue
            name = item.name.lower()
            if name in {"env", "environment"}:
                kwargs[item.name] = env
            elif name in {"argv", "args", "command"}:
                kwargs[item.name] = argv
            elif item.default is inspect.Parameter.empty:
                kwargs[item.name] = env
        if any(item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters):
            kwargs.setdefault("env", env)
            kwargs.setdefault("argv", argv)
        return runner(*args, **kwargs)

    async def _run_command(self, argv: Sequence[str]) -> bytes:
        display = self.display or ":0"
        env = dict(self._env)
        env["DISPLAY"] = display
        if self._runner is not None:
            try:
                raw = self._invoke_runner(list(argv), env)
                if inspect.isawaitable(raw):
                    raw = await raw
                if isinstance(raw, bytearray):
                    return bytes(raw)
                if isinstance(raw, bytes):
                    return raw
                raise DesktopSessionError("X11 screenshot runner must return bytes")
            except DesktopError:
                raise
            except Exception as error:  # noqa: BLE001
                raise DesktopSessionError(f"X11 screenshot runner failed: {error}") from error
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout, stderr = await process.communicate()
        except OSError as error:
            raise DesktopUnavailableError(
                f"X11 screenshot command failed to start: {error}"
            ) from error
        if process.returncode != 0:
            detail = stderr.decode("utf-8", "replace").strip()[:500]
            raise DesktopSessionError(
                f"X11 screenshot failed with exit {process.returncode}"
                + (f": {detail}" if detail else "")
            )
        return bytes(stdout)

    async def _run_import(self, argv: Sequence[str]) -> bytes:
        return await self._run_command(argv)

    async def _run_ffmpeg(self, argv: Sequence[str]) -> bytes:
        return await self._run_command(argv)

    async def _run_screenshot_provider(
        self,
        name: str,
        argv: Sequence[str],
    ) -> bytes:
        if name == "import":
            return await self._run_import(argv)
        return await self._run_ffmpeg(argv)

    async def screenshot(
        self,
        session_id: str,
        *,
        screen: str | None = None,
        window_id: str | None = None,
    ) -> bytes:
        del session_id, screen
        await self._ensure_ready()
        target_id = (
            self._window_id_text(self._parse_xid(window_id)) if window_id is not None else None
        )
        candidates = self._screenshot_candidates(target_id)
        errors: list[str] = []
        for name, argv in candidates:
            try:
                operation = self._run_screenshot_provider(name, argv)
                if self._screenshot_timeout_s is not None:
                    data = await asyncio.wait_for(
                        operation,
                        timeout=self._screenshot_timeout_s,
                    )
                else:
                    data = await operation
            except TimeoutError:
                errors.append(f"{name} timed out after {self._screenshot_timeout_s}s")
                continue
            except DesktopError as error:
                errors.append(f"{name} failed: {error}")
                continue
            except Exception as error:  # noqa: BLE001 - provider failure falls back
                errors.append(f"{name} failed: {error}")
                continue
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                errors.append(f"{name} did not return PNG bytes")
                continue
            return data
        raise DesktopSessionError(
            "X11 screenshot failed" + (": " + "; ".join(errors) if errors else "")
        )

    async def abort(self, session_id: str) -> None:
        del session_id
        return None

    async def close(self) -> None:
        if self._closed:
            return
        handle = self._display_handle
        self._display_handle = None
        if handle is not None:
            with contextlib.suppress(Exception):
                close_fn = self._x11_optional("XCloseDisplay")
                if close_fn is not None:
                    close_fn(handle)
        self._closed = True


@dataclass(frozen=True, slots=True)
class _DesktopTarget:
    kind: str
    screen: str | None = None
    window_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "screen": self.screen,
            "window_id": self.window_id,
        }


class _AbortOnCancel:
    def __init__(self, tool: DesktopTool, session_id: str) -> None:
        self._tool = tool
        self._session_id = session_id

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None and issubclass(exc_type, asyncio.CancelledError):
            await self._tool._abort_session(self._session_id)


__all__ = [
    "DEFAULT_DESKTOP_TIMEOUT_S",
    "DesktopBackend",
    "DesktopError",
    "DesktopPolicyError",
    "DesktopSessionError",
    "DesktopTool",
    "DesktopUnavailableError",
    "UnavailableDesktopBackend",
    "X11DesktopBackend",
]
