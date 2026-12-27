"""Harness tool agent.invoke поверх injectable ParticipantInvoker."""

from __future__ import annotations

import asyncio
import functools
import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, cast
from uuid import uuid4

from hellen_harness.psi.contracts.alpha import (
    ParticipantInvocation,
    ParticipantInvoker,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
)

PARTICIPANT_INVOKE_TOOL_NAME = "agent.invoke"
PARTICIPANT_INVOKE_SCOPE = "agent.invoke"
DEFAULT_PARTICIPANT_INVOKE_TIMEOUT_S = 30.0


def _validate_timeout(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("participant invoke timeout_s must be a positive finite number")
    return float(value)


def _build_manifest(*, requires_approval: bool) -> ToolManifest:
    return ToolManifest(
        name=PARTICIPANT_INVOKE_TOOL_NAME,
        description=(
            "Invoke another session participant asynchronously; callback resolves "
            "participant validation/queueing and returns invocation id/status"
        ),
        input_schema={
            "type": "object",
            "properties": {
                "participant_id": {"type": "string", "minLength": 1},
                "target_participant_id": {"type": "string", "minLength": 1},
                "target": {"type": "string", "minLength": 1},
                "message": {"type": "string", "minLength": 1},
                "text": {"type": "string", "minLength": 1},
            },
            "additionalProperties": False,
        },
        risk=ToolRisk.EXECUTE,
        requires_approval=requires_approval,
        scopes=(PARTICIPANT_INVOKE_SCOPE,),
        idempotent=True,
        metadata={"participant_invoke": True},
    )


def _callable_invoker(
    invoker: object | None,
) -> Callable[[ParticipantInvocation], Any] | None:
    if invoker is None:
        return None
    method = getattr(invoker, "invoke", None)
    if callable(method):
        return cast(Callable[[ParticipantInvocation], Any], method)
    if callable(invoker):
        return invoker
    raise ValueError("participant invoker must be callable or implement invoke()")


async def _maybe_await(value: object) -> object:
    if inspect.isawaitable(value):
        return await value
    return value


def _parse_arguments(arguments: Mapping[str, Any]) -> tuple[str, str]:
    allowed = {
        "participant_id",
        "target_participant_id",
        "target",
        "message",
        "text",
        "description",
    }
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise ValueError(f"agent.invoke has unknown arguments: {', '.join(unknown)}")
    targets: list[str] = []
    for key in ("participant_id", "target_participant_id", "target"):
        if key not in arguments:
            continue
        raw = arguments[key]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"agent.invoke {key} must be a non-empty string")
        if raw != raw.strip() or any(character.isspace() for character in raw):
            raise ValueError(f"agent.invoke {key} must not contain whitespace")
        if raw not in targets:
            targets.append(raw)
    if not targets:
        raise ValueError("agent.invoke requires participant_id or target_participant_id")
    if len(targets) > 1:
        raise ValueError("agent.invoke participant_id and target_participant_id differ")
    messages: list[str] = []
    for key in ("message", "text"):
        if key not in arguments:
            continue
        raw = arguments[key]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"agent.invoke {key} must be a non-empty string")
        if raw not in messages:
            messages.append(raw)
    if not messages:
        raise ValueError("agent.invoke requires message")
    if len(messages) > 1:
        raise ValueError("agent.invoke message and text differ")
    return targets[0], messages[0]


class ParticipantInvokeTool:
    """Tool `agent.invoke`: DTO + injected sync/async invoker."""

    manifest = _build_manifest(requires_approval=True)

    def __init__(
        self,
        invoker: ParticipantInvoker | Callable[[ParticipantInvocation], Any] | None = None,
        *,
        participant_invoker: ParticipantInvoker
        | Callable[[ParticipantInvocation], Any]
        | None = None,
        timeout_s: float = DEFAULT_PARTICIPANT_INVOKE_TIMEOUT_S,
        requires_approval: bool = True,
        dedupe_by_call_id: bool = True,
    ) -> None:
        if invoker is not None and participant_invoker is not None:
            raise ValueError("pass invoker or participant_invoker, not both")
        resolved = invoker if invoker is not None else participant_invoker
        self._invoker = _callable_invoker(resolved)
        if not isinstance(requires_approval, bool):
            raise ValueError("participant invoke requires_approval must be bool")
        if not isinstance(dedupe_by_call_id, bool):
            raise ValueError("participant invoke dedupe_by_call_id must be bool")
        self._timeout_s = _validate_timeout(timeout_s)
        self._requires_approval = requires_approval
        self._dedupe_by_call_id = dedupe_by_call_id
        self._results: dict[str, ToolResult] = {}
        self.manifest = _build_manifest(requires_approval=requires_approval)

    @property
    def invoker(self) -> Callable[[ParticipantInvocation], Any] | None:
        return self._invoker

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    @property
    def requires_approval(self) -> bool:
        return self._requires_approval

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
            status=status,
            error_code=error_code,
        )

    def _build_invocation(
        self,
        call: ToolCall,
        context: ToolContext,
        target_participant_id: str,
        message: str,
    ) -> ParticipantInvocation:
        metadata = dict(context.metadata or {})
        raw_from = (
            metadata.get("from_participant_id")
            or metadata.get("participant_id")
            or metadata.get("sender_participant_id")
            or metadata.get("agent_participant_id")
        )
        from_participant_id = None if raw_from is None else str(raw_from)
        return ParticipantInvocation(
            target_participant_id=target_participant_id,
            message=message,
            from_participant_id=from_participant_id,
            session_id=context.session_id,
            call_id=call.id,
            metadata=metadata,
        )

    def _normalize_result(
        self,
        call: ToolCall,
        invocation: ParticipantInvocation,
        raw: object,
    ) -> ToolResult:
        if raw is None:
            data: dict[str, Any] = {}
        elif isinstance(raw, Mapping):
            data = dict(raw)
        elif isinstance(raw, str):
            data = {"invocation_id": raw}
        else:
            extracted: dict[str, Any] = {}
            for name in (
                "invocation_id",
                "id",
                "status",
                "queued",
                "ok",
                "error",
                "error_code",
                "metadata",
            ):
                if hasattr(raw, name):
                    extracted[name] = getattr(raw, name)
            if not extracted:
                raise TypeError(
                    "participant invoker must return mapping, id string, object or None"
                )
            data = extracted
        invocation_id = data.get("invocation_id") or data.get("id") or data.get("message_id")
        if invocation_id is None or not str(invocation_id).strip():
            invocation_id = f"inv-{uuid4().hex}"
        invocation_id = str(invocation_id)
        raw_status = data.get("status")
        if raw_status is None:
            raw_queued = data.get("queued")
            if raw_queued is True:
                status = "queued"
            elif raw_queued is False:
                status = "completed"
            else:
                status = "queued"
        else:
            status = str(raw_status)
        if "queued" in data:
            queued = bool(data["queued"])
        else:
            queued = status.lower() in {"queued", "accepted", "pending", "scheduled"}
        output = dict(data)
        output.update(
            {
                "queued": queued,
                "invocation_id": invocation_id,
                "status": status,
                "target_participant_id": invocation.target_participant_id,
                "call_id": invocation.call_id,
            }
        )
        if invocation.from_participant_id is not None:
            output.setdefault("from_participant_id", invocation.from_participant_id)
        if invocation.session_id is not None:
            output.setdefault("session_id", str(invocation.session_id))
        failed = data.get("ok") is False or status.lower() in {
            "failed",
            "error",
            "cancelled",
            "rejected",
        }
        if failed:
            error = data.get("error")
            if not isinstance(error, str) or not error.strip():
                error = f"participant invocation {status}"
            error_code = data.get("error_code")
            if not isinstance(error_code, str) or not error_code.strip():
                error_code = status.lower() if status.strip() else "handler_error"
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=False,
                output=output,
                error=error,
                status=ToolResultStatus.UNKNOWN,
                error_code=error_code,
            )
        return ToolResult(
            call_id=call.id,
            name=call.name,
            ok=True,
            output=output,
            status=ToolResultStatus.OK,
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
                name=str(raw_arguments.pop("name", PARTICIPANT_INVOKE_TOOL_NAME)),
                arguments=raw_arguments,
            )
        if self._dedupe_by_call_id and call.id in self._results:
            return replace(self._results[call.id], call_id=call.id, name=call.name)
        try:
            target_participant_id, message = _parse_arguments(call.arguments)
            invocation = self._build_invocation(
                call,
                context,
                target_participant_id,
                message,
            )
        except ValueError as error:
            return self._error(
                call,
                message=str(error),
                error_code="invalid_arguments",
            )
        if self._invoker is None:
            return self._error(
                call,
                message="participant invoker is unavailable (not configured)",
                error_code="unavailable",
            )
        try:
            assert self._invoker is not None
            if inspect.iscoroutinefunction(self._invoker):
                raw = await asyncio.wait_for(
                    self._invoker(invocation),
                    timeout=self._timeout_s,
                )
            else:
                raw = await asyncio.wait_for(
                    asyncio.to_thread(functools.partial(self._invoker, invocation)),
                    timeout=self._timeout_s,
                )
                if inspect.isawaitable(raw):
                    raw = await asyncio.wait_for(raw, timeout=self._timeout_s)
            result = self._normalize_result(call, invocation, raw)
        except TimeoutError:
            result = self._error(
                call,
                message=f"participant invocation timeout after {self._timeout_s}s",
                error_code="timeout",
                status=ToolResultStatus.UNKNOWN,
            )
        except Exception as error:
            result = self._error(
                call,
                message=str(error),
                error_code="handler_error",
                status=ToolResultStatus.UNKNOWN,
            )
        if self._dedupe_by_call_id and result.ok:
            self._results[call.id] = result
        return result


__all__ = [
    "DEFAULT_PARTICIPANT_INVOKE_TIMEOUT_S",
    "PARTICIPANT_INVOKE_SCOPE",
    "PARTICIPANT_INVOKE_TOOL_NAME",
    "ParticipantInvokeTool",
]
