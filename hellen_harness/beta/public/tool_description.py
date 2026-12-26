"""Opt-in генератор кратких описаний ToolStep через IModelProvider/ModelRegistry."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.beta.public.models import ModelRegistry
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    DescriptionSource,
    IModelProvider,
    ResponderReply,
    Session,
    SessionId,
    TokenUsage,
    ToolCall,
    ToolSpec,
    Turn,
    TurnAuthor,
    TurnId,
)

_SECRET_KEY_PARTS = (
    "secret",
    "password",
    "passwd",
    "token",
    "api_key",
    "apikey",
    "authorization",
    "auth",
    "cookie",
    "credential",
    "private_key",
    "blob",
    "base64",
    "data_url",
)
_BASE64_RE = re.compile(r"[A-Za-z0-9+/=_-]{64,}")
_MAX_ARGUMENT_STRING = 120


@dataclass(frozen=True, slots=True)
class ToolDescriptionAuditEvent:
    """Audit-запись попытки генерации описания."""

    tool_name: str
    input_hash: str
    ok: bool
    cached: bool = False
    description: str | None = None
    source: DescriptionSource = DescriptionSource.NONE
    error: str | None = None
    usage: TokenUsage | None = None
    at: datetime = datetime(1970, 1, 1, tzinfo=UTC)

    @property
    def tool(self) -> str:
        return self.tool_name


def _is_sensitive_key(key: object) -> bool:
    lowered = str(key).lower()
    return any(part in lowered for part in _SECRET_KEY_PARTS)


def _redact_string(value: str) -> str:
    lowered = value.lower()
    if (
        lowered.startswith("data:")
        or lowered.startswith("blob://")
        or "base64" in lowered
        or _BASE64_RE.fullmatch(value) is not None
    ):
        return "<redacted>"
    if len(value) > _MAX_ARGUMENT_STRING:
        return value[:_MAX_ARGUMENT_STRING] + "…"
    return value


def redact_tool_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Убрать secrets/blob/base64 и обрезать длинные значения."""

    def visit(value: Any, key: object | None = None) -> Any:
        if key is not None and _is_sensitive_key(key):
            return "<redacted>"
        if isinstance(value, (bytes, bytearray, memoryview)):
            return f"<bytes:{len(value)}>"
        if isinstance(value, str):
            return _redact_string(value)
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for k, v in value.items():
                safe_key = "<redacted>" if _is_sensitive_key(k) else str(k)
                result[safe_key] = visit(v, k)
            return result
        if isinstance(value, (list, tuple)):
            return [visit(item) for item in value]
        return value

    result: dict[str, Any] = {}
    for key, value in arguments.items():
        safe_key = "<redacted>" if _is_sensitive_key(key) else str(key)
        result[safe_key] = visit(value, key)
    return result


def build_description_prompt(
    tool_name: str,
    spec: ToolSpec | None,
    arguments: Mapping[str, Any],
    max_chars: int,
) -> str:
    safe_arguments = redact_tool_arguments(arguments)
    args_text = json.dumps(
        safe_arguments,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    args_limit = max(160, min(400, max_chars * 4))
    if len(args_text) > args_limit:
        args_text = args_text[:args_limit].rstrip() + "…"
    spec_description = spec.description.strip() if spec is not None else ""
    return (
        "Write a short description of this tool call for a persisted tool step.\n"
        f"Return one plain-text line of at most {max_chars} characters, "
        "without quotes or explanation.\n"
        f"Tool name: {tool_name}\n"
        f"Tool description: {spec_description or '-'}\n"
        f"Arguments (redacted, truncated): {args_text}"
    )


def _normalize_description(text: str, max_chars: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) > max_chars:
        normalized = normalized[:max_chars].rstrip()
    return normalized


def _add_usage(left: TokenUsage | None, right: TokenUsage | None) -> TokenUsage | None:
    if right is None:
        return left
    if left is None:
        return right
    return TokenUsage(
        prompt_tokens=left.prompt_tokens + right.prompt_tokens,
        completion_tokens=left.completion_tokens + right.completion_tokens,
        total_tokens=left.total_tokens + right.total_tokens,
    )


def _description_request(prompt: str, now: datetime) -> ChatRequest:
    session_id = SessionId("tool-description-generator")
    session = Session(
        id=session_id,
        role="tool-description-generator",
        cwd=".",
        created_at=now,
    )
    turn = Turn(
        id=TurnId("tool-description-generator-turn"),
        session_id=session_id,
        author=TurnAuthor.USER,
        text=prompt,
        created_at=now,
    )
    role = Entity(
        id=EntityId("tool-description-generator"),
        kind=Kind("role"),
        provenance=Provenance(
            actor=Actor.AGENT,
            source="tool_description_generator",
            at=now,
        ),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt=prompt)


class ToolDescriptionGenerator:
    """Opt-in генератор описаний; ошибки/таймаут не ломают tool call."""

    def __init__(
        self,
        provider: IModelProvider | ModelRegistry | None,
        *,
        model: str | None = None,
        max_chars: int = 120,
        timeout: float | None = None,
        timeout_s: float | None = None,
        audit_sink: Callable[[ToolDescriptionAuditEvent], Any] | None = None,
        usage_sink: Callable[[TokenUsage], Any] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise ValueError("max_chars must be a positive integer")
        if timeout is not None and timeout_s is not None:
            raise ValueError("pass timeout or timeout_s, not both")
        raw_timeout = timeout if timeout is not None else timeout_s
        if raw_timeout is None:
            raw_timeout = 5.0
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or raw_timeout <= 0
        ):
            raise ValueError("timeout must be a positive number")
        self._provider = self._select_provider(provider, model)
        self._max_chars = max_chars
        self._timeout = float(raw_timeout)
        self._audit_sink = audit_sink
        self._usage_sink = usage_sink
        self._clock = clock or (lambda: datetime.now(UTC))
        self._cache: dict[tuple[str, str], str] = {}
        self._audit: list[ToolDescriptionAuditEvent] = []
        self._usage_records: list[TokenUsage] = []
        self._usage_total: TokenUsage | None = None
        self._last_usage: TokenUsage | None = None

    @staticmethod
    def _select_provider(
        provider: IModelProvider | ModelRegistry | None,
        model: str | None,
    ) -> IModelProvider | None:
        if provider is None:
            return None
        if isinstance(provider, ModelRegistry):
            if model:
                return provider.provider(model)
            for registration in provider.available:
                if (
                    registration.provider is not None
                    and registration.manifest.provider_id != "echo"
                ):
                    return registration.provider
            for registration in provider.available:
                if registration.provider is not None:
                    return registration.provider
            return None
        if callable(getattr(provider, "complete", None)) or callable(
            getattr(provider, "respond", None)
        ):
            return provider
        raise ValueError("ToolDescriptionGenerator requires IModelProvider or ModelRegistry")

    @property
    def provider(self) -> IModelProvider | None:
        return self._provider

    @property
    def max_chars(self) -> int:
        return self._max_chars

    @property
    def timeout(self) -> float:
        return self._timeout

    @property
    def cache(self) -> dict[tuple[str, str], str]:
        return dict(self._cache)

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def audit(self) -> tuple[ToolDescriptionAuditEvent, ...]:
        return tuple(self._audit)

    @property
    def audit_events(self) -> tuple[ToolDescriptionAuditEvent, ...]:
        return self.audit

    @property
    def usage_records(self) -> tuple[TokenUsage, ...]:
        return tuple(self._usage_records)

    @property
    def usage_total(self) -> TokenUsage | None:
        return self._usage_total

    @property
    def last_usage(self) -> TokenUsage | None:
        return self._last_usage

    def take_last_usage(self) -> TokenUsage | None:
        usage = self._last_usage
        self._last_usage = None
        return usage

    async def generate(
        self,
        call: ToolCall,
        spec: ToolSpec | None = None,
    ) -> str | None:
        key = (call.name, call.input_hash)
        self._last_usage = None
        if key in self._cache:
            description = self._cache[key]
            await self._emit_audit(
                call,
                ok=True,
                cached=True,
                description=description,
                source=DescriptionSource.GENERATOR,
            )
            return description
        if self._provider is None:
            await self._emit_audit(call, ok=False, error="no description provider")
            return None
        prompt = build_description_prompt(call.name, spec, call.arguments, self._max_chars)
        request = _description_request(prompt, self._clock())
        try:
            reply = await asyncio.wait_for(
                self._complete(request),
                timeout=self._timeout,
            )
            description = _normalize_description(reply.text, self._max_chars)
            usage = reply.usage
            if not description:
                raise ValueError("provider returned empty description")
        except Exception as error:  # noqa: BLE001 - generator не должен ронять tool call
            await self._emit_audit(
                call,
                ok=False,
                error=f"{type(error).__name__}: {error}",
            )
            return None
        self._cache[key] = description
        self._last_usage = usage
        if usage is not None:
            self._usage_records.append(usage)
            self._usage_total = _add_usage(self._usage_total, usage)
            await self._emit_usage(usage)
        await self._emit_audit(
            call,
            ok=True,
            description=description,
            source=DescriptionSource.GENERATOR,
            usage=usage,
        )
        return description

    async def describe(
        self,
        call: ToolCall | str | None = None,
        spec: ToolSpec | None = None,
        arguments: Mapping[str, Any] | None = None,
        *,
        tool_name: str | None = None,
    ) -> str | None:
        if isinstance(call, ToolCall):
            return await self.generate(call, spec)
        name = call if isinstance(call, str) else tool_name
        if not name:
            raise ValueError("describe requires ToolCall or tool_name")
        synthetic = ToolCall(
            id="description-call",
            name=name,
            arguments=dict(arguments or {}),
        )
        return await self.generate(synthetic, spec)

    async def _complete(self, request: ChatRequest) -> ResponderReply:
        assert self._provider is not None
        method = getattr(self._provider, "complete", None)
        if not callable(method):
            method = getattr(self._provider, "respond", None)
        if not callable(method):
            raise TypeError("description provider must implement complete()/respond()")
        raw = method(request)
        if inspect.isawaitable(raw):
            raw = await raw
        if not isinstance(raw, ResponderReply):
            raise TypeError("description provider must return ResponderReply")
        return raw

    async def _emit_audit(
        self,
        call: ToolCall,
        *,
        ok: bool,
        cached: bool = False,
        description: str | None = None,
        source: DescriptionSource = DescriptionSource.NONE,
        error: str | None = None,
        usage: TokenUsage | None = None,
    ) -> None:
        event = ToolDescriptionAuditEvent(
            tool_name=call.name,
            input_hash=call.input_hash,
            ok=ok,
            cached=cached,
            description=description,
            source=source,
            error=error,
            usage=usage,
            at=self._clock(),
        )
        self._audit.append(event)
        sink = self._audit_sink
        if sink is not None:
            try:
                raw = sink(event)
                if inspect.isawaitable(raw):
                    await raw
            except Exception:  # noqa: BLE001 - audit sink не ломает tool call
                return

    async def _emit_usage(self, usage: TokenUsage) -> None:
        sink = self._usage_sink
        if sink is None:
            return
        try:
            raw = sink(usage)
            if inspect.isawaitable(raw):
                await raw
        except Exception:  # noqa: BLE001
            return


__all__ = [
    "ToolDescriptionAuditEvent",
    "ToolDescriptionGenerator",
    "build_description_prompt",
    "redact_tool_arguments",
]
