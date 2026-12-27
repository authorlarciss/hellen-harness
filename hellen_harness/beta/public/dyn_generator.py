"""Invocation/parsing helper for opt-in auto DynSummary generators."""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from hellen_harness.psi.contracts.alpha import (
    DynOwner,
    DynStatus,
    DynSummaryDraft,
    Session,
    TokenUsage,
    TurnId,
)

DEFAULT_DYN_GENERATOR_TIMEOUT_S = 30.0


class DynSummaryGeneratorError(ValueError):
    """Generator failed or returned invalid draft."""


class DynSummaryTimeoutError(DynSummaryGeneratorError):
    """Generator did not finish within configured timeout."""


def _validate_timeout(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError("dyn generator timeout_s must be a positive finite number")
    return float(value)


def _parse_usage(raw: Any) -> TokenUsage | None:
    if raw is None:
        return None
    if isinstance(raw, TokenUsage):
        return raw
    if isinstance(raw, Mapping):
        prompt = raw.get("prompt_tokens", 0)
        completion = raw.get("completion_tokens", 0)
        total = raw.get("total_tokens")
        if total is None:
            if isinstance(prompt, bool) or isinstance(completion, bool):
                raise DynSummaryGeneratorError("dyn generator usage must be integers")
            if not isinstance(prompt, int) or not isinstance(completion, int):
                raise DynSummaryGeneratorError("dyn generator usage must be integers")
            total = prompt + completion
        return TokenUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
        )
    if isinstance(raw, int) and not isinstance(raw, bool):
        return TokenUsage(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=raw,
        )
    prompt = getattr(raw, "prompt_tokens", None)
    completion = getattr(raw, "completion_tokens", None)
    total = getattr(raw, "total_tokens", None)
    if isinstance(prompt, int) and isinstance(completion, int):
        return TokenUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=(total if isinstance(total, int) else prompt + completion),
        )
    raise DynSummaryGeneratorError("dyn generator usage must be TokenUsage, mapping or integer")


def parse_dyn_summary_draft(raw: Any) -> DynSummaryDraft:
    if isinstance(raw, DynSummaryDraft):
        return raw
    try:
        if isinstance(raw, str):
            return DynSummaryDraft(text=raw)
        if isinstance(raw, list | tuple):
            if not raw:
                raise ValueError("empty draft")
            items = list(raw)
            if len(items) > 3:
                raise ValueError("draft tuple must have 1-3 items")
            text = items[0]
            status = items[1] if len(items) >= 2 else DynStatus.ACTIVE
            usage = items[2] if len(items) >= 3 else None
            return DynSummaryDraft(
                text=text,
                status=status,
                usage=_parse_usage(usage),
            )
        if isinstance(raw, Mapping):
            text = raw.get("text")
            if text is None:
                text = raw.get("summary")
            if text is None:
                text = raw.get("content")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("draft mapping requires non-empty text")
            status = raw.get("status", DynStatus.ACTIVE)
            if status is None:
                status = DynStatus.ACTIVE
            if not isinstance(status, DynStatus):
                status = DynStatus(str(status))
            return DynSummaryDraft(
                text=text,
                status=status,
                usage=_parse_usage(raw.get("usage")),
                source=raw.get("source"),
            )
        text = getattr(raw, "text", None)
        if text is None:
            text = getattr(raw, "summary", None)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("draft object requires non-empty text")
        status = getattr(raw, "status", DynStatus.ACTIVE)
        if status is None:
            status = DynStatus.ACTIVE
        if not isinstance(status, DynStatus):
            status = DynStatus(str(status))
        source = getattr(raw, "source", None)
        usage = getattr(raw, "usage", None)
        return DynSummaryDraft(
            text=text,
            status=status,
            usage=_parse_usage(usage),
            source=source,
        )
    except DynSummaryGeneratorError:
        raise
    except Exception as error:
        raise DynSummaryGeneratorError(f"invalid dyn generator result: {error}") from error


def _callable_generator(
    generator: Any,
) -> Callable[..., Any]:
    method = getattr(generator, "generate", None)
    if callable(method):
        return cast(Callable[..., Any], method)
    if callable(generator):
        return cast(Callable[..., Any], generator)
    raise DynSummaryGeneratorError("dyn generator must be callable or implement generate()")


def _invoke_generator_sync(
    fn: Callable[..., Any],
    session: Session,
    turn_ids: tuple[TurnId, ...],
    owner: DynOwner,
) -> Any:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(session, turn_ids, owner)
    parameters = list(signature.parameters.values())
    positional = [
        item
        for item in parameters
        if item.kind in (item.POSITIONAL_ONLY, item.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(item.kind is item.VAR_POSITIONAL for item in parameters)
    has_varkw = any(item.kind is item.VAR_KEYWORD for item in parameters)
    owner_param = next(
        (item for item in parameters if item.name == "owner"),
        None,
    )
    if owner_param is not None:
        if owner_param.kind is owner_param.POSITIONAL_ONLY:
            if len(positional) >= 3 or has_varargs:
                return fn(session, turn_ids, owner)
            return fn(session, turn_ids)
        return fn(session, turn_ids, owner=owner)
    if len(positional) >= 3 or has_varargs:
        return fn(session, turn_ids, owner)
    if has_varkw:
        return fn(session, turn_ids, owner=owner)
    return fn(session, turn_ids)


async def generate_dyn_summary(
    generator: Any,
    session: Session,
    turn_ids: Sequence[TurnId],
    owner: DynOwner | str | None = None,
    *,
    timeout_s: float = DEFAULT_DYN_GENERATOR_TIMEOUT_S,
) -> DynSummaryDraft:
    fn = _callable_generator(generator)
    resolved_owner = DynOwner.SHARED if owner is None else DynOwner.coerce(owner)
    ids = tuple(TurnId(str(turn_id)) for turn_id in turn_ids)
    effective_timeout = _validate_timeout(timeout_s)

    async def invoke() -> Any:
        raw = await asyncio.to_thread(
            _invoke_generator_sync,
            fn,
            session,
            ids,
            resolved_owner,
        )
        if inspect.isawaitable(raw):
            raw = await raw
        return raw

    try:
        raw = await asyncio.wait_for(invoke(), timeout=effective_timeout)
    except TimeoutError as error:
        raise DynSummaryTimeoutError(f"dyn generator timeout after {effective_timeout}s") from error
    except DynSummaryGeneratorError:
        raise
    except Exception as error:
        raise DynSummaryGeneratorError(f"dyn generator failed: {error}") from error
    return parse_dyn_summary_draft(raw)


__all__ = [
    "DEFAULT_DYN_GENERATOR_TIMEOUT_S",
    "DynSummaryGeneratorError",
    "DynSummaryTimeoutError",
    "generate_dyn_summary",
    "parse_dyn_summary_draft",
]
