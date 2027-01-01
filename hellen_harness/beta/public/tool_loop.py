"""Model/tool loop: sync run + streaming stream/run_stream.

Sync send использует run(); SessionService.send_stream использует stream().
Stream wiring belongs to the runtime session layer.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any, cast

from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.beta.public.profile_tools import filter_tools_for_profile
from hellen_harness.beta.public.tool_description import ToolDescriptionGenerator
from hellen_harness.beta.public.tools import ToolDispatcher, ToolRegistry
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    BlobRefBlock,
    ChatRequest,
    ContentBlock,
    DescriptionSource,
    IModelProvider,
    PolicyDeniedError,
    ResponderReply,
    SessionId,
    Step,
    StreamChunk,
    TextBlock,
    TokenUsage,
    ToolCall,
    ToolContext,
    ToolLoopError,
    ToolLoopLimitError,
    ToolLoopResult,
    ToolLoopTimeoutError,
    ToolNotFoundError,
    ToolResult,
    ToolResultStatus,
    ToolSpec,
    ToolStep,
    ToolStreamEvent,
    ToolStreamKind,
    TurnId,
    UserInputStatus,
    UserInputStep,
    normalize_tool_call_description,
    resolve_tool_step_description,
)

ToolSpillRef = str | Mapping[str, Any]
ToolSpillSink = Callable[..., ToolSpillRef | Awaitable[ToolSpillRef]]


def _json_safe_spill_ref(ref: Any) -> Any:
    if isinstance(ref, str):
        return ref
    if isinstance(ref, Mapping):
        try:
            return json.loads(json.dumps(dict(ref), ensure_ascii=False, default=str))
        except (TypeError, ValueError):
            return {str(key): str(value) for key, value in ref.items()}
    return ref


def _validate_positive_int(value: int, *, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{what} must be a positive integer")
    return value


DEFAULT_MAX_RESULT_TOKENS = 4000


def _validate_max_result_tokens(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_result_tokens must be a positive integer or None")
    return value


def _validate_timeout(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout_s must be a positive number or None")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("timeout_s must be a positive finite number or None")
    return float(value)


def _image_block_from_result(result: ToolResult) -> BlobRefBlock | None:
    """Извлечь image BlobRefBlock из JSON output tool result, если он валиден."""
    if not result.ok:
        return None
    raw: Any = result.output
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, Mapping):
        return None
    nested = raw.get("blob_ref")
    candidate: Mapping[str, Any] = nested if isinstance(nested, Mapping) else raw
    sha256 = candidate.get("sha256", raw.get("sha256"))
    media_type = candidate.get("media_type", raw.get("media_type"))
    size = candidate.get("size", raw.get("size"))
    uri = candidate.get("uri", raw.get("uri"))
    if not isinstance(sha256, str) or not isinstance(media_type, str):
        return None
    if not media_type.lower().startswith("image/"):
        return None
    if isinstance(size, bool) or not isinstance(size, int):
        return None
    if uri is not None:
        if not isinstance(uri, str) or not uri.startswith("blob://"):
            return None
        if uri[len("blob://") :] != sha256:
            return None
    try:
        ref = BlobRef(sha256=sha256, media_type=media_type, size=size)
    except (TypeError, ValueError):
        return None
    return BlobRefBlock(blob_ref=ref)


def _append_image_block(blocks: list[ContentBlock], result: ToolResult) -> None:
    block = _image_block_from_result(result)
    if block is None:
        return
    key = (block.sha256, block.media_type, block.size)
    for existing in blocks:
        if isinstance(existing, BlobRefBlock):
            existing_key = (
                existing.sha256,
                existing.media_type,
                existing.size,
            )
            if existing_key == key:
                return
    blocks.append(block)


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


async def _maybe_await(value: object) -> object:
    if inspect.isawaitable(value):
        return await value
    return value


def _stream_stop_reason(error: Exception) -> str:
    if isinstance(error, ApprovalRequiredError):
        return "approval_required"
    if isinstance(error, PolicyDeniedError):
        return "policy_denied"
    if isinstance(error, ToolLoopTimeoutError):
        return "timeout"
    if isinstance(error, ToolLoopLimitError):
        return "limit"
    return "error"


class ToolLoop:
    """Минимальный цикл: model → tool calls → dispatcher → model → final."""

    def __init__(
        self,
        model: IModelProvider,
        dispatcher: ToolDispatcher | ToolRegistry,
        *,
        max_iterations: int = 8,
        timeout_s: float | None = None,
        description_generator: ToolDescriptionGenerator | None = None,
        max_result_tokens: int | None = DEFAULT_MAX_RESULT_TOKENS,
        input_source: object | None = None,
        pending_inputs: object | None = None,
        spill_sink: ToolSpillSink | Any | None = None,
        spill_provider: ToolSpillSink | Any | None = None,
        context_metadata: Mapping[str, object] | None = None,
    ) -> None:
        if input_source is not None and pending_inputs is not None:
            raise ValueError("pass input_source or pending_inputs, not both")
        if spill_sink is not None and spill_provider is not None:
            raise ValueError("pass spill_sink or spill_provider, not both")
        self._model = model
        self._dispatcher = (
            dispatcher if isinstance(dispatcher, ToolDispatcher) else ToolDispatcher(dispatcher)
        )
        self._max_iterations = _validate_positive_int(max_iterations, what="max_iterations")
        self._timeout_s = _validate_timeout(timeout_s)
        self._description_generator = description_generator
        self._max_result_tokens = _validate_max_result_tokens(max_result_tokens)
        self._input_source = input_source if input_source is not None else pending_inputs
        self._spill_sink: Any | None = spill_sink if spill_sink is not None else spill_provider
        if context_metadata is None:
            self._context_metadata: dict[str, object] = {}
        elif not isinstance(context_metadata, Mapping):
            raise ValueError("context_metadata must be a mapping or None")
        else:
            normalized_metadata: dict[str, object] = {}
            for key, value in context_metadata.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("context_metadata keys must be non-empty strings")
                normalized_metadata[key] = value
            self._context_metadata = normalized_metadata

    @property
    def model(self) -> IModelProvider:
        return self._model

    @property
    def dispatcher(self) -> ToolDispatcher:
        return self._dispatcher

    @property
    def max_iterations(self) -> int:
        return self._max_iterations

    @property
    def description_generator(self) -> ToolDescriptionGenerator | None:
        return self._description_generator

    @property
    def max_result_tokens(self) -> int | None:
        return self._max_result_tokens

    @property
    def input_source(self) -> object | None:
        return self._input_source

    @property
    def pending_inputs(self) -> object | None:
        return self._input_source

    @property
    def spill_sink(self) -> Any | None:
        return self._spill_sink

    @property
    def spill_provider(self) -> Any | None:
        return self._spill_sink

    @property
    def context_metadata(self) -> Mapping[str, object]:
        return dict(self._context_metadata)

    @staticmethod
    def _spill_callable(sink: Any) -> Callable[..., Any]:
        if callable(sink):
            return cast(Callable[..., Any], sink)
        for name in ("spill", "store", "record", "put", "save", "provide", "save_artifact"):
            method = getattr(sink, name, None)
            if callable(method):
                return cast(Callable[..., Any], method)
        raise TypeError("spill sink/provider is not callable and has no spill method")

    @staticmethod
    def _call_spill(
        fn: Callable[..., Any],
        result: ToolResult,
    ) -> Any:
        try:
            signature = inspect.signature(fn)
        except (TypeError, ValueError):
            return fn(result)
        positional = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            parameter.kind is parameter.VAR_POSITIONAL
            for parameter in signature.parameters.values()
        )
        if has_varargs or len(positional) >= 2:
            return fn(result, result.output)
        if len(positional) == 1:
            name = positional[0].name.lower()
            if (
                any(token in name for token in ("output", "payload", "value", "data", "content"))
                and "result" not in name
            ):
                return fn(result.output)
            return fn(result)
        return fn()

    async def _spill_truncated_result(
        self,
        result: ToolResult,
    ) -> tuple[Any | None, str | None]:
        sink = self._spill_sink
        if sink is None:
            return None, None
        try:
            fn = self._spill_callable(sink)
            raw = self._call_spill(fn, result)
            value = await _maybe_await(raw)
            if isinstance(value, str):
                if not value.strip():
                    return None, "spill sink returned empty ref"
                return value, None
            if isinstance(value, Mapping):
                normalized = dict(value)
                if not normalized:
                    return None, "spill sink returned empty ref mapping"
                return normalized, None
            if value is None:
                return None, "spill sink returned None"
            raise TypeError("spill sink must return ref string or mapping")
        except Exception as error:  # noqa: BLE001 - spill is best-effort
            return None, str(error) or error.__class__.__name__

    async def _estimate_tokens(self, text: str) -> int:
        counter = getattr(self._model, "count_tokens", None)
        if callable(counter):
            try:
                raw = counter(text)
                if inspect.isawaitable(raw):
                    raw = await raw
                if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
                    return raw
            except Exception:  # noqa: BLE001 - fallback estimator
                pass
        if not text:
            return 0
        return (len(text) + 3) // 4

    async def _bound_tool_result(
        self,
        result: ToolResult,
        spec: ToolSpec | None = None,
    ) -> ToolResult:
        token_limit = self._max_result_tokens
        byte_limit = spec.max_result_bytes if spec is not None else None
        if token_limit is None and byte_limit is None:
            return result
        raw = json.dumps(
            result.output,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        raw_bytes = raw.encode("utf-8")
        envelope = json.dumps(
            {
                "call_id": result.call_id,
                "name": result.name,
                "ok": result.ok,
                "error": result.error,
                "status": result.status.value,
                "error_code": result.error_code,
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        reserve = await self._estimate_tokens(envelope) if token_limit is not None else 0
        token_exceeds = (
            token_limit is not None and reserve + await self._estimate_tokens(raw) > token_limit
        )
        byte_exceeds = byte_limit is not None and len(raw_bytes) > byte_limit
        if not token_exceeds and not byte_exceeds:
            return result
        token_budget = max(1, token_limit - reserve) if token_limit is not None else None
        byte_budget = byte_limit

        spill_fields: dict[str, Any] = {}
        if self._spill_sink is not None:
            spill_ref, spill_error = await self._spill_truncated_result(result)
            if spill_error is not None:
                spill_fields = {
                    "spill_failed": True,
                    "spill_error": spill_error[:500],
                }
            elif spill_ref is not None:
                safe_ref = _json_safe_spill_ref(spill_ref)
                spill_fields = {
                    "spill_ref": safe_ref,
                    "spill": safe_ref,
                }

        def wrapper_payload(
            preview: str,
            fields: Mapping[str, Any],
        ) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "truncated": True,
                "preview": preview,
            }
            if token_limit is not None or byte_limit is None:
                payload["original_chars"] = len(raw)
            if byte_limit is not None:
                payload["original_bytes"] = len(raw_bytes)
            if fields:
                payload.update(fields)
            return payload

        def encode_wrapper(
            preview: str,
            fields: Mapping[str, Any] | None = None,
        ) -> str:
            active_fields = spill_fields if fields is None else fields
            return json.dumps(
                wrapper_payload(preview, active_fields),
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )

        async def fits(
            preview: str,
            fields: Mapping[str, Any] | None = None,
        ) -> bool:
            encoded = encode_wrapper(preview, fields)
            if token_budget is not None and await self._estimate_tokens(encoded) > token_budget:
                return False
            return not (byte_budget is not None and len(encoded.encode("utf-8")) > byte_budget)

        if not await fits(""):
            if spill_fields:
                ref_only: dict[str, Any] = {}
                if "spill_ref" in spill_fields:
                    ref_only = {"spill_ref": spill_fields["spill_ref"]}
                elif "spill" in spill_fields:
                    ref_only = {"spill": spill_fields["spill"]}
                compact = {"spill_failed": True, "spill_error": "spill budget exceeded"}
                if ref_only and await fits("", ref_only):
                    spill_fields = ref_only
                elif await fits("", compact):
                    spill_fields = compact
                elif await fits("", {}):
                    spill_fields = {}
                else:
                    return replace(result, output={"truncated": True})
            else:
                return replace(result, output={"truncated": True})
        low = 0
        high = len(raw)
        best = 0
        while low <= high:
            middle = (low + high) // 2
            if await fits(raw[:middle]):
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        preview = raw[:best]
        if best < len(raw):
            with_ellipsis = preview + "…"
            if await fits(with_ellipsis):
                preview = with_ellipsis
        return replace(
            result,
            output=wrapper_payload(preview, spill_fields),
        )

    def _context_for_request(
        self,
        request: ChatRequest,
        context: ToolContext,
    ) -> ToolContext:
        merged_metadata: dict[str, Any] = dict(self._context_metadata)
        merged_metadata.update(context.metadata)
        metadata_changed = merged_metadata != context.metadata
        turn_id = context.turn_id
        if turn_id is None and request.user_turn is not None:
            candidate = str(request.user_turn.id)
            if candidate.strip():
                turn_id = candidate
        profile = request.profile
        if profile is None:
            if turn_id == context.turn_id and not metadata_changed:
                return context
            return replace(context, turn_id=turn_id, metadata=merged_metadata)
        allowed = context.allowed_tools
        if allowed is None and profile.tools:
            allowed = frozenset(profile.tools)
        return replace(
            context,
            turn_id=turn_id,
            allowed_tools=allowed,
            profile=context.profile or profile,
            metadata=merged_metadata,
        )

    async def run(
        self,
        request: ChatRequest,
        context: ToolContext | None = None,
        *,
        timeout_s: float | None = None,
        input_source: object | None = None,
        pending_inputs: object | None = None,
    ) -> ToolLoopResult:
        source = self._resolve_input_source(input_source, pending_inputs)
        effective_timeout = self._timeout_s if timeout_s is None else _validate_timeout(timeout_s)
        coroutine = self._run(request, context or ToolContext(), source)
        if effective_timeout is None:
            return await coroutine
        try:
            return await asyncio.wait_for(coroutine, timeout=effective_timeout)
        except TimeoutError as error:
            raise ToolLoopTimeoutError(f"tool loop timed out after {effective_timeout}s") from error

    async def execute(
        self,
        request: ChatRequest,
        context: ToolContext | None = None,
        *,
        timeout_s: float | None = None,
        input_source: object | None = None,
        pending_inputs: object | None = None,
    ) -> ToolLoopResult:
        return await self.run(
            request,
            context,
            timeout_s=timeout_s,
            input_source=input_source,
            pending_inputs=pending_inputs,
        )

    async def stream(
        self,
        request: ChatRequest,
        context: ToolContext | None = None,
        *,
        timeout_s: float | None = None,
        input_source: object | None = None,
        pending_inputs: object | None = None,
    ) -> AsyncIterator[ToolStreamEvent]:
        """Streaming loop: delta* → tool calls/results → done/error.

        Ожидаемые ошибки цикла (policy/approval/limit/timeout/model) отдаются
        событием ERROR с `result`, не исключением; sync `run` сохраняет raise.
        """
        source = self._resolve_input_source(input_source, pending_inputs)
        effective_timeout = self._timeout_s if timeout_s is None else _validate_timeout(timeout_s)
        state: dict[str, object] = {"steps": [], "usage": None, "iteration": 0}
        try:
            async with asyncio.timeout(effective_timeout):
                async for event in self._stream_impl(
                    request,
                    context or ToolContext(),
                    state,
                    source,
                ):
                    yield event
        except TimeoutError:
            result = self._error_result(
                state,
                stop_reason="timeout",
                error=f"tool loop timed out after {effective_timeout}s",
            )
            raw_iteration = state.get("iteration", 0)
            timed_out_iteration = raw_iteration if isinstance(raw_iteration, int) else 0
            yield ToolStreamEvent(
                kind=ToolStreamKind.ERROR,
                iteration=max(1, timed_out_iteration),
                error=result.error,
                stop_reason=result.stop_reason,
                result=result,
            )

    async def run_stream(
        self,
        request: ChatRequest,
        context: ToolContext | None = None,
        *,
        timeout_s: float | None = None,
        input_source: object | None = None,
        pending_inputs: object | None = None,
    ) -> ToolLoopResult:
        """Собрать streaming events в итоговый ToolLoopResult."""
        final: ToolLoopResult | None = None
        async for event in self.stream(
            request,
            context,
            timeout_s=timeout_s,
            input_source=input_source,
            pending_inputs=pending_inputs,
        ):
            if event.result is not None:
                final = event.result
        if final is None:
            raise ToolLoopError("tool stream ended without result")
        return final

    def _available_tools(self, request: ChatRequest) -> tuple[ToolSpec, ...]:
        base = request.tools or self._dispatcher.registry.tools
        return filter_tools_for_profile(base, request.profile)

    def _ensure_tool_visible(
        self,
        request: ChatRequest,
        available_tools: tuple[ToolSpec, ...],
        call: ToolCall,
    ) -> None:
        profile = request.profile
        if profile is None or not profile.tools:
            return
        allowed = {spec.name for spec in available_tools}
        if call.name not in allowed:
            raise PolicyDeniedError(f"tool {call.name!r} is not visible in session profile")

    async def _resolve_step_description(
        self,
        call: ToolCall,
        spec: ToolSpec | None,
    ) -> tuple[str | None, DescriptionSource, TokenUsage | None, bool]:
        if call.description is not None and call.description.strip():
            return call.description.strip(), DescriptionSource.AGENT, None, False
        usage: TokenUsage | None = None
        if self._description_generator is not None:
            try:
                generated = await self._description_generator.generate(call, spec)
                usage = self._description_generator.take_last_usage()
            except Exception:  # noqa: BLE001 - генератор не должен ломать tool call
                generated = None
                usage = None
            if generated:
                return generated, DescriptionSource.GENERATOR, usage, False
        if spec is not None and spec.description_required:
            return None, DescriptionSource.NONE, usage, True
        description, source = resolve_tool_step_description(call, spec)
        return description, source, usage, False

    def _tool_spec(self, call: ToolCall) -> ToolSpec | None:
        try:
            return self._dispatcher.registry.get_spec(call.name)
        except ToolNotFoundError:
            return None

    def _spec_for_result(self, result: ToolResult) -> ToolSpec | None:
        try:
            return self._dispatcher.registry.get_spec(result.name)
        except ToolNotFoundError:
            return None

    def _resolve_input_source(
        self,
        input_source: object | None,
        pending_inputs: object | None,
    ) -> object | None:
        if input_source is not None and pending_inputs is not None:
            raise ValueError("pass input_source or pending_inputs, not both")
        if input_source is not None:
            return input_source
        if pending_inputs is not None:
            return pending_inputs
        return self._input_source

    @staticmethod
    def _source_args(
        callable_obj: Callable[..., Any],
        request: ChatRequest,
        context: ToolContext,
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        try:
            signature = inspect.signature(callable_obj)
        except (TypeError, ValueError):
            return (), {}
        positional = [
            parameter
            for parameter in signature.parameters.values()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            parameter.kind is inspect.Parameter.VAR_POSITIONAL
            for parameter in signature.parameters.values()
        )
        if not positional and not has_varargs:
            args: tuple[Any, ...] = ()
        elif len(positional) == 1 or (not positional and has_varargs):
            first_name = positional[0].name if positional else ""
            args = (context,) if first_name in ("context", "tool_context", "ctx") else (request,)
        else:
            args = (request, context)
        kwargs: dict[str, Any] = {}
        for parameter in signature.parameters.values():
            if parameter.kind is not inspect.Parameter.KEYWORD_ONLY:
                continue
            if parameter.name in ("request", "chat_request"):
                kwargs[parameter.name] = request
            elif parameter.name in ("context", "tool_context"):
                kwargs[parameter.name] = context
        return args, kwargs

    @staticmethod
    def _source_callable(source: object) -> Callable[..., Any] | None:
        if callable(source):
            return source
        for name in (
            "pending_inputs",
            "drain_pending",
            "drain_inputs",
            "drain",
            "take_pending",
            "take_inputs",
            "pop_pending",
            "pop_inputs",
            "next_pending",
            "next_inputs",
            "get_pending",
            "poll",
            "pull",
        ):
            candidate = getattr(source, name, None)
            if callable(candidate):
                return cast(Callable[..., Any], candidate)
        if hasattr(source, "__aiter__"):
            return None
        raise TypeError("input_source must be callable or a pending inputs provider")

    @staticmethod
    async def _close_input_source(source: object) -> None:
        for name in ("aclose", "close"):
            closer = getattr(source, name, None)
            if callable(closer):
                with contextlib.suppress(Exception):
                    await _maybe_await(closer())
                return

    @staticmethod
    def _blob_ref_from_input(raw: object) -> BlobRef:
        if isinstance(raw, BlobRef):
            return raw
        if isinstance(raw, Mapping):
            return BlobRef(
                sha256=str(raw["sha256"]),
                media_type=str(raw["media_type"]),
                size=int(raw["size"]),
            )
        raise ValueError("user input attachment must be BlobRef or mapping")

    def _normalize_input(
        self,
        raw: object,
        request: ChatRequest,
        iteration: int,
        index: int,
    ) -> UserInputStep:
        if isinstance(raw, UserInputStep):
            step = raw
        elif isinstance(raw, Mapping):
            data = dict(raw)
            message_id = data.get("message_id")
            if not isinstance(message_id, str) or not message_id.strip():
                raise ValueError("input_source item requires message_id")
            raw_attachments = data.get("attachments") or ()
            if isinstance(raw_attachments, (str, bytes)) or not isinstance(
                raw_attachments, Iterable
            ):
                raise ValueError("input_source attachments must be iterable")
            attachments = tuple(self._blob_ref_from_input(item) for item in raw_attachments)
            actor = data.get("actor", Actor.USER)
            status = data.get("status", UserInputStatus.DELIVERED)
            step = UserInputStep(
                message_id=message_id,
                inbox_id=(None if data.get("inbox_id") is None else str(data["inbox_id"])),
                text=None if data.get("text") is None else str(data["text"]),
                attachments=attachments,
                input=data.get("input"),
                actor=actor if isinstance(actor, Actor) else Actor(str(actor)),
                status=(
                    status if isinstance(status, UserInputStatus) else UserInputStatus(str(status))
                ),
                iteration=iteration,
                session_id=(
                    SessionId(str(request.session.id))
                    if data.get("session_id") is None
                    else SessionId(str(data["session_id"]))
                ),
                turn_id=(None if data.get("turn_id") is None else TurnId(str(data["turn_id"]))),
                exchange_id=(None if data.get("exchange_id") is None else str(data["exchange_id"])),
            )
        elif isinstance(raw, str):
            step = UserInputStep(
                message_id=f"input-{iteration}-{index}",
                text=raw,
                session_id=SessionId(str(request.session.id)),
                iteration=iteration,
            )
        else:
            raise ValueError("input_source items must be UserInputStep, mapping or str")
        if step.session_id is None:
            step = replace(step, session_id=SessionId(str(request.session.id)))
        if step.iteration != iteration:
            step = replace(step, iteration=iteration)
        return step

    @staticmethod
    def _user_input_event_text(step: UserInputStep) -> str:
        if step.text is not None:
            return step.text
        if step.input is not None:
            return json.dumps(
                step.input,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        if step.attachments:
            return " ".join(
                f"blob://{item.sha256} ({item.media_type})" for item in step.attachments
            )
        return ""

    @staticmethod
    def _render_user_input(step: UserInputStep) -> str:
        if step.text is not None:
            content = step.text
        elif step.input is not None:
            content = json.dumps(
                step.input,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        elif step.attachments:
            content = " ".join(
                f"blob://{item.sha256} ({item.media_type})" for item in step.attachments
            )
        else:
            content = ""
        meta = f"[user_input role={step.role} actor={step.actor.value} message_id={step.message_id}"
        if step.inbox_id is not None:
            meta += f" inbox_id={step.inbox_id}"
        meta += "]"
        return f"{meta}\n{content}"

    async def _drain_input_source(
        self,
        source: object | None,
        request: ChatRequest,
        context: ToolContext,
        *,
        iteration: int,
        partial: list[UserInputStep],
    ) -> list[UserInputStep]:
        if source is None:
            return []
        close_source = True
        try:
            target = self._source_callable(source)
            if target is None:
                value: object = source
            else:
                args, kwargs = self._source_args(target, request, context)
                value = target(*args, **kwargs)
                value = await _maybe_await(value)
            if value is None:
                return []
            if hasattr(value, "__aiter__"):
                collected: list[UserInputStep] = []
                try:
                    async for item in cast(AsyncIterator[object], value):
                        step = self._normalize_input(
                            item,
                            request,
                            iteration,
                            len(collected),
                        )
                        collected.append(step)
                        partial.append(step)
                except BaseException:
                    closer = getattr(value, "aclose", None)
                    if callable(closer):
                        await _maybe_await(closer())
                    raise
                return collected
            if isinstance(value, UserInputStep | Mapping | str):
                raw_items: list[object] = [value]
            elif isinstance(value, Iterable) and not isinstance(value, bytes | bytearray):
                raw_items = list(value)
            else:
                raw_items = [value]
            collected = []
            for idx, item in enumerate(raw_items):
                step = self._normalize_input(item, request, iteration, idx)
                collected.append(step)
                partial.append(step)
            return collected
        except BaseException:
            if close_source:
                await self._close_input_source(source)
            raise

    async def _inject_pending_inputs(
        self,
        current: ChatRequest,
        context: ToolContext,
        state: dict[str, object],
        steps: list[Step],
        *,
        iteration: int,
        result_blocks: list[ContentBlock],
        source: object | None,
    ) -> tuple[ChatRequest, list[UserInputStep]]:
        if source is None:
            return current, []
        partial: list[UserInputStep] = []
        try:
            fetched = await self._drain_input_source(
                source,
                current,
                context,
                iteration=iteration,
                partial=partial,
            )
        except BaseException:
            for item in partial:
                steps.append(replace(item, status=UserInputStatus.CANCELLED))
            state["steps"] = list(steps)
            raise
        existing_messages = list(current.user_messages)
        seen_ids = {item.message_id for item in existing_messages}
        new_steps: list[UserInputStep] = []
        delivered: list[UserInputStep] = []
        for item in fetched:
            if item.message_id in seen_ids:
                continue
            seen_ids.add(item.message_id)
            steps.append(item)
            state["steps"] = list(steps)
            new_steps.append(item)
            if item.status is UserInputStatus.DELIVERED:
                delivered.append(item)
        if delivered:
            existing_messages.extend(delivered)
            rendered = [self._render_user_input(item) for item in delivered]
            for rendered_item in rendered:
                result_blocks.append(TextBlock(rendered_item))
            addition = "\n\n".join(rendered)
            prompt = f"{current.prompt}\n\n{addition}" if current.prompt.strip() else addition
            current = replace(
                current,
                prompt=prompt,
                content=tuple(result_blocks),
                blocks=tuple(result_blocks),
                messages=tuple(existing_messages),
                user_messages=tuple(existing_messages),
            )
        return current, new_steps

    async def _stream_impl(
        self,
        request: ChatRequest,
        context: ToolContext,
        state: dict[str, object],
        source: object | None = None,
    ) -> AsyncIterator[ToolStreamEvent]:
        available_tools = self._available_tools(request)
        model_results: list[ToolResult] = [
            await self._bound_tool_result(item, self._spec_for_result(item))
            for item in request.tool_results
        ]
        current = replace(
            request,
            tools=tuple(available_tools),
            tool_results=tuple(model_results),
        )
        steps: list[Step] = []
        all_calls: list[ToolCall] = list(request.tool_calls)
        result_blocks: list[ContentBlock] = list(current.blocks)
        usage: TokenUsage | None = None

        for iteration in range(1, self._max_iterations + 1):
            state["iteration"] = iteration
            try:
                current, injected = await self._inject_pending_inputs(
                    current,
                    context,
                    state,
                    steps,
                    iteration=iteration,
                    result_blocks=result_blocks,
                    source=source,
                )
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
                result = self._error_result(
                    state,
                    stop_reason="cancelled",
                    error="input source cancelled",
                    usage=usage,
                    iteration=iteration,
                )
                yield ToolStreamEvent(
                    kind=ToolStreamKind.ERROR,
                    iteration=iteration,
                    error=result.error,
                    stop_reason=result.stop_reason,
                    result=result,
                )
                return
            except Exception as error:
                result = self._error_result(
                    state,
                    stop_reason=_stream_stop_reason(error),
                    error=str(error),
                    usage=usage,
                    iteration=iteration,
                )
                yield ToolStreamEvent(
                    kind=ToolStreamKind.ERROR,
                    iteration=iteration,
                    error=result.error,
                    stop_reason=result.stop_reason,
                    result=result,
                )
                return
            for injected_step in injected:
                yield ToolStreamEvent(
                    kind=ToolStreamKind.USER_INPUT,
                    iteration=iteration,
                    text=self._user_input_event_text(injected_step),
                    user_input=injected_step,
                )
            parts: list[str] = []
            calls: list[ToolCall] = []
            turn_usage: TokenUsage | None = None
            try:
                async for chunk in self._stream_chunks(current):
                    if chunk.usage is not None:
                        turn_usage = _add_usage(turn_usage, chunk.usage)
                    if chunk.text:
                        parts.append(chunk.text)
                        yield ToolStreamEvent(
                            kind=ToolStreamKind.DELTA,
                            iteration=iteration,
                            text=chunk.text,
                            usage=chunk.usage,
                        )
                    for raw_call in chunk.tool_calls:
                        call = normalize_tool_call_description(raw_call)
                        calls.append(call)
                        yield ToolStreamEvent(
                            kind=ToolStreamKind.TOOL_CALL,
                            iteration=iteration,
                            tool_call=call,
                        )
            except Exception as error:
                usage = _add_usage(usage, turn_usage)
                state["usage"] = usage
                result = self._error_result(
                    state,
                    stop_reason=_stream_stop_reason(error),
                    error=str(error),
                    approval_id=getattr(error, "approval_id", None),
                    usage=usage,
                    iteration=iteration,
                )
                yield ToolStreamEvent(
                    kind=ToolStreamKind.ERROR,
                    iteration=iteration,
                    error=result.error,
                    approval_id=result.approval_id,
                    stop_reason=result.stop_reason,
                    result=result,
                )
                return

            usage = _add_usage(usage, turn_usage)
            state["usage"] = usage
            if not calls:
                text = "".join(parts)
                if not text.strip():
                    result = self._error_result(
                        state,
                        stop_reason="error",
                        error="model stream returned no text",
                        usage=usage,
                        iteration=iteration,
                    )
                    yield ToolStreamEvent(
                        kind=ToolStreamKind.ERROR,
                        iteration=iteration,
                        error=result.error,
                        stop_reason=result.stop_reason,
                        result=result,
                    )
                    return
                reply = ResponderReply(text=text, usage=usage)
                result = ToolLoopResult(
                    reply=reply,
                    steps=tuple(steps),
                    iterations=iteration,
                    usage=usage,
                    stop_reason="final",
                )
                yield ToolStreamEvent(
                    kind=ToolStreamKind.DONE,
                    iteration=iteration,
                    text=text,
                    usage=usage,
                    result=result,
                )
                return

            if iteration >= self._max_iterations:
                result = self._error_result(
                    state,
                    stop_reason="limit",
                    error=f"tool loop exceeded max_iterations={self._max_iterations}",
                    usage=usage,
                    iteration=iteration,
                )
                yield ToolStreamEvent(
                    kind=ToolStreamKind.ERROR,
                    iteration=iteration,
                    error=result.error,
                    stop_reason=result.stop_reason,
                    result=result,
                )
                return

            for call in calls:
                try:
                    self._ensure_tool_visible(request, available_tools, call)
                    spec = self._tool_spec(call)
                    (
                        step_description,
                        description_source,
                        description_usage,
                        description_missing,
                    ) = await self._resolve_step_description(call, spec)
                    usage = _add_usage(usage, description_usage)
                    state["usage"] = usage
                    if description_missing:
                        tool_result = ToolResult(
                            call_id=call.id,
                            name=call.name,
                            ok=False,
                            error=f"tool {call.name!r} requires description",
                            status=ToolResultStatus.OK,
                            error_code="description_required",
                        )
                    else:
                        dispatch_call = call
                        if (
                            spec is not None
                            and spec.description_required
                            and description_source is DescriptionSource.GENERATOR
                            and step_description is not None
                        ):
                            dispatch_call = replace(call, description=step_description)
                        tool_result = await self._dispatcher.execute(
                            dispatch_call,
                            self._context_for_request(request, context),
                        )
                except Exception as error:
                    result = self._error_result(
                        state,
                        stop_reason=_stream_stop_reason(error),
                        error=str(error),
                        approval_id=getattr(error, "approval_id", None),
                        usage=usage,
                        iteration=iteration,
                    )
                    yield ToolStreamEvent(
                        kind=ToolStreamKind.ERROR,
                        iteration=iteration,
                        error=result.error,
                        approval_id=result.approval_id,
                        stop_reason=result.stop_reason,
                        result=result,
                    )
                    return
                steps.append(
                    ToolStep(
                        iteration=iteration,
                        tool_call=call,
                        tool_result=tool_result,
                        model_text="".join(parts),
                        description=step_description,
                        description_source=description_source,
                    )
                )
                all_calls.append(call)
                state["steps"] = list(steps)
                model_results.append(await self._bound_tool_result(tool_result, spec))
                _append_image_block(result_blocks, tool_result)
                yield ToolStreamEvent(
                    kind=ToolStreamKind.TOOL_RESULT,
                    iteration=iteration,
                    tool_call=call,
                    tool_result=tool_result,
                    error_code=tool_result.error_code,
                )
            current = replace(
                current,
                content=tuple(result_blocks),
                blocks=tuple(result_blocks),
                tool_calls=tuple(all_calls),
                tool_results=tuple(model_results),
            )

        result = self._error_result(
            state,
            stop_reason="limit",
            error=f"tool loop exceeded max_iterations={self._max_iterations}",
            usage=usage,
            iteration=self._max_iterations,
        )
        yield ToolStreamEvent(
            kind=ToolStreamKind.ERROR,
            iteration=self._max_iterations,
            error=result.error,
            stop_reason=result.stop_reason,
            result=result,
        )

    async def _stream_chunks(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        method = getattr(self._model, "stream", None)
        if callable(method):
            raw = method(request)
            if inspect.isawaitable(raw):
                raw = await raw
            async for chunk in raw:
                if not isinstance(chunk, StreamChunk):
                    raise TypeError("model provider stream must yield StreamChunk")
                yield chunk
            return
        reply = await self._complete(request)
        yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

    def _error_result(
        self,
        state: dict[str, object],
        *,
        stop_reason: str,
        error: str | None,
        approval_id: str | None = None,
        usage: TokenUsage | None = None,
        iteration: int | None = None,
    ) -> ToolLoopResult:
        raw_steps = state.get("steps", [])
        steps = raw_steps if isinstance(raw_steps, list) else []
        raw_usage = usage if usage is not None else state.get("usage")
        raw_iteration = state.get("iteration", 1)
        state_iteration = raw_iteration if isinstance(raw_iteration, int) else 1
        iterations = iteration if iteration is not None else state_iteration
        return ToolLoopResult(
            reply=None,
            steps=tuple(steps),
            iterations=max(1, iterations),
            usage=raw_usage if isinstance(raw_usage, TokenUsage) else None,
            stop_reason=stop_reason,
            error=error,
            approval_id=approval_id,
        )

    async def _run(
        self,
        request: ChatRequest,
        context: ToolContext,
        source: object | None = None,
    ) -> ToolLoopResult:
        available_tools = self._available_tools(request)
        model_results: list[ToolResult] = [
            await self._bound_tool_result(item, self._spec_for_result(item))
            for item in request.tool_results
        ]
        current = replace(
            request,
            tools=tuple(available_tools),
            tool_results=tuple(model_results),
        )
        steps: list[Step] = []
        all_calls: list[ToolCall] = list(request.tool_calls)
        result_blocks: list[ContentBlock] = list(current.blocks)
        usage: TokenUsage | None = None

        for iteration in range(1, self._max_iterations + 1):
            current, _injected = await self._inject_pending_inputs(
                current,
                context,
                {"steps": list(steps)},
                steps,
                iteration=iteration,
                result_blocks=result_blocks,
                source=source,
            )
            reply = await self._complete(current)
            usage = _add_usage(usage, reply.usage)
            if not reply.tool_calls:
                return ToolLoopResult(
                    reply=reply,
                    steps=tuple(steps),
                    iterations=iteration,
                    usage=usage,
                )
            if iteration >= self._max_iterations:
                raise ToolLoopLimitError(
                    f"tool loop exceeded max_iterations={self._max_iterations}"
                )
            for raw_call in reply.tool_calls:
                call = normalize_tool_call_description(raw_call)
                self._ensure_tool_visible(request, available_tools, call)
                spec = self._tool_spec(call)
                (
                    step_description,
                    description_source,
                    description_usage,
                    description_missing,
                ) = await self._resolve_step_description(call, spec)
                usage = _add_usage(usage, description_usage)
                if description_missing:
                    result = ToolResult(
                        call_id=call.id,
                        name=call.name,
                        ok=False,
                        error=f"tool {call.name!r} requires description",
                        status=ToolResultStatus.OK,
                        error_code="description_required",
                    )
                else:
                    dispatch_call = call
                    if (
                        spec is not None
                        and spec.description_required
                        and description_source is DescriptionSource.GENERATOR
                        and step_description is not None
                    ):
                        dispatch_call = replace(call, description=step_description)
                    result = await self._dispatcher.execute(
                        dispatch_call,
                        self._context_for_request(request, context),
                    )
                steps.append(
                    ToolStep(
                        iteration=iteration,
                        tool_call=call,
                        tool_result=result,
                        model_text=reply.text,
                        description=step_description,
                        description_source=description_source,
                    )
                )
                all_calls.append(call)
                model_results.append(await self._bound_tool_result(result, spec))
                _append_image_block(result_blocks, result)
            current = replace(
                current,
                content=tuple(result_blocks),
                blocks=tuple(result_blocks),
                tool_calls=tuple(all_calls),
                tool_results=tuple(model_results),
            )

        raise ToolLoopLimitError(  # pragma: no cover - цикл всегда возвращается или бросает выше
            f"tool loop exceeded max_iterations={self._max_iterations}"
        )

    async def _complete(self, request: ChatRequest) -> ResponderReply:
        method = getattr(self._model, "complete", None)
        if not callable(method):
            method = getattr(self._model, "respond", None)
        if not callable(method):
            raise TypeError("model provider must implement complete() or respond()")
        raw = await _maybe_await(method(request))
        if not isinstance(raw, ResponderReply):
            raise TypeError("model provider must return ResponderReply")
        return raw


SpillRef = ToolSpillRef
SpillSink = ToolSpillSink

__all__ = [
    "DEFAULT_MAX_RESULT_TOKENS",
    "SpillRef",
    "SpillSink",
    "ToolLoop",
    "ToolSpillRef",
    "ToolSpillSink",
]
