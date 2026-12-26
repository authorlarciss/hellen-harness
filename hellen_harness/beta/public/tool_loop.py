"""Model/tool loop: sync run + streaming stream/run_stream.

Sync send использует run(); SessionService.send_stream использует stream().
TODO: runtime/UI stream wiring остаётся отдельным слоем.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
from collections.abc import AsyncIterator, Mapping
from dataclasses import replace
from typing import Any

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
    StreamChunk,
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
    normalize_tool_call_description,
    resolve_tool_step_description,
)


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
    ) -> None:
        self._model = model
        self._dispatcher = (
            dispatcher if isinstance(dispatcher, ToolDispatcher) else ToolDispatcher(dispatcher)
        )
        self._max_iterations = _validate_positive_int(max_iterations, what="max_iterations")
        self._timeout_s = _validate_timeout(timeout_s)
        self._description_generator = description_generator
        self._max_result_tokens = _validate_max_result_tokens(max_result_tokens)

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

    async def _bound_tool_result(self, result: ToolResult) -> ToolResult:
        limit = self._max_result_tokens
        if limit is None:
            return result
        raw = json.dumps(
            result.output,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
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
        reserve = await self._estimate_tokens(envelope)
        if reserve + await self._estimate_tokens(raw) <= limit:
            return result
        budget = max(1, limit - reserve)

        def encode_wrapper(preview: str) -> str:
            return json.dumps(
                {
                    "truncated": True,
                    "original_chars": len(raw),
                    "preview": preview,
                },
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )

        if await self._estimate_tokens(encode_wrapper("")) > budget:
            return replace(result, output={"truncated": True})
        low = 0
        high = len(raw)
        best = 0
        while low <= high:
            middle = (low + high) // 2
            if await self._estimate_tokens(encode_wrapper(raw[:middle])) <= budget:
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        preview = raw[:best]
        if best < len(raw):
            with_ellipsis = preview + "…"
            if await self._estimate_tokens(encode_wrapper(with_ellipsis)) <= budget:
                preview = with_ellipsis
        return replace(
            result,
            output={
                "truncated": True,
                "original_chars": len(raw),
                "preview": preview,
            },
        )

    def _context_for_request(
        self,
        request: ChatRequest,
        context: ToolContext,
    ) -> ToolContext:
        turn_id = context.turn_id
        if turn_id is None and request.user_turn is not None:
            candidate = str(request.user_turn.id)
            if candidate.strip():
                turn_id = candidate
        profile = request.profile
        if profile is None:
            if turn_id == context.turn_id:
                return context
            return replace(context, turn_id=turn_id)
        allowed = context.allowed_tools
        if allowed is None and profile.tools:
            allowed = frozenset(profile.tools)
        return replace(
            context,
            turn_id=turn_id,
            allowed_tools=allowed,
            profile=context.profile or profile,
        )

    async def run(
        self,
        request: ChatRequest,
        context: ToolContext | None = None,
        *,
        timeout_s: float | None = None,
    ) -> ToolLoopResult:
        effective_timeout = self._timeout_s if timeout_s is None else _validate_timeout(timeout_s)
        coroutine = self._run(request, context or ToolContext())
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
    ) -> ToolLoopResult:
        return await self.run(request, context, timeout_s=timeout_s)

    async def stream(
        self,
        request: ChatRequest,
        context: ToolContext | None = None,
        *,
        timeout_s: float | None = None,
    ) -> AsyncIterator[ToolStreamEvent]:
        """Streaming loop: delta* → tool calls/results → done/error.

        Ожидаемые ошибки цикла (policy/approval/limit/timeout/model) отдаются
        событием ERROR с `result`, не исключением; sync `run` сохраняет raise.
        """
        effective_timeout = self._timeout_s if timeout_s is None else _validate_timeout(timeout_s)
        state: dict[str, object] = {"steps": [], "usage": None, "iteration": 0}
        try:
            async with asyncio.timeout(effective_timeout):
                async for event in self._stream_impl(request, context or ToolContext(), state):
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
    ) -> ToolLoopResult:
        """Собрать streaming events в итоговый ToolLoopResult."""
        final: ToolLoopResult | None = None
        async for event in self.stream(request, context, timeout_s=timeout_s):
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

    async def _stream_impl(
        self,
        request: ChatRequest,
        context: ToolContext,
        state: dict[str, object],
    ) -> AsyncIterator[ToolStreamEvent]:
        available_tools = self._available_tools(request)
        model_results: list[ToolResult] = [
            await self._bound_tool_result(item) for item in request.tool_results
        ]
        current = replace(
            request,
            tools=tuple(available_tools),
            tool_results=tuple(model_results),
        )
        steps: list[ToolStep] = []
        all_calls: list[ToolCall] = list(request.tool_calls)
        result_blocks: list[ContentBlock] = list(current.blocks)
        usage: TokenUsage | None = None

        for iteration in range(1, self._max_iterations + 1):
            state["iteration"] = iteration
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
                model_results.append(await self._bound_tool_result(tool_result))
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

    async def _run(self, request: ChatRequest, context: ToolContext) -> ToolLoopResult:
        available_tools = self._available_tools(request)
        model_results: list[ToolResult] = [
            await self._bound_tool_result(item) for item in request.tool_results
        ]
        current = replace(
            request,
            tools=tuple(available_tools),
            tool_results=tuple(model_results),
        )
        steps: list[ToolStep] = []
        all_calls: list[ToolCall] = list(request.tool_calls)
        result_blocks: list[ContentBlock] = list(current.blocks)
        usage: TokenUsage | None = None

        for iteration in range(1, self._max_iterations + 1):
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
                model_results.append(await self._bound_tool_result(result))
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


__all__ = ["DEFAULT_MAX_RESULT_TOKENS", "ToolLoop"]
