"""Минимальный model/tool loop поверх IModelProvider и ToolDispatcher.

Не подключён к SessionService/stream/runtime: это отдельный сервис для
последующего wiring. TODO: встроить в агентный turn-цикл после того, как
ToolStep/ToolLoopResult получат архивное представление.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from dataclasses import replace

from hellen_harness.beta.public.tools import ToolDispatcher, ToolRegistry
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    IModelProvider,
    ResponderReply,
    TokenUsage,
    ToolContext,
    ToolLoopLimitError,
    ToolLoopResult,
    ToolLoopTimeoutError,
    ToolResult,
    ToolStep,
)


def _validate_positive_int(value: int, *, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{what} must be a positive integer")
    return value


def _validate_timeout(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout_s must be a positive number or None")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("timeout_s must be a positive finite number or None")
    return float(value)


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


class ToolLoop:
    """Минимальный цикл: model → tool calls → dispatcher → model → final."""

    def __init__(
        self,
        model: IModelProvider,
        dispatcher: ToolDispatcher | ToolRegistry,
        *,
        max_iterations: int = 8,
        timeout_s: float | None = None,
    ) -> None:
        self._model = model
        self._dispatcher = (
            dispatcher if isinstance(dispatcher, ToolDispatcher) else ToolDispatcher(dispatcher)
        )
        self._max_iterations = _validate_positive_int(max_iterations, what="max_iterations")
        self._timeout_s = _validate_timeout(timeout_s)

    @property
    def model(self) -> IModelProvider:
        return self._model

    @property
    def dispatcher(self) -> ToolDispatcher:
        return self._dispatcher

    @property
    def max_iterations(self) -> int:
        return self._max_iterations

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

    async def _run(self, request: ChatRequest, context: ToolContext) -> ToolLoopResult:
        available_tools = request.tools or self._dispatcher.registry.tools
        results: list[ToolResult] = list(request.tool_results)
        current = replace(
            request,
            tools=tuple(available_tools),
            tool_results=tuple(results),
        )
        steps: list[ToolStep] = []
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
            for call in reply.tool_calls:
                result = await self._dispatcher.execute(call, context)
                steps.append(
                    ToolStep(
                        iteration=iteration,
                        tool_call=call,
                        tool_result=result,
                        model_text=reply.text,
                    )
                )
                results.append(result)
            current = replace(current, tool_results=tuple(results))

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


__all__ = ["ToolLoop"]
