"""tau/beta: ToolDispatcher preflight schema validation and timeouts."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from hellen_harness.beta.public.tool_schema import ToolValidationError, validate_tool_arguments
from hellen_harness.psi.contracts.alpha import (
    ToolCall,
    ToolContext,
    ToolPolicyDecision,
    ToolResult,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class SchemaTool:
    manifest = ToolSpec(
        name="validate_me",
        description="Schema validation target",
        risk=ToolRisk.READ,
        input_schema={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 5,
                    "pattern": "^[a-z]+$",
                },
                "count": {"type": "integer", "minimum": 1, "maximum": 3},
                "ratio": {"type": "number", "minimum": 0.5, "maximum": 2.0},
                "flag": {"type": "boolean"},
                "mode": {"type": "string", "enum": ["x", "y"]},
                "tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}},
                "nested": {
                    "type": "object",
                    "properties": {"inner": {"type": "string"}},
                    "required": ["inner"],
                    "additionalProperties": False,
                },
            },
            "required": ["name"],
            "additionalProperties": False,
            "title": "ignored",
            "x-custom": {"unknown": True},
        },
    )

    def __init__(self) -> None:
        self.calls = 0

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls += 1
        return ToolResult(ok=True, output={"args": arguments})


class RecordingPolicy:
    def __init__(self) -> None:
        self.calls = 0

    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        self.calls += 1
        return ToolPolicyDecision(allowed=True, reason="ok")


class AllowGate:
    def __init__(self) -> None:
        self.calls = 0

    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        self.calls += 1
        return True


class SlowAsyncTool:
    manifest = ToolSpec(
        name="slow_async",
        description="Slow async tool",
        risk=ToolRisk.READ,
        timeout_s=0.05,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        await asyncio.sleep(0.5)
        return ToolResult(ok=True, output="late")


class SlowSyncTool:
    manifest = ToolSpec(
        name="slow_sync",
        description="Slow sync tool",
        risk=ToolRisk.READ,
        timeout_s=0.05,
        input_schema={"type": "object"},
    )

    def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        time.sleep(0.3)
        return ToolResult(ok=True, output="late")


class FastSyncTool:
    manifest = ToolSpec(
        name="fast_sync",
        description="Fast sync tool",
        risk=ToolRisk.READ,
        timeout_s=0.5,
        input_schema={"type": "object"},
    )

    def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output="fast")


async def test_schema_validation_valid_and_unknown_keywords() -> None:
    tool = SchemaTool()
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[tool]))
    result = await dispatcher.execute(
        ToolCall(
            id="c1",
            name="validate_me",
            arguments={
                "name": "abc",
                "count": 2,
                "ratio": 1.5,
                "flag": True,
                "mode": "x",
                "tags": ["a", "b"],
                "nested": {"inner": "ok"},
            },
        )
    )
    assert result.ok is True
    assert tool.calls == 1

    # Unknown/malformed schema constraints shouldn't crash validation.
    validate_tool_arguments(
        {
            "type": "object",
            "properties": {
                "x": {
                    "type": "integer",
                    "format": "ignored",
                    "pattern": "[",
                    "unknown": 1,
                }
            },
            "required": "not-a-list",
            "additionalProperties": {"schema": "ignored"},
            "anyOf": [{"type": "string"}],
        },
        {"x": 1, "extra": "ignored"},
    )


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({}, "required"),
        ({"name": "a"}, "minLength"),
        ({"name": "abcdef"}, "maxLength"),
        ({"name": "ABC"}, "pattern"),
        ({"name": "ok", "count": "2"}, "type"),
        ({"name": "ok", "count": 0}, "minimum"),
        ({"name": "ok", "count": 4}, "maximum"),
        ({"name": "ok", "ratio": 0.1}, "minimum"),
        ({"name": "ok", "ratio": 3}, "maximum"),
        ({"name": "ok", "flag": 1}, "type"),
        ({"name": "ok", "mode": "z"}, "enum"),
        ({"name": "ok", "tags": ["a", "c"]}, "enum"),
        ({"name": "ok", "nested": {"inner": 1}}, "type"),
        ({"name": "ok", "nested": {"other": "x"}}, "required"),
        ({"name": "ok", "nested": {"inner": "x", "extra": 1}}, "additionalProperties"),
        ({"name": "ok", "extra": 1}, "additionalProperties"),
    ],
)
async def test_schema_validation_errors_before_policy_handler(
    arguments: dict[str, Any],
    fragment: str,
) -> None:
    tool = SchemaTool()
    policy = RecordingPolicy()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        policy=policy,
    )
    result = await dispatcher.execute(
        ToolCall(id="c1", name="validate_me", arguments=arguments),
    )
    assert result.ok is False
    assert result.error is not None
    assert fragment in result.error
    assert "invalid arguments" in result.error
    assert tool.calls == 0
    assert policy.calls == 0
    assert dispatcher.audit[-1].decision.value == "error"
    assert dispatcher.audit[-1].reason == "invalid arguments"

    with pytest.raises(ToolValidationError):
        validate_tool_arguments(tool.manifest.input_schema, arguments)


async def test_schema_validation_at_array_root_and_unknown_type() -> None:
    validate_tool_arguments(
        {"type": "array", "items": {"type": "integer", "minimum": 2}},
        [2, 3],
    )
    with pytest.raises(ToolValidationError, match="minimum"):
        validate_tool_arguments(
            {"type": "array", "items": {"type": "integer", "minimum": 2}},
            [1],
        )
    # Unknown type is ignored rather than crashing.
    validate_tool_arguments({"type": "future-type"}, "anything")


async def test_dispatcher_tool_timeout_async_and_sync() -> None:
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[SlowAsyncTool(), SlowSyncTool(), FastSyncTool()])
    )
    started = time.monotonic()
    async_result = await dispatcher.execute(
        ToolCall(id="t1", name="slow_async", arguments={}),
    )
    elapsed_async = time.monotonic() - started
    assert async_result.ok is False
    assert "timeout" in (async_result.error or "").lower()
    assert elapsed_async < 0.3
    assert dispatcher.audit[-1].decision.value == "error"
    assert dispatcher.audit[-1].reason == "timeout"

    sync_result = await dispatcher.execute(
        ToolCall(id="t2", name="slow_sync", arguments={}),
    )
    assert sync_result.ok is False
    assert "timeout" in (sync_result.error or "").lower()
    assert dispatcher.audit[-1].reason == "timeout"

    fast_result = await dispatcher.execute(
        ToolCall(id="t3", name="fast_sync", arguments={}),
    )
    assert fast_result.ok is True
    assert fast_result.output == "fast"
