"""tau/beta: ToolResult envelope, reserved description validation, profile visibility."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public import builtin_tools
from hellen_harness.beta.public.builtin_tools import WorkspaceTool
from hellen_harness.psi.contracts.alpha import (
    PolicyDeniedError,
    SessionProfile,
    ToolCall,
    ToolContext,
    ToolNotFoundError,
    ToolPolicyDecision,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class EchoArgsTool:
    manifest = ToolSpec(
        name="echo_args",
        description="Echo args",
        risk=ToolRisk.READ,
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    )

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls.append(dict(arguments))
        return ToolResult(ok=True, output=arguments)


class DescriptionRequiredTool:
    manifest = ToolSpec(
        name="desc_required",
        description="Description-required tool",
        risk=ToolRisk.READ,
        input_schema={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "description": {"type": "string", "minLength": 1},
            },
            "required": ["text", "description"],
            "additionalProperties": False,
        },
    )

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        self.calls.append(dict(arguments))
        return ToolResult(ok=True, output=arguments)


class FailingTool:
    manifest = ToolSpec(
        name="fail",
        description="Fail",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        raise RuntimeError("boom")


class SlowTool:
    manifest = ToolSpec(
        name="slow",
        description="Slow",
        risk=ToolRisk.READ,
        timeout_s=0.02,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        await asyncio.sleep(0.3)
        return ToolResult(ok=True, output="late")


class DomainFailureTool:
    manifest = ToolSpec(
        name="domain_fail",
        description="Domain fail",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(ok=False, error="not found")


class RecordingPolicy:
    def __init__(self, *, require_approval: bool = False) -> None:
        self.calls = 0
        self.require_approval = require_approval

    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        self.calls += 1
        return ToolPolicyDecision(
            allowed=True,
            requires_approval=self.require_approval,
            reason="allowed",
        )


class AllowGate:
    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        return True


def test_tool_result_status_defaults_and_preserve_fields() -> None:
    result = ToolResult(ok=False, output={"x": 1}, error="bad")
    assert result.status is ToolResultStatus.OK
    assert result.error_code is None
    assert result.ok is False and result.output == {"x": 1} and result.error == "bad"

    partial = ToolResult(
        ok=True,
        status=ToolResultStatus.PARTIAL,
        error_code="handler_error",
    )
    assert partial.status is ToolResultStatus.PARTIAL
    assert partial.error_code == "handler_error"
    assert ToolResultStatus.UNKNOWN.value == "unknown"
    with pytest.raises(ValueError):
        ToolResult(status="weird")  # type: ignore[arg-type]


async def test_dispatcher_error_codes_and_statuses() -> None:
    registry = ToolRegistry(
        builtins=[EchoArgsTool(), FailingTool(), SlowTool(), DomainFailureTool()]
    )
    dispatcher = ToolDispatcher(registry)

    invalid = await dispatcher.execute(
        ToolCall(id="c1", name="echo_args", arguments={}),
    )
    assert invalid.ok is False
    assert invalid.error_code == "invalid_arguments"
    assert invalid.status is ToolResultStatus.OK
    assert "required" in (invalid.error or "")
    assert dispatcher.audit[-1].error_code == "invalid_arguments"
    assert dispatcher.audit[-1].status is ToolResultStatus.OK

    with pytest.raises(ToolNotFoundError) as missing:
        await dispatcher.execute(ToolCall(id="c2", name="missing", arguments={}))
    assert getattr(missing.value, "error_code", None) == "unknown_tool"
    assert dispatcher.audit[-1].error_code == "unknown_tool"
    assert dispatcher.audit[-1].decision.value == "denied"

    with pytest.raises(PolicyDeniedError) as denied:
        await dispatcher.execute(
            ToolCall(id="c3", name="echo_args", arguments={"text": "x"}),
            ToolContext(allowed_tools=frozenset({"other"})),
        )
    assert getattr(denied.value, "error_code", None) == "permission_denied"
    assert dispatcher.audit[-1].error_code == "permission_denied"
    assert "not visible" in str(denied.value)

    failed = await dispatcher.execute(ToolCall(id="c4", name="fail", arguments={}))
    assert failed.ok is False
    assert failed.error_code == "handler_error"
    assert failed.status is ToolResultStatus.UNKNOWN
    assert dispatcher.audit[-1].error_code == "handler_error"
    audit_status = dispatcher.audit[-1].status
    assert audit_status is not None and audit_status.value == "unknown"

    timed_out = await dispatcher.execute(ToolCall(id="c5", name="slow", arguments={}))
    assert timed_out.ok is False
    assert timed_out.error_code == "timeout"
    assert timed_out.status is ToolResultStatus.UNKNOWN
    assert dispatcher.audit[-1].error_code == "timeout"
    audit_status = dispatcher.audit[-1].status
    assert audit_status is not None and audit_status.value == "unknown"

    domain = await dispatcher.execute(ToolCall(id="c6", name="domain_fail", arguments={}))
    assert domain.ok is False
    assert domain.error_code == "handler_error"
    assert domain.error == "not found"


async def test_schema_validation_accounts_for_reserved_description() -> None:
    echo = EchoArgsTool()
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[echo]))
    result = await dispatcher.execute(
        ToolCall(
            id="c1",
            name="echo_args",
            arguments={"text": "hi", "description": "reserved note"},
        )
    )
    assert result.ok is True
    assert echo.calls == [{"text": "hi"}]
    assert result.output == {"text": "hi"}

    required = DescriptionRequiredTool()
    dispatcher2 = ToolDispatcher(ToolRegistry(builtins=[required]))
    result2 = await dispatcher2.execute(
        ToolCall(
            id="c2",
            name="desc_required",
            arguments={"text": "hi", "description": "why"},
        )
    )
    assert result2.ok is True
    assert required.calls == [{"text": "hi"}]

    missing = await dispatcher2.execute(
        ToolCall(
            id="c3",
            name="desc_required",
            arguments={"text": "hi"},
        )
    )
    assert missing.ok is False
    assert missing.error_code == "invalid_arguments"
    assert "required" in (missing.error or "") and "description" in (missing.error or "")


async def test_dispatcher_profile_visibility_hidden_before_policy_handler() -> None:
    echo = EchoArgsTool()
    policy = RecordingPolicy()
    registry = ToolRegistry(builtins=[echo])
    dispatcher = ToolDispatcher(registry, policy=policy)

    with pytest.raises(PolicyDeniedError, match="not visible"):
        await dispatcher.execute(
            ToolCall(id="c1", name="echo_args", arguments={"text": "x"}),
            ToolContext(allowed_tools=frozenset({"some_other_tool"})),
        )
    assert policy.calls == 0
    assert echo.calls == []
    assert dispatcher.audit[-1].error_code == "permission_denied"
    assert dispatcher.audit[-1].reason == "tool not visible in profile"

    with pytest.raises(PolicyDeniedError, match="not visible"):
        await dispatcher.execute(
            ToolCall(id="c2", name="echo_args", arguments={"text": "x"}),
            ToolContext(profile=SessionProfile(tools=("other_scope",))),
        )
    assert policy.calls == 0
    assert echo.calls == []

    allowed = await dispatcher.execute(
        ToolCall(id="c3", name="echo_args", arguments={"text": "ok"}),
        ToolContext(profile=SessionProfile(tools=("echo_args",))),
    )
    assert allowed.ok is True and echo.calls == [{"text": "ok"}]


async def test_apply_patch_partial_status_when_apply_fails_midway(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global _apply_write_calls
    _apply_write_calls = 0
    root = tmp_path / "ws"
    root.mkdir()
    monkeypatch.setattr(builtin_tools, "_atomic_write", _flaky_atomic_write)
    tool = WorkspaceTool(root=root)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate(),
    )
    patch = """*** Begin Patch
*** Add File: one.txt
+one
*** Add File: two.txt
+two
*** End Patch"""
    result = await dispatcher.execute(
        ToolCall(id="p1", name="workspace.apply_patch", arguments={"input": patch}),
        ToolContext(scopes=frozenset({"workspace.read", "workspace.write"})),
    )
    assert result.ok is False
    assert result.status is ToolResultStatus.PARTIAL
    assert result.error_code == "handler_error"
    assert result.output["phase"] == "partial"
    assert (root / "one.txt").read_text(encoding="utf-8") == "one\n"
    assert not (root / "two.txt").exists()
    assert dispatcher.audit[-1].error_code == "handler_error"


_apply_write_calls = 0


def _flaky_atomic_write(path: Path, data: bytes) -> None:
    global _apply_write_calls
    _apply_write_calls += 1
    if _apply_write_calls == 2:
        raise OSError("simulated disk failure")
    path.write_bytes(data)
