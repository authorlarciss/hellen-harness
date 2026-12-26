"""tau/beta: ToolAuditEvent input_redacted safe preview and hash stability."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from hellen_harness.beta.public.redaction import (
    TOOL_AUDIT_INPUT_MAX_CHARS,
    redact_audit_input,
)
from hellen_harness.beta.public.tool_description import (
    redact_tool_arguments as description_redact,
)
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    ToolAuditEvent,
    ToolCall,
    ToolContext,
    ToolPolicyDecision,
    ToolResult,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class EchoSchemaTool:
    manifest = ToolSpec(
        name="echo_schema",
        description="Echo args",
        risk=ToolRisk.READ,
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output=arguments)


class OpenTool:
    manifest = ToolSpec(
        name="open_tool",
        description="Open args",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output={"ok": True})


class SlowTool:
    manifest = ToolSpec(
        name="slow_tool",
        description="Slow",
        risk=ToolRisk.READ,
        timeout_s=0.02,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        await asyncio.sleep(0.3)
        return ToolResult(ok=True, output="late")


class FailTool:
    manifest = ToolSpec(
        name="fail_tool",
        description="Fail",
        risk=ToolRisk.READ,
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        raise RuntimeError("boom")


class ScopedApprovalTool:
    manifest = ToolSpec(
        name="approval_tool",
        description="Needs scope and approval",
        risk=ToolRisk.WRITE,
        requires_approval=True,
        scopes=("special.scope",),
        input_schema={"type": "object"},
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output="approved")


class AllowPolicy:
    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        return ToolPolicyDecision(allowed=True, reason="ok")


async def test_audit_input_redacted_secrets_truncate_and_hash() -> None:
    call = ToolCall(
        id="c1",
        name="open_tool",
        arguments={
            "text": "hello",
            "api_key": "super-secret",
            "password": "pw-secret",
            "token": "token-secret",
            "blob_ref": "blob://" + "a" * 64,
            "image": "data:image/png;base64," + "A" * 100,
            "raw": b"bytes-secret",
            "long": "long value " * 300,
        },
    )
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[OpenTool()]))
    result = await dispatcher.execute(call)
    assert result.ok is True
    event = dispatcher.audit[-1]
    assert event.input_redacted is not None
    assert event.input_preview == event.input_redacted
    assert len(event.input_redacted) <= TOOL_AUDIT_INPUT_MAX_CHARS
    assert event.input_hash == call.input_hash
    preview = event.input_redacted
    assert "super-secret" not in preview
    assert "pw-secret" not in preview
    assert "token-secret" not in preview
    assert "blob://" not in preview
    assert "data:image" not in preview
    assert "base64" not in preview.lower()
    assert "bytes-secret" not in preview
    assert "<bytes:12>" in preview
    assert "long value " * 200 not in preview
    parsed = json.loads(preview)
    assert parsed["text"] == "hello"
    assert parsed["long"].endswith("…")
    assert "api_key" not in parsed
    assert description_redact({"path": "x"}) == {"path": "x"}


def test_audit_input_redacted_truncation_is_bounded_valid_json() -> None:
    arguments = {f"k{i}": "value-" + "z" * 100 for i in range(30)}
    preview = redact_audit_input(arguments)
    assert len(preview) <= TOOL_AUDIT_INPUT_MAX_CHARS
    assert "z" * 200 not in preview
    parsed = json.loads(preview)
    assert parsed.get("_truncated") is True
    assert "…" in preview
    with pytest.raises(ValueError):
        redact_audit_input({}, max_chars=0)


async def test_audit_events_all_have_input_redacted_and_description_hash() -> None:
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[EchoSchemaTool(), SlowTool(), FailTool(), ScopedApprovalTool()]),
        policy=AllowPolicy(),
    )
    # validation error
    invalid = await dispatcher.execute(
        ToolCall(id="c1", name="echo_schema", arguments={"api_key": "secret", "text": 1})
    )
    assert invalid.ok is False and dispatcher.audit[-1].input_redacted is not None
    assert "secret" not in dispatcher.audit[-1].input_redacted

    # unknown tool
    with pytest.raises(LookupError):
        await dispatcher.execute(ToolCall(id="c2", name="missing", arguments={"secret": "hidden"}))
    assert dispatcher.audit[-1].input_redacted is not None
    assert "hidden" not in dispatcher.audit[-1].input_redacted

    # permission denied (scope)
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(id="c3", name="approval_tool", arguments={"token": "scope-secret"}),
            ToolContext(scopes=frozenset()),
        )
    assert dispatcher.audit[-1].input_redacted is not None
    assert "scope-secret" not in dispatcher.audit[-1].input_redacted

    # approval required
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(
            ToolCall(id="c4", name="approval_tool", arguments={"token": "approve-secret"}),
            ToolContext(scopes=frozenset({"special.scope"})),
        )
    assert dispatcher.audit[-1].input_redacted is not None
    assert "approve-secret" not in dispatcher.audit[-1].input_redacted

    # timeout
    timed_out = await dispatcher.execute(
        ToolCall(id="c5", name="slow_tool", arguments={"secret": "timeout-secret"})
    )
    assert timed_out.ok is False
    assert dispatcher.audit[-1].input_redacted is not None
    assert "timeout-secret" not in dispatcher.audit[-1].input_redacted

    # handler error
    failed = await dispatcher.execute(
        ToolCall(id="c6", name="fail_tool", arguments={"secret": "handler-secret"})
    )
    assert failed.ok is False
    assert dispatcher.audit[-1].input_redacted is not None
    assert "handler-secret" not in dispatcher.audit[-1].input_redacted

    # reserved description doesn't change input_hash
    normalized = ToolCall(id="c7", name="echo_schema", arguments={"text": "hi"})
    expected_hash = normalized.input_hash
    success = await dispatcher.execute(
        ToolCall(
            id="c7",
            name="echo_schema",
            arguments={"text": "hi", "description": "reserved"},
        )
    )
    assert success.ok is True
    final_event = dispatcher.audit[-1]
    assert final_event.input_hash == expected_hash
    assert final_event.input_redacted is not None
    assert "reserved" in final_event.input_redacted

    # Every dispatcher audit event got a safe preview.
    assert all(event.input_redacted is not None for event in dispatcher.audit)
    assert len(dispatcher.audit[-1].input_redacted or "") <= TOOL_AUDIT_INPUT_MAX_CHARS


def test_audit_event_input_redacted_validation_and_preview_alias() -> None:
    event = ToolAuditEvent(
        call_id="c1",
        tool="echo",
        actor=__import__("hellen_alphabet.psi.contracts.alpha", fromlist=["Actor"]).Actor.USER,
        decision="ok",  # type: ignore[arg-type]
        input_redacted='{"text":"hi"}',
    )
    assert event.input_preview == '{"text":"hi"}'
    with pytest.raises(ValueError):
        ToolAuditEvent(
            call_id="c2",
            tool="echo",
            actor=__import__("hellen_alphabet.psi.contracts.alpha", fromlist=["Actor"]).Actor.USER,
            decision="ok",  # type: ignore[arg-type]
            input_redacted=123,  # type: ignore[arg-type]
        )
