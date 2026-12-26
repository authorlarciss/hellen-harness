"""tau/psi: build_runtime audit_sink wiring to fallback ToolDispatcher."""

from __future__ import annotations

from pathlib import Path

import pytest

from hellen_harness.beta.public.builtin_tools import WorkspaceTool
from hellen_harness.beta.public.tools import ToolDispatcher
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    PolicyDeniedError,
    ToolAuditEvent,
    ToolCall,
    ToolContext,
)
from hellen_harness.psi.contracts.beta import ToolRegistry


async def test_build_runtime_audit_sink_receives_all_dispatcher_events(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("hello", encoding="utf-8")
    events: list[ToolAuditEvent] = []
    registry = ToolRegistry(builtins=[WorkspaceTool(root=root)])
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        tool_registry=registry,
        audit_sink=events.append,
    )
    assert runtime.tool_loop is not None
    dispatcher = runtime.tool_loop.dispatcher
    ctx = ToolContext(scopes=frozenset({"workspace.read"}), cwd=str(root))

    success = await dispatcher.execute(
        ToolCall(id="ok", name="workspace.read", arguments={"path": "a.txt"}),
        ctx,
    )
    assert success.ok is True
    assert any(event.call_id == "ok" and event.decision.value == "ok" for event in events)

    validation = await dispatcher.execute(
        ToolCall(id="bad-args", name="workspace.read", arguments={}),
        ctx,
    )
    assert validation.ok is False
    assert validation.error_code == "invalid_arguments"
    assert any(
        event.call_id == "bad-args"
        and event.decision.value == "error"
        and event.error_code == "invalid_arguments"
        for event in events
    )

    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(id="denied", name="workspace.read", arguments={"path": "a.txt"}),
            ToolContext(scopes=frozenset(), cwd=str(root)),
        )
    assert any(
        event.call_id == "denied"
        and event.decision.value == "denied"
        and event.error_code == "permission_denied"
        for event in events
    )

    handler_error = await dispatcher.execute(
        ToolCall(id="handler-error", name="workspace.read", arguments={"path": "missing.txt"}),
        ctx,
    )
    assert handler_error.ok is False
    assert handler_error.error_code == "handler_error"
    assert any(
        event.call_id == "handler-error"
        and event.decision.value == "error"
        and event.error_code == "handler_error"
        for event in events
    )
    assert len(events) >= 4


async def test_build_runtime_audit_sink_for_tool_registry_dispatcher_branch(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("hello", encoding="utf-8")
    events: list[ToolAuditEvent] = []
    registry = ToolRegistry(builtins=[WorkspaceTool(root=root)])
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        tool_dispatcher=registry,
        audit_sink=events.append,
    )
    assert runtime.tool_loop is not None
    assert runtime.tool_loop.dispatcher.registry is registry
    result = await runtime.tool_loop.dispatcher.execute(
        ToolCall(id="reg-ok", name="workspace.read", arguments={"path": "a.txt"}),
        ToolContext(scopes=frozenset({"workspace.read"}), cwd=str(root)),
    )
    assert result.ok is True
    assert any(event.call_id == "reg-ok" for event in events)


async def test_build_runtime_audit_sink_preserves_custom_dispatcher_override(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("hello", encoding="utf-8")
    custom_events: list[ToolAuditEvent] = []
    runtime_events: list[ToolAuditEvent] = []
    registry = ToolRegistry(builtins=[WorkspaceTool(root=root)])
    custom = ToolDispatcher(registry, audit_sink=custom_events.append)
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        tool_dispatcher=custom,
        audit_sink=runtime_events.append,
    )
    assert runtime.tool_loop is not None
    assert runtime.tool_loop.dispatcher is custom
    assert runtime.tool_registry is registry
    result = await custom.execute(
        ToolCall(id="custom", name="workspace.read", arguments={"path": "a.txt"}),
        ToolContext(scopes=frozenset({"workspace.read"}), cwd=str(root)),
    )
    assert result.ok is True
    assert any(event.call_id == "custom" for event in custom_events)
    assert runtime_events == []


async def test_build_runtime_no_audit_sink_keeps_default_behavior(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("hello", encoding="utf-8")
    registry = ToolRegistry(builtins=[WorkspaceTool(root=root)])
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        tool_registry=registry,
    )
    assert runtime.tool_loop is not None
    dispatcher = runtime.tool_loop.dispatcher
    result = await dispatcher.execute(
        ToolCall(id="default", name="workspace.read", arguments={"path": "a.txt"}),
        ToolContext(scopes=frozenset({"workspace.read"}), cwd=str(root)),
    )
    assert result.ok is True
    assert any(event.call_id == "default" for event in dispatcher.audit)


async def test_build_runtime_audit_sink_only_enables_plugin_mode(tmp_path: Path) -> None:
    events: list[ToolAuditEvent] = []
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        audit_sink=events.append,
    )
    assert runtime.tool_registry is not None
    assert runtime.tool_loop is not None
    assert "workspace.read" in runtime.tool_registry
    assert "echo" in runtime.tool_registry
