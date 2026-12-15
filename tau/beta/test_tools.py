"""tau/beta: tool plugin contract, registry/discovery и dispatcher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolNotExecutableError,
    ToolNotFoundError,
    ToolPolicyDecision,
    ToolResult,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import (
    TOOL_ENTRY_GROUP,
    ToolDispatcher,
    ToolRegistration,
    ToolRegistry,
)


class EchoTool:
    manifest = ToolManifest(
        name="echo",
        description="Echo input text",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        risk=ToolRisk.READ,
        requires_approval=False,
        scopes=("test",),
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        assert context.scopes == frozenset({"test"})
        return ToolResult(ok=True, output=f"echo:{arguments['text']}")


class DangerTool:
    manifest = ToolManifest(
        name="danger",
        description="Dangerous operation",
        input_schema={"type": "object"},
        risk=ToolRisk.EXECUTE,
        requires_approval=True,
        scopes=("test",),
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output="done")


class BrokenTool:
    manifest = ToolManifest(
        name="broken",
        description="Always fails",
        risk=ToolRisk.READ,
        scopes=("test",),
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        raise RuntimeError("boom")


class ManifestOnlyTool:
    manifest = ToolManifest(
        name="manifest_only",
        description="No handler",
        risk=ToolRisk.READ,
        scopes=("test",),
    )


class WrapperTool:
    manifest = ToolManifest(
        name="git",
        description="Git tool family",
        tools=(
            ToolSpec(
                name="git.status_read",
                description="Read status",
                input_schema={"type": "object"},
                risk=ToolRisk.READ,
                scopes=("test",),
            ),
        ),
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output={"args": arguments})


@dataclass
class FakePoint:
    name: str
    group: str
    loaded: Any

    def load(self) -> Any:
        return self.loaded


class DenyPolicy:
    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        return ToolPolicyDecision(allowed=False, reason="denied by policy")


class AllowGate:
    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        return True


def test_tool_manifest_direct_and_wrapped() -> None:
    direct = EchoTool.manifest
    assert isinstance(direct, ToolManifest)
    assert direct.specs[0].name == "echo"
    assert direct.specs[0].risk is ToolRisk.READ
    assert direct.specs[0].scopes == ("test",)

    wrapped = WrapperTool.manifest
    assert wrapped.name == "git"
    assert [spec.name for spec in wrapped.specs] == ["git.status_read"]

    with pytest.raises(ValueError):
        ToolSpec(name="Bad Name", description="x")
    with pytest.raises(ValueError):
        ToolSpec(name="ok", description="x", scopes=("a", "a"))
    with pytest.raises(ValueError):
        ToolManifest(name="ok", description="x", risk=ToolRisk.READ, requires_contract="")


def test_registry_discovers_builtin_and_entry_point() -> None:
    point = FakePoint(name="remote", group=TOOL_ENTRY_GROUP, loaded=WrapperTool())
    other = FakePoint(name="ignored", group="other.group", loaded=EchoTool())
    registry = ToolRegistry([point, other], builtins=[EchoTool()])

    assert [spec.name for spec in registry.tools] == ["echo", "git.status_read"]
    assert isinstance(registry.get("echo"), ToolRegistration)
    assert registry.get_spec("git.status_read").risk is ToolRisk.READ
    assert "echo" in registry
    assert len(registry) == 2
    assert registry.rejected == ()
    assert {manifest.name for manifest in registry.manifests} == {"echo", "git"}


def test_registry_rejects_bad_contract_and_duplicates() -> None:
    bad = ToolManifest(
        name="bad_contract",
        description="future ABI",
        requires_contract=">=2,<3",
    )
    duplicate = EchoTool()
    registry = ToolRegistry(
        [
            FakePoint(name="bad", group=TOOL_ENTRY_GROUP, loaded=bad),
            FakePoint(name="dup", group=TOOL_ENTRY_GROUP, loaded=duplicate),
        ],
        builtins=[EchoTool()],
    )
    assert [spec.name for spec in registry.tools] == ["echo"]
    reasons = {item.name: item.reason for item in registry.rejected}
    assert "requires contract" in reasons["bad"]
    assert reasons["dup"] == "duplicate tool name"
    with pytest.raises(ToolNotFoundError):
        registry.get("missing")


async def test_dispatcher_executes_with_scopes_and_audit() -> None:
    events: list[Any] = []
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[EchoTool()]),
        audit_sink=events.append,
    )
    result = await dispatcher.execute(
        ToolCall(id="call-1", name="echo", arguments={"text": "hi"}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert result.ok is True
    assert result.call_id == "call-1"
    assert result.name == "echo"
    assert result.output == "echo:hi"
    assert len(events) == 1
    assert events[0].decision.value == "ok"
    assert events[0].input_hash.startswith("sha256:")
    assert events[0].output_hash is not None


async def test_dispatcher_checks_scopes_and_policy() -> None:
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[EchoTool()]),
        policy=DenyPolicy(),
    )
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(id="c1", name="echo", arguments={"text": "x"}),
            ToolContext(scopes=frozenset()),
        )
    assert dispatcher.audit[0].reason.startswith("missing scopes")

    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(id="c2", name="echo", arguments={"text": "x"}),
            ToolContext(scopes=frozenset({"test"})),
        )
    assert dispatcher.audit[1].reason == "denied by policy"


async def test_dispatcher_approval_and_errors() -> None:
    registry = ToolRegistry(builtins=[DangerTool(), EchoTool(), BrokenTool(), ManifestOnlyTool()])
    dispatcher = ToolDispatcher(registry)
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(
            ToolCall(id="c1", name="danger", arguments={}),
            ToolContext(scopes=frozenset({"test"})),
        )
    assert dispatcher.audit[-1].decision.value == "approval_required"

    allowed = ToolDispatcher(registry, approval_gate=AllowGate())
    result = await allowed.execute(
        ToolCall(id="c2", name="danger", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert result.ok and result.output == "done"

    echo = ToolDispatcher(registry)
    failed = await echo.execute(
        ToolCall(id="c3", name="broken", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert failed.ok is False
    assert failed.error == "boom"
    assert echo.audit[-1].decision.value == "error"

    with pytest.raises(ToolNotExecutableError):
        await echo.execute(
            ToolCall(id="c4", name="manifest_only", arguments={}),
            ToolContext(scopes=frozenset({"test"})),
        )
