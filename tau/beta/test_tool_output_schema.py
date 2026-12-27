"""tau/beta: ToolSpec.output_schema validation and propagation."""

from __future__ import annotations

from typing import Any, cast

import pytest

from hellen_harness.beta.public.tool_schema import (
    ToolValidationError,
    validate_json_schema,
    validate_tool_output,
)
from hellen_harness.psi.contracts.alpha import (
    ToolAuditDecision,
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import (
    ToolDispatcher,
    ToolRegistry,
)
from hellen_harness.psi.contracts.beta import (
    validate_json_schema as exported_validate_json_schema,
)
from hellen_harness.psi.contracts.beta import (
    validate_tool_output as exported_validate_tool_output,
)


class OutputTool:
    def __init__(
        self,
        spec: ToolSpec,
        output: Any,
        *,
        result_factory: Any = None,
    ) -> None:
        self.manifest = spec
        self.output = output
        self.result_factory = result_factory
        self.calls = 0

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        self.calls += 1
        if self.result_factory is not None:
            return cast(ToolResult, self.result_factory(self.output))
        return ToolResult(ok=True, output=self.output)


def _spec(
    *,
    name: str = "output_tool",
    output_schema: Any = None,
    risk: ToolRisk = ToolRisk.READ,
    requires_approval: bool = False,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description="output schema tool",
        input_schema={"type": "object"},
        output_schema=output_schema,
        risk=risk,
        requires_approval=requires_approval,
        scopes=("test",),
    )


def test_output_schema_spec_manifest_registry_propagation_and_validation() -> None:
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    spec = _spec(output_schema=schema)
    assert spec.output_schema == schema
    # Copies mapping, doesn't alias caller dict.
    schema["additionalProperties"] = True
    assert spec.output_schema is not None
    assert spec.output_schema["additionalProperties"] is False

    direct_manifest = ToolManifest(
        name="direct_output",
        description="direct manifest",
        input_schema={},
        output_schema={"type": "array", "items": {"type": "string"}},
    )
    assert direct_manifest.specs[0].output_schema == {
        "type": "array",
        "items": {"type": "string"},
    }
    wrapped = ToolManifest(
        name="wrapped",
        tools=(_spec(name="wrapped.child", output_schema={"type": "string"}),),
    )
    assert wrapped.specs[0].output_schema == {"type": "string"}

    registry_from_spec = ToolRegistry(builtins=[spec])
    registered = registry_from_spec.get_spec("output_tool")
    assert registered.output_schema is not None
    assert registered.output_schema["required"] == ["ok"]
    registry_from_manifest = ToolRegistry(builtins=[direct_manifest])
    assert registry_from_manifest.get_spec("direct_output").output_schema == {
        "type": "array",
        "items": {"type": "string"},
    }

    with pytest.raises(ValueError, match="output_schema"):
        ToolSpec(
            name="bad_output_schema",
            description="bad",
            output_schema="not-a-mapping",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="output_schema"):
        ToolManifest(
            name="bad_manifest_output",
            description="bad",
            output_schema=["bad"],  # type: ignore[arg-type]
        )
    # Legacy specs/manifests keep output_schema=None.
    assert _spec().output_schema is None
    assert ToolManifest(name="legacy", description="legacy").specs[0].output_schema is None


def test_validate_tool_output_subset_types_constraints_and_unknown_keywords() -> None:
    validate_tool_output(
        {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 5,
                    "pattern": "^[a-z]+$",
                },
                "count": {"type": "integer", "minimum": 1, "maximum": 3},
                "ratio": {"type": "number", "minimum": 0.5, "maximum": 2.0},
                "flag": {"type": "boolean"},
                "nothing": {"type": "null"},
                "mode": {"type": "string", "enum": ["a", "b"]},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                        "required": ["id"],
                    },
                },
                "nested": {
                    "type": "object",
                    "properties": {"value": {"type": ["string", "null"]}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
            },
            "required": ["text", "count", "ratio", "flag", "nothing", "mode", "items", "nested"],
            "additionalProperties": False,
            "title": "ignored",
            "x-unknown": {"type": "string"},
        },
        {
            "text": "abc",
            "count": 2,
            "ratio": 1.5,
            "flag": True,
            "nothing": None,
            "mode": "a",
            "items": [{"id": 1}, {"id": 2}],
            "nested": {"value": None},
        },
    )
    validate_tool_output({"type": "array", "items": {"type": "integer", "minimum": 1}}, [1, 2])
    validate_tool_output({"type": "string", "enum": ["x"]}, "x")
    validate_tool_output({"type": "number", "minimum": 0}, 0.0)
    validate_tool_output({"type": "null"}, None)
    # Unknown types/keywords are ignored, malformed constraints don't crash.
    validate_tool_output(
        {
            "type": "future-type",
            "unknown": True,
            "properties": {"x": {"type": "integer", "format": "ignored", "pattern": "["}},
            "required": "not-list",
            "additionalProperties": {"ignored": True},
        },
        {"x": 1, "extra": "ok"},
    )
    validate_json_schema({"type": "string"}, "value")
    assert exported_validate_tool_output is validate_tool_output
    assert exported_validate_json_schema is validate_json_schema

    invalid_cases: list[tuple[dict[str, Any], Any, str]] = [
        ({"type": "object", "required": ["x"]}, {}, "required"),
        (
            {"type": "object", "properties": {"x": {"type": "integer"}}},
            {"x": "1"},
            "type",
        ),
        (
            {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "additionalProperties": False,
            },
            {"x": "a", "extra": 1},
            "additionalProperties",
        ),
        ({"type": "array", "items": {"type": "integer"}}, [1, "2"], "type"),
        ({"type": "array", "items": {"type": "integer", "minimum": 2}}, [2, 1], "minimum"),
        ({"type": "string", "minLength": 2}, "a", "minLength"),
        ({"type": "string", "maxLength": 2}, "abc", "maxLength"),
        ({"type": "string", "pattern": "^[a-z]+$"}, "ABC", "pattern"),
        ({"type": "string", "enum": ["a"]}, "b", "enum"),
        ({"type": "integer"}, True, "type"),
        ({"type": "number", "maximum": 2}, 3, "maximum"),
        (
            {
                "type": "object",
                "properties": {
                    "nested": {
                        "type": "object",
                        "properties": {"inner": {"type": "boolean"}},
                        "required": ["inner"],
                    }
                },
            },
            {"nested": {"inner": "yes"}},
            "output.nested.inner",
        ),
    ]
    for schema, output, fragment in invalid_cases:
        with pytest.raises(ToolValidationError) as error:
            validate_tool_output(schema, output)
        assert fragment in str(error.value)


async def test_dispatcher_valid_output_schema_and_legacy_no_schema() -> None:
    schema = {
        "type": "object",
        "properties": {
            "value": {"type": "integer", "minimum": 1},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["value", "tags"],
        "additionalProperties": False,
    }
    tool = OutputTool(_spec(output_schema=schema), {"value": 2, "tags": ["a"]})
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[tool]))
    result = await dispatcher.execute(
        ToolCall(id="ok1", name="output_tool", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert result.ok is True
    assert result.output == {"value": 2, "tags": ["a"]}
    assert tool.calls == 1
    assert dispatcher.audit[-1].decision is ToolAuditDecision.OK
    assert dispatcher.audit[-1].error_code is None

    # Raw handler return value is normalized then validated.
    class RawTool:
        manifest = _spec(
            name="raw_output",
            output_schema={"type": "array", "items": {"type": "integer"}},
        )

        async def call(self, arguments: dict[str, Any], context: ToolContext) -> Any:
            del arguments, context
            return [1, 2]

    raw_dispatcher = ToolDispatcher(ToolRegistry(builtins=[RawTool()]))
    raw_result = await raw_dispatcher.execute(
        ToolCall(id="ok2", name="raw_output", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert raw_result.ok is True
    assert raw_result.output == [1, 2]

    # Legacy tool without output_schema accepts any output.
    legacy = OutputTool(_spec(name="legacy_output"), {"anything": [None, 1]})
    legacy_dispatcher = ToolDispatcher(ToolRegistry(builtins=[legacy]))
    legacy_result = await legacy_dispatcher.execute(
        ToolCall(id="ok3", name="legacy_output", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert legacy_result.ok is True
    assert legacy_result.output == {"anything": [None, 1]}

    # Handler error results are not rewritten by output validation.
    handler_error = OutputTool(
        _spec(
            name="handler_error_output",
            output_schema={"type": "object", "required": ["ok"]},
        ),
        {},
        result_factory=lambda output: ToolResult(
            ok=False,
            output=output,
            error="handler failed",
            error_code="handler_error",
        ),
    )
    error_dispatcher = ToolDispatcher(ToolRegistry(builtins=[handler_error]))
    error_result = await error_dispatcher.execute(
        ToolCall(id="err1", name="handler_error_output", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert error_result.ok is False
    assert error_result.error_code == "handler_error"
    assert error_result.error == "handler failed"
    assert handler_error.calls == 1


@pytest.mark.parametrize(
    ("name", "schema", "output", "fragment"),
    [
        (
            "obj_required",
            {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
            },
            {},
            "required",
        ),
        (
            "obj_extra",
            {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "additionalProperties": False,
            },
            {"ok": True, "extra": 1},
            "additionalProperties",
        ),
        (
            "array_nested",
            {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "integer", "minimum": 2}},
                    "required": ["id"],
                },
            },
            [{"id": 1}],
            "minimum",
        ),
        (
            "string_pattern",
            {"type": "string", "pattern": "^[a-z]+$"},
            "ABC",
            "pattern",
        ),
        (
            "object_nested_type",
            {
                "type": "object",
                "properties": {
                    "nested": {
                        "type": "object",
                        "properties": {"value": {"type": "integer"}},
                    }
                },
            },
            {"nested": {"value": "bad"}},
            "output.nested.value",
        ),
        ("null", {"type": "null"}, "not-null", "type"),
    ],
)
async def test_dispatcher_invalid_output_contract(
    name: str,
    schema: dict[str, Any],
    output: Any,
    fragment: str,
) -> None:
    tool = OutputTool(_spec(name=name, output_schema=schema), output)
    events: list[Any] = []
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        audit_sink=events.append,
    )
    result = await dispatcher.execute(
        ToolCall(id="bad1", name=name, arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert result.ok is False
    assert result.status is ToolResultStatus.UNKNOWN
    assert result.error_code == "invalid_output"
    assert result.error is not None
    assert "invalid output" in result.error
    assert fragment in result.error
    assert tool.calls == 1  # handler must not be retried
    assert dispatcher.audit[-1].decision is ToolAuditDecision.ERROR
    assert dispatcher.audit[-1].reason == "invalid output"
    assert dispatcher.audit[-1].error_code == "invalid_output"
    assert dispatcher.audit[-1].status is ToolResultStatus.UNKNOWN
    assert dispatcher.audit[-1].error == result.error
    assert events[-1].error_code == "invalid_output"


async def test_dispatcher_invalid_output_after_dangerous_preflight_audits_error_once() -> None:
    schema = {"type": "object", "required": ["ok"]}
    tool = OutputTool(
        _spec(
            name="danger_output",
            output_schema=schema,
            risk=ToolRisk.WRITE,
            requires_approval=False,
        ),
        {"bad": True},
    )
    events: list[Any] = []
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        audit_sink=events.append,
    )
    result = await dispatcher.execute(
        ToolCall(id="d1", name="danger_output", arguments={}),
        ToolContext(scopes=frozenset({"test"})),
    )
    assert result.ok is False
    assert result.error_code == "invalid_output"
    assert result.status is ToolResultStatus.UNKNOWN
    assert tool.calls == 1
    assert [event.decision for event in dispatcher.audit] == [
        ToolAuditDecision.ALLOWED,
        ToolAuditDecision.ERROR,
    ]
    assert dispatcher.audit[-1].reason == "invalid output"
    assert dispatcher.audit[-1].error_code == "invalid_output"
    assert events == list(dispatcher.audit)
