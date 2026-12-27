"""tau/beta: ToolSpec/ToolManifest parallel_safe, annotations, max_result_bytes."""

from __future__ import annotations

import json
from typing import Any

import pytest

from hellen_harness.alpha.public.tools import ToolManifest, ToolSpec
from hellen_harness.psi.contracts.alpha import ToolCall, ToolContext, ToolResult
from hellen_harness.psi.contracts.beta import (
    TOOL_ENTRY_GROUP,
    ToolDispatcher,
    ToolRegistry,
)


class _Point:
    def __init__(self, name: str, loaded: Any) -> None:
        self.name = name
        self.group = TOOL_ENTRY_GROUP
        self._loaded = loaded

    def load(self) -> Any:
        return self._loaded


def test_tool_spec_new_fields_defaults_validation_and_deep_copy() -> None:
    spec = ToolSpec(name="plain", description="plain")
    assert spec.parallel_safe is False
    assert spec.annotations == {}
    assert spec.max_result_bytes is None

    annotations: dict[str, Any] = {
        "readOnlyHint": True,
        "nested": {"tags": ["a", "b"], "limit": 3, "ratio": 1.5, "null": None},
    }
    rich = ToolSpec(
        name="rich",
        description="rich",
        parallel_safe=True,
        annotations=annotations,
        max_result_bytes=64,
        metadata={"existing": "metadata"},
    )
    assert rich.parallel_safe is True
    assert rich.max_result_bytes == 64
    assert rich.annotations == annotations
    assert rich.metadata == {"existing": "metadata"}
    # Values are copied deeply enough that caller mutation does not leak.
    annotations["nested"]["tags"].append("mutated")
    assert rich.annotations["nested"]["tags"] == ["a", "b"]
    # Tuple annotations normalize to JSON arrays.
    tuple_spec = ToolSpec(
        name="tuple_annotations",
        description="tuple annotations",
        annotations={"values": (1, "two")},
    )
    assert tuple_spec.annotations == {"values": [1, "two"]}
    assert json.loads(json.dumps(tuple_spec.annotations)) == tuple_spec.annotations

    invalid_spec_cases: list[dict[str, Any]] = [
        {"parallel_safe": "yes"},
        {"parallel_safe": 1},
        {"annotations": "not-mapping"},
        {"annotations": {1: "non-string-key"}},
        {"annotations": {"raw": b"bytes"}},
        {"annotations": {"object": object()}},
        {"annotations": {"nan": float("nan")}},
        {"annotations": {"inf": float("inf")}},
        {"max_result_bytes": 0},
        {"max_result_bytes": -1},
        {"max_result_bytes": True},
        {"max_result_bytes": 1.5},
        {"max_result_bytes": "10"},
    ]
    for kwargs in invalid_spec_cases:
        with pytest.raises(ValueError):
            ToolSpec(name="invalid", description="invalid", **kwargs)


def test_tool_manifest_registry_and_plugin_mapping_propagation() -> None:
    annotations = {"title": "Manifest Tool", "openWorldHint": False}
    direct = ToolManifest(
        name="direct_cap",
        description="direct",
        parallel_safe=True,
        annotations=annotations,
        max_result_bytes=128,
        metadata={"capability": "files", "keep": True},
    )
    assert direct.parallel_safe is True
    assert direct.annotations == annotations
    assert direct.max_result_bytes == 128
    assert direct.metadata == {"capability": "files", "keep": True}
    direct_spec = direct.specs[0]
    assert direct_spec.parallel_safe is True
    assert direct_spec.annotations == annotations
    assert direct_spec.max_result_bytes == 128
    assert direct_spec.metadata == {"capability": "files", "keep": True}

    wrapped_spec = ToolSpec(
        name="wrapped.child",
        description="wrapped",
        parallel_safe=True,
        annotations={"nested": {"a": 1}},
        max_result_bytes=32,
        metadata={"m": "v"},
    )
    wrapped = ToolManifest(name="wrapped", tools=(wrapped_spec,))
    assert wrapped.specs[0].parallel_safe is True
    assert wrapped.specs[0].annotations == {"nested": {"a": 1}}
    assert wrapped.specs[0].max_result_bytes == 32
    assert wrapped.specs[0].metadata == {"m": "v"}

    invalid_manifest_cases: list[dict[str, Any]] = [
        {"parallel_safe": 1},
        {"annotations": []},
        {"annotations": {"bad": object()}},
        {"max_result_bytes": 0},
    ]
    for kwargs in invalid_manifest_cases:
        with pytest.raises(ValueError):
            ToolManifest(name="bad_manifest", description="bad", **kwargs)

    registry = ToolRegistry(builtins=[ToolSpec(name="direct_cap", description="x")])
    assert registry.get_spec("direct_cap").max_result_bytes is None

    # Builtin ToolSpec keeps all fields and metadata.
    registry_spec = ToolRegistry(builtins=[rich_spec := wrapped_spec])
    registered = registry_spec.get_spec("wrapped.child")
    assert registered.parallel_safe is rich_spec.parallel_safe is True
    assert registered.annotations == rich_spec.annotations == {"nested": {"a": 1}}
    assert registered.max_result_bytes == rich_spec.max_result_bytes == 32
    assert registered.metadata == rich_spec.metadata == {"m": "v"}

    # Mapping manifest propagation through entry point discovery.
    mapping_manifest = {
        "name": "mapped.cap",
        "description": "mapped",
        "parallel_safe": True,
        "annotations": {"capability": "search"},
        "max_result_bytes": 256,
        "metadata": {"owner": "test"},
    }
    mapped_registry = ToolRegistry(
        [_Point("mapped", mapping_manifest)],
        builtins=[],
    )
    mapped = mapped_registry.get_spec("mapped.cap")
    assert mapped.parallel_safe is True
    assert mapped.annotations == {"capability": "search"}
    assert mapped.max_result_bytes == 256
    assert mapped.metadata == {"owner": "test"}


class _FieldTool:
    manifest = ToolSpec(
        name="field_tool",
        description="field tool",
        parallel_safe=True,
        annotations={"readOnlyHint": True},
        max_result_bytes=64,
    )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        return ToolResult(ok=True, output={"ok": True})


async def test_dispatcher_and_registry_keep_spec_contract_fields() -> None:
    registry = ToolRegistry(builtins=[_FieldTool()])
    spec = registry.get_spec("field_tool")
    assert spec.parallel_safe is True
    assert spec.annotations == {"readOnlyHint": True}
    assert spec.max_result_bytes == 64
    dispatcher = ToolDispatcher(registry)
    result = await dispatcher.execute(
        ToolCall(id="c1", name="field_tool", arguments={}),
        ToolContext(),
    )
    assert result.ok is True
    assert result.output == {"ok": True}
    assert dispatcher.registry.get_spec("field_tool").max_result_bytes == 64
