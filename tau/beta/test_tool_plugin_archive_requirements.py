"""tau/beta: ADR-0017 requires_archive_types validation and registry gating."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ToolContext,
    ToolManifest,
    ToolNotFoundError,
    ToolResult,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import (
    TOOL_ENTRY_GROUP,
    ToolRegistry,
    discover_tools,
)


@dataclass
class FakePoint:
    name: str
    group: str
    loaded: Any

    def load(self) -> Any:
        return self.loaded


class RequirementTool:
    def __init__(self, manifest: ToolManifest) -> None:
        self.manifest = manifest

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del arguments, context
        return ToolResult(ok=True, output="ok")


def _plugin(
    name: str = "req_tool",
    *,
    requires: tuple[str, ...] = (),
    metadata: dict[str, Any] | None = None,
) -> RequirementTool:
    manifest = ToolManifest(
        name=name,
        description=f"{name} tool",
        input_schema={"type": "object"},
        risk=ToolRisk.READ,
        scopes=("test",),
        requires_archive_types=requires,
        metadata=metadata or {},
    )
    return RequirementTool(manifest)


def _manifest_names(registry: ToolRegistry) -> list[str]:
    return [spec.name for spec in registry.tools]


def test_requires_archive_types_manifest_validation_and_aliases() -> None:
    default = ToolManifest(name="plain", description="plain")
    assert default.requires_archive_types == ()

    one = ToolManifest(
        name="notes_tool",
        description="notes",
        requires_archive_types=("hellen.notes>=1, <2", "acme.tags"),
    )
    assert one.requires_archive_types == ("hellen.notes>=1, <2", "acme.tags")
    compact = ToolManifest(
        name="notes_tool2",
        description="notes",
        requires_archive_types=("hellen.notes>=1,<2", "acme.tags==1"),
    )
    assert compact.requires_archive_types == (
        "hellen.notes>=1,<2",
        "acme.tags==1",
    )
    empty_none = ToolManifest(
        name="none_req",
        description="x",
        requires_archive_types=None,  # type: ignore[arg-type]
    )
    assert empty_none.requires_archive_types == ()

    meta_snake = ToolManifest(
        name="meta_snake",
        description="x",
        metadata={"requires_archive_types": ["hellen.notes>=1,<2"]},
    )
    assert meta_snake.requires_archive_types == ("hellen.notes>=1,<2",)
    meta_camel = ToolManifest(
        name="meta_camel",
        description="x",
        metadata={"requiresArchiveTypes": ("acme.tags",)},
    )
    assert meta_camel.requires_archive_types == ("acme.tags",)
    meta_alias = ToolManifest(
        name="meta_alias",
        description="x",
        metadata={"archive_type_requirements": ["hellen.notes"]},
    )
    assert meta_alias.requires_archive_types == ("hellen.notes",)
    explicit_wins = ToolManifest(
        name="explicit_wins",
        description="x",
        requires_archive_types=("hellen.notes",),
        metadata={"requires_archive_types": ["acme.tags"]},
    )
    assert explicit_wins.requires_archive_types == ("hellen.notes",)

    invalid_requirements: list[Any] = [
        "hellen.notes",
        ("",),
        ("notes",),
        ("Notes.Notes",),
        ("hellen..notes",),
        ("hellen.notes>=",),
        ("hellen.notes^1",),
        ("hellen.notes>=1,,<2",),
        ("hellen.notes>=1;python_version>'3'",),
        ("hellen.notes>=1,",),
        ("hellen.notes", "hellen.notes>=1"),
        (123,),
        [None],
        {"hellen.notes": "1"},
        b"hellen.notes",
        ("hellen.notes too many parts",),
        ("hellen.notes >=1 extra",),
    ]
    for index, requirements in enumerate(invalid_requirements):
        # Duplicate-name tuple is valid syntax only if entries are distinct; the
        # string-vs-tuple first entry is intentionally invalid.
        with pytest.raises((ValueError, TypeError)):
            ToolManifest(
                name=f"bad_req_{index}",
                description="bad",
                requires_archive_types=requirements,
            )
    # Duplicate archive type requirements are rejected.
    with pytest.raises(ValueError, match="duplicate archive type"):
        ToolManifest(
            name="dup_req",
            description="dup",
            requires_archive_types=("hellen.notes>=1", "hellen.notes<2"),
        )
    with pytest.raises(ValueError, match="invalid archive type"):
        ToolManifest(
            name="bad_name_req",
            description="bad",
            requires_archive_types=("Bad.Name",),
        )
    with pytest.raises(ValueError, match="invalid version constraint"):
        ToolManifest(
            name="bad_spec_req",
            description="bad",
            requires_archive_types=("hellen.notes>>1",),
        )


def test_registry_requires_archive_types_missing_disabled_unavailable() -> None:
    unversioned = _plugin("notes_unversioned", requires=("hellen.notes",))
    versioned = _plugin(
        "notes_versioned",
        requires=("hellen.notes>=1,<2",),
    )
    plain = _plugin("plain")

    # Old behavior tools without requirements work even when availability is None.
    legacy = ToolRegistry(
        builtins=[plain],
        available_archive_types=None,
    )
    assert _manifest_names(legacy) == ["plain"]
    assert legacy.rejected == ()

    # Mapping availability with a compatible version registers.
    mapped = ToolRegistry(
        builtins=[unversioned, versioned],
        available_archive_types={"hellen.notes": "1.5"},
    )
    assert _manifest_names(mapped) == ["notes_unversioned", "notes_versioned"]
    assert mapped.rejected == ()

    # Unversioned requirement satisfies iterable names.
    iterable = ToolRegistry(
        builtins=[unversioned],
        available_archive_types=["hellen.notes"],
    )
    assert _manifest_names(iterable) == ["notes_unversioned"]

    # Versioned requirement cannot be verified for a bare iterable name.
    iterable_versioned = ToolRegistry(
        builtins=[versioned],
        available_archive_types=["hellen.notes"],
    )
    assert _manifest_names(iterable_versioned) == []
    reasons = {item.name: item.reason for item in iterable_versioned.rejected}
    assert "version is unknown" in reasons["notes_versioned"]
    assert "hellen.notes" in reasons["notes_versioned"]

    # Iterable can carry explicit version forms.
    iterable_eq = ToolRegistry(
        builtins=[versioned],
        available_archive_types=["hellen.notes==1.5"],
    )
    assert _manifest_names(iterable_eq) == ["notes_versioned"]
    iterable_at = ToolRegistry(
        builtins=[versioned],
        available_archive_types=["hellen.notes@1.5"],
    )
    assert _manifest_names(iterable_at) == ["notes_versioned"]

    # Registry unavailable (None) rejects only tools with requirements.
    unavailable = ToolRegistry(
        builtins=[plain, unversioned, versioned],
        available_archive_types=None,
    )
    assert _manifest_names(unavailable) == ["plain"]
    reasons = {item.name: item.reason for item in unavailable.rejected}
    assert "unavailable" in reasons["notes_unversioned"]
    assert "hellen.notes" in reasons["notes_unversioned"]
    assert "unavailable" in reasons["notes_versioned"]
    with pytest.raises(ToolNotFoundError, match="rejected"):
        unavailable.get("notes_unversioned")

    # Empty availability is a known registry with missing/disabled type.
    empty = ToolRegistry(
        builtins=[plain, unversioned],
        available_archive_types=[],
    )
    assert _manifest_names(empty) == ["plain"]
    reasons = {item.name: item.reason for item in empty.rejected}
    assert "missing or disabled" in reasons["notes_unversioned"]
    assert "hellen.notes" in reasons["notes_unversioned"]

    # Explicit disabled marker.
    disabled = ToolRegistry(
        builtins=[unversioned],
        available_archive_types={"hellen.notes": "disabled"},
    )
    assert _manifest_names(disabled) == []
    reasons = {item.name: item.reason for item in disabled.rejected}
    assert "disabled" in reasons["notes_unversioned"]
    assert "hellen.notes" in reasons["notes_unversioned"]

    # A tool with requirements has a clear missing reason; tools without
    # requirements remain unaffected even with a malformed availability input.
    malformed = ToolRegistry(
        builtins=[plain, unversioned],
        available_archive_types="not-a-mapping",
    )
    assert _manifest_names(malformed) == ["plain"]
    reasons = {item.name: item.reason for item in malformed.rejected}
    assert "available_archive_types is invalid" in reasons["notes_unversioned"]


def test_registry_requires_archive_types_version_mismatch_and_both() -> None:
    plugin = _plugin(
        "notes_v1",
        requires=("hellen.notes>=1,<2",),
    )
    compatible = ToolRegistry(
        builtins=[plugin],
        available_archive_types={"hellen.notes": "1"},
    )
    assert _manifest_names(compatible) == ["notes_v1"]
    compatible_exact = ToolRegistry(
        builtins=[_plugin("notes_exact", requires=("hellen.notes==1.5",))],
        available_archive_types={"hellen.notes": "1.5"},
    )
    assert _manifest_names(compatible_exact) == ["notes_exact"]
    compatible_compatible = ToolRegistry(
        builtins=[_plugin("notes_tilde", requires=("hellen.notes~=1.4",))],
        available_archive_types={"hellen.notes": "1.5"},
    )
    assert _manifest_names(compatible_compatible) == ["notes_tilde"]

    for available_version in ("2", "0.9", "2.0"):
        mismatch = ToolRegistry(
            builtins=[plugin],
            available_archive_types={"hellen.notes": available_version},
        )
        assert _manifest_names(mismatch) == []
        reasons = {item.name: item.reason for item in mismatch.rejected}
        assert "version mismatch" in reasons["notes_v1"]
        assert "hellen.notes" in reasons["notes_v1"]
        assert available_version in reasons["notes_v1"]

    both = _plugin(
        "both_requirements",
        requires=("hellen.notes>=1,<2", "acme.tags"),
    )
    one_bad = ToolRegistry(
        builtins=[both],
        available_archive_types={"hellen.notes": "2", "acme.tags": "1"},
    )
    assert _manifest_names(one_bad) == []
    reasons = {item.name: item.reason for item in one_bad.rejected}
    assert "version mismatch" in reasons["both_requirements"]
    assert "hellen.notes" in reasons["both_requirements"]
    assert "acme.tags" not in reasons["both_requirements"]

    two_bad = ToolRegistry(
        builtins=[both],
        available_archive_types={"hellen.notes": "2"},
    )
    assert _manifest_names(two_bad) == []
    reason = {item.name: item.reason for item in two_bad.rejected}["both_requirements"]
    assert "version mismatch" in reason
    assert "hellen.notes" in reason
    assert "acme.tags" in reason
    assert "missing or disabled" in reason

    both_ok = ToolRegistry(
        builtins=[both],
        available_archive_types={"hellen.notes": "1.2", "acme.tags": "3"},
    )
    assert _manifest_names(both_ok) == ["both_requirements"]
    assert both_ok.rejected == ()

    # Invalid availability entries reject requiring plugins fail-closed.
    for bad_availability in (
        {"hellen.notes": "not-a-version"},
        {"Bad.Name": "1"},
        {"hellen.notes": 1},
        ["hellen.notes>=1"],
        [123],
        {"hellen.notes@1": "1"},
    ):
        invalid = ToolRegistry(
            builtins=[plugin, _plugin("plain2")],
            available_archive_types=bad_availability,  # type: ignore[arg-type]
        )
        assert _manifest_names(invalid) == ["plain2"]
        reasons = {item.name: item.reason for item in invalid.rejected}
        assert "available_archive_types is invalid" in reasons["notes_v1"]


def test_discover_tools_and_mapping_metadata_aliases_for_requirements() -> None:
    manifest_plugin = _plugin("manifest_plugin", requires=("hellen.notes>=1,<2",))
    state = discover_tools(
        [FakePoint("ep", TOOL_ENTRY_GROUP, manifest_plugin)],
        available_archive_types={"hellen.notes": "1.2"},
    )
    assert [item.spec.name for item in state.available] == ["manifest_plugin"]
    assert state.rejected == ()

    rejected_state = discover_tools(
        [FakePoint("ep", TOOL_ENTRY_GROUP, manifest_plugin)],
        available_archive_types={"hellen.notes": "2"},
    )
    assert rejected_state.available == ()
    assert len(rejected_state.rejected) == 1
    assert rejected_state.rejected[0].name == "ep"
    assert "version mismatch" in rejected_state.rejected[0].reason

    mapping_plugin = {
        "name": "mapping_plugin",
        "description": "mapping",
        "requiresArchiveTypes": ["hellen.notes>=1,<2"],
    }
    mapping_state = discover_tools(
        [FakePoint("mapping_ep", TOOL_ENTRY_GROUP, mapping_plugin)],
        available_archive_types={"hellen.notes": "1.4"},
    )
    assert [item.spec.name for item in mapping_state.available] == ["mapping_plugin"]
    mapping_rejected = discover_tools(
        [FakePoint("mapping_ep", TOOL_ENTRY_GROUP, mapping_plugin)],
        available_archive_types=None,
    )
    assert mapping_rejected.available == ()
    assert "unavailable" in mapping_rejected.rejected[0].reason

    alias_plugin = {
        "name": "alias_plugin",
        "description": "alias",
        "archive_type_requirements": ["acme.tags"],
    }
    alias_state = discover_tools(
        [FakePoint("alias_ep", TOOL_ENTRY_GROUP, alias_plugin)],
        available_archive_types={"acme.tags": "1"},
    )
    assert [item.spec.name for item in alias_state.available] == ["alias_plugin"]

    metadata_spec = ToolSpec(
        name="metadata_spec",
        description="metadata requirements",
        metadata={"requires_archive_types": ["hellen.notes>=1,<2"]},
    )
    spec_state = discover_tools(
        [FakePoint("spec_ep", TOOL_ENTRY_GROUP, metadata_spec)],
        available_archive_types={"hellen.notes": "1"},
    )
    assert [item.spec.name for item in spec_state.available] == ["metadata_spec"]
    spec_rejected = discover_tools(
        [FakePoint("spec_ep", TOOL_ENTRY_GROUP, metadata_spec)],
        available_archive_types={"hellen.notes": "2"},
    )
    assert spec_rejected.available == ()
    assert "version mismatch" in spec_rejected.rejected[0].reason

    bad_mapping = {
        "name": "bad_mapping",
        "description": "bad",
        "requires_archive_types": ["Bad.Name"],
    }
    bad_state = discover_tools(
        [FakePoint("bad_ep", TOOL_ENTRY_GROUP, bad_mapping)],
        available_archive_types={"hellen.notes": "1"},
    )
    assert bad_state.available == ()
    assert "invalid archive type" in bad_state.rejected[0].reason

    conflicting_mapping = {
        "name": "conflict_mapping",
        "description": "conflict",
        "requires_archive_types": ["hellen.notes"],
        "requiresArchiveTypes": ["acme.tags"],
    }
    conflict_state = discover_tools(
        [FakePoint("conflict_ep", TOOL_ENTRY_GROUP, conflicting_mapping)],
        available_archive_types={"hellen.notes": "1", "acme.tags": "1"},
    )
    assert conflict_state.available == ()
    assert "not both" in conflict_state.rejected[0].reason


async def test_build_runtime_accepts_available_archive_types_and_forwards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[Any] = []
    bootstrap_module: Any = importlib.import_module("hellen_harness.psi.bootstrap")
    original_registry: Any = bootstrap_module.ToolRegistry

    def _spy_init(self: Any, *args: Any, **kwargs: Any) -> None:
        recorded.append(kwargs.get("available_archive_types"))
        original_registry.__init__(self, *args, **kwargs)

    spy_registry = type(
        "SpyRegistry",
        (original_registry,),
        {"__init__": _spy_init},
    )
    monkeypatch.setattr(bootstrap_module, "ToolRegistry", spy_registry)
    availability = {"hellen.notes": "1.2"}
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        available_archive_types=availability,
    )
    assert recorded == [availability]
    assert runtime.tool_registry is not None
    assert "echo" in runtime.tool_registry
    # No archive requirements on builtins; registry still initializes cleanly.
    assert runtime.tool_registry.rejected == ()
