"""tau/alpha: archive.type hellen.agent manifest and Agora registry."""

from __future__ import annotations

from datetime import UTC, datetime
from importlib.metadata import entry_points

from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.alpha import (
    ARCHIVE_TYPE_CONTRACT_RANGE,
    ArchiveActor,
    ArchiveScope,
    ArchiveTypeManifest,
    CommandContext,
)
from hellen_agora.psi.contracts.beta import (
    ARCHIVE_TYPE_ENTRY_GROUP,
    ArchiveEngine,
    ArchiveTypeRegistry,
)
from hellen_axis.psi.contracts.alpha import (
    Actor,
    AxisKind,
    DeleteMode,
    Entity,
    EntityId,
    ErrorCode,
    Kind,
    MutationMode,
    Provenance,
    TextValue,
)
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import (
    AGENT_ARCHIVE_AXES,
    AGENT_ARCHIVE_TYPE,
    AGENT_KIND_POLICIES,
    AGENT_OBJECT_KINDS,
    manifest,
)

EXPECTED_KINDS = (
    "hellen.agent.session",
    "hellen.agent.participant",
    "hellen.agent.agent",
    "hellen.agent.exchange",
    "hellen.agent.turn",
    "hellen.agent.step",
    "hellen.agent.pin",
    "hellen.agent.note",
    "hellen.agent.summary",
    "hellen.agent.compaction_checkpoint",
    "hellen.agent.model_profile",
    "hellen.agent.project_ref",
    "hellen.agent.tool_effect",
)


def test_agent_archive_manifest_shape() -> None:
    item = manifest()
    assert isinstance(item, ArchiveTypeManifest)
    assert item is AGENT_ARCHIVE_TYPE
    assert item.namespace == "hellen"
    assert item.type_id == "agent"
    assert item.canonical_type == "hellen.agent"
    assert item.first_party is True
    assert item.requires_contract == ARCHIVE_TYPE_CONTRACT_RANGE
    assert item.object_kinds == AGENT_OBJECT_KINDS
    assert item.canonical_kind_ids == EXPECTED_KINDS
    assert item.axes == AGENT_ARCHIVE_AXES
    assert item.kind_policies == AGENT_KIND_POLICIES
    assert item.axis_ids and len(item.axis_ids) == len(item.axes)
    assert item.canonical_axis("session_title") == "hellen.agent.session_title"
    assert item.canonical_axis("turn_text") == "hellen.agent.turn_text"

    expected_prefixes = {
        "session": "session_",
        "participant": "participant_",
        "agent": "agent_",
        "exchange": "exchange_",
        "turn": "turn_",
        "step": "step_",
        "pin": "pin_",
        "note": "note_",
        "summary": "summary_",
        "compaction_checkpoint": "compaction_",
        "model_profile": "model_profile_",
        "project_ref": "project_ref_",
        "tool_effect": "tool_effect_",
    }
    for kind, prefix in expected_prefixes.items():
        assert any(axis_id.startswith(prefix) for axis_id in item.axis_ids), kind

    policies = {str(policy.kind): policy for policy in item.canonical_kind_policies}
    assert policies["hellen.agent.agent"].mutation is MutationMode.MUTABLE
    assert policies["hellen.agent.turn"].mutation is MutationMode.APPEND_ONLY
    assert policies["hellen.agent.turn"].delete is DeleteMode.FORBID
    assert policies["hellen.agent.tool_effect"].mutation is MutationMode.APPEND_ONLY
    assert policies["hellen.agent.tool_effect"].delete is DeleteMode.FORBID
    assert policies["hellen.agent.exchange"].mutation is MutationMode.APPEND_ONLY
    assert policies["hellen.agent.step"].mutation is MutationMode.APPEND_ONLY
    assert policies["hellen.agent.summary"].mutation is MutationMode.IMMUTABLE
    assert policies["hellen.agent.compaction_checkpoint"].mutation is MutationMode.IMMUTABLE


def test_agent_archive_type_is_discovered_via_entry_point() -> None:
    points = [
        point
        for point in entry_points(group=ARCHIVE_TYPE_ENTRY_GROUP)
        if point.name == "hellen.agent"
    ]
    assert len(points) == 1
    assert points[0].value == "hellen_harness.alpha.public.archive_type:manifest"

    registry = ArchiveTypeRegistry(points)
    assert registry.rejected == ()
    assert [item.canonical_type for item in registry.available] == ["hellen.agent"]
    discovered = registry.get("hellen.agent")
    assert discovered.canonical_kind_ids == EXPECTED_KINDS
    assert discovered.first_party is True
    assert discovered.axis_ids == AGENT_ARCHIVE_TYPE.axis_ids
    assert discovered.kind_policies == AGENT_KIND_POLICIES


async def test_engine_syncs_axes_and_policies_from_manifest() -> None:
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    storage = StorageAdapter(StorageResolver().make_memory_storage())
    engine = ArchiveEngine(registry, storage)

    changed = await engine.sync_manifests()
    assert "hellen.agent.session_title" in changed
    assert "hellen.agent.turn" in changed
    assert "hellen.agent.tool_effect" in changed

    schema = await storage.get_schema()
    title_axis = schema.axis("hellen.agent.session_title")
    assert title_axis is not None
    assert title_axis.kind is AxisKind.TEXT
    exchange_axis = schema.axis("hellen.agent.turn_exchange")
    assert exchange_axis is not None
    assert exchange_axis.target == Kind("hellen.agent.exchange")
    assert schema.policy("hellen.agent.turn").mutation is MutationMode.APPEND_ONLY
    assert schema.policy("hellen.agent.turn").delete is DeleteMode.FORBID
    assert schema.policy("hellen.agent.tool_effect").mutation is MutationMode.APPEND_ONLY
    assert schema.policy("hellen.agent.tool_effect").delete is DeleteMode.FORBID

    writer = CommandContext(
        actor=ArchiveActor.AGENT,
        scopes=frozenset({ArchiveScope.APPEND, ArchiveScope.WRITE, ArchiveScope.DELETE}),
    )
    provenance = Provenance(actor=Actor.AGENT, source="test", at=datetime(2026, 1, 1, tzinfo=UTC))
    turn = Entity(
        id=EntityId("turn-1"),
        kind=Kind("hellen.agent.turn"),
        provenance=provenance,
        facets={"hellen.agent.turn_text": (TextValue(value="hello"),)},
    )
    assert await engine.append(turn, writer) == []
    errors = await engine.put(turn, writer)
    assert [error.code for error in errors] == [ErrorCode.APPEND_ONLY_OBJECT]
    delete_errors = await engine.delete(EntityId("turn-1"), writer)
    assert [error.code for error in delete_errors] == [ErrorCode.DELETE_FORBIDDEN]
