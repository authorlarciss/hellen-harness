"""tau/alpha: archive.type hellen.session manifest and Agora registry."""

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
    AxisDefinition,
    AxisKind,
    DeleteMode,
    Entity,
    EntityId,
    ErrorCode,
    Kind,
    KindPolicy,
    MutationMode,
    Provenance,
    StorageSchema,
    TextValue,
)
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import (
    AGENT_ARCHIVE_AXES,
    AGENT_ARCHIVE_TYPE,
    AGENT_KIND_POLICIES,
    AGENT_OBJECT_KINDS,
    SESSION_ARCHIVE_AXES,
    SESSION_ARCHIVE_TYPE,
    SESSION_KIND_POLICIES,
    SESSION_OBJECT_KINDS,
    manifest,
)

EXPECTED_KINDS = (
    "hellen.session.session",
    "hellen.session.participant",
    "hellen.session.agent",
    "hellen.session.exchange",
    "hellen.session.turn",
    "hellen.session.step",
    "hellen.session.pin",
    "hellen.session.note",
    "hellen.session.summary",
    "hellen.session.compaction_checkpoint",
    "hellen.session.model_profile",
    "hellen.session.project_ref",
    "hellen.session.tool_effect",
    "hellen.session.topic",
)


def test_agent_archive_manifest_shape() -> None:
    item = manifest()
    assert isinstance(item, ArchiveTypeManifest)
    assert item is AGENT_ARCHIVE_TYPE is SESSION_ARCHIVE_TYPE
    assert AGENT_ARCHIVE_AXES is SESSION_ARCHIVE_AXES
    assert AGENT_OBJECT_KINDS is SESSION_OBJECT_KINDS
    assert AGENT_KIND_POLICIES is SESSION_KIND_POLICIES
    assert item.namespace == "hellen"
    assert item.type_id == "session"
    assert item.canonical_type == "hellen.session"
    assert item.first_party is True
    assert item.requires_contract == ARCHIVE_TYPE_CONTRACT_RANGE
    assert item.object_kinds == AGENT_OBJECT_KINDS
    assert item.canonical_kind_ids == EXPECTED_KINDS
    assert item.axes == AGENT_ARCHIVE_AXES
    assert item.kind_policies == AGENT_KIND_POLICIES
    assert item.axis_ids and len(item.axis_ids) == len(item.axes)
    assert item.canonical_axis("session_title") == "hellen.session.session_title"
    assert item.canonical_axis("turn_text") == "hellen.session.turn_text"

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
        "topic": "topic_",
    }
    for kind, prefix in expected_prefixes.items():
        assert any(axis_id.startswith(prefix) for axis_id in item.axis_ids), kind

    policies = {str(policy.kind): policy for policy in item.canonical_kind_policies}
    assert policies["hellen.session.agent"].mutation is MutationMode.MUTABLE
    assert policies["hellen.session.turn"].mutation is MutationMode.APPEND_ONLY
    assert policies["hellen.session.turn"].delete is DeleteMode.FORBID
    assert policies["hellen.session.tool_effect"].mutation is MutationMode.APPEND_ONLY
    assert policies["hellen.session.tool_effect"].delete is DeleteMode.FORBID
    assert policies["hellen.session.exchange"].mutation is MutationMode.APPEND_ONLY
    assert policies["hellen.session.step"].mutation is MutationMode.APPEND_ONLY
    assert policies["hellen.session.summary"].mutation is MutationMode.IMMUTABLE
    assert policies["hellen.session.compaction_checkpoint"].mutation is MutationMode.IMMUTABLE
    assert policies["hellen.session.topic"].mutation is MutationMode.MUTABLE
    assert policies["hellen.session.topic"].delete is DeleteMode.TOMBSTONE
    assert "hellen.session.session_topic" in item.canonical_axis_ids
    assert "hellen.session.session_pinned" in item.canonical_axis_ids
    assert "hellen.session.session_pin_order" in item.canonical_axis_ids
    assert "hellen.session.topic_title" in item.canonical_axis_ids
    assert "hellen.session.topic_pinned" in item.canonical_axis_ids


def test_agent_archive_type_is_discovered_via_entry_point() -> None:
    points = [
        point
        for point in entry_points(group=ARCHIVE_TYPE_ENTRY_GROUP)
        if point.name == "hellen.session"
    ]
    assert len(points) == 1
    assert points[0].value == "hellen_harness.alpha.public.archive_type:manifest"

    registry = ArchiveTypeRegistry(points)
    assert registry.rejected == ()
    assert [item.canonical_type for item in registry.available] == ["hellen.session"]
    discovered = registry.get("hellen.session")
    assert discovered.canonical_kind_ids == EXPECTED_KINDS
    assert discovered.first_party is True
    assert discovered.axis_ids == AGENT_ARCHIVE_TYPE.axis_ids
    assert discovered.kind_policies == AGENT_KIND_POLICIES


async def test_engine_syncs_axes_and_policies_from_manifest() -> None:
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    storage = StorageAdapter(StorageResolver().make_memory_storage())
    engine = ArchiveEngine(registry, storage)

    changed = await engine.sync_manifests()
    assert "hellen.session.session_title" in changed
    assert "hellen.session.turn" in changed
    assert "hellen.session.tool_effect" in changed

    schema = await storage.get_schema()
    title_axis = schema.axis("hellen.session.session_title")
    assert title_axis is not None
    assert title_axis.kind is AxisKind.TEXT
    exchange_axis = schema.axis("hellen.session.turn_exchange")
    assert exchange_axis is not None
    assert exchange_axis.target == Kind("hellen.session.exchange")
    assert schema.policy("hellen.session.turn").mutation is MutationMode.APPEND_ONLY
    assert schema.policy("hellen.session.turn").delete is DeleteMode.FORBID
    assert schema.policy("hellen.session.tool_effect").mutation is MutationMode.APPEND_ONLY
    assert schema.policy("hellen.session.tool_effect").delete is DeleteMode.FORBID

    writer = CommandContext(
        actor=ArchiveActor.AGENT,
        scopes=frozenset({ArchiveScope.APPEND, ArchiveScope.WRITE, ArchiveScope.DELETE}),
    )
    provenance = Provenance(actor=Actor.AGENT, source="test", at=datetime(2026, 1, 1, tzinfo=UTC))
    turn = Entity(
        id=EntityId("turn-1"),
        kind=Kind("hellen.session.turn"),
        provenance=provenance,
        facets={"hellen.session.turn_text": (TextValue(value="hello"),)},
    )
    assert await engine.append(turn, writer) == []
    errors = await engine.put(turn, writer)
    assert [error.code for error in errors] == [ErrorCode.APPEND_ONLY_OBJECT]
    delete_errors = await engine.delete(EntityId("turn-1"), writer)
    assert [error.code for error in delete_errors] == [ErrorCode.DELETE_FORBIDDEN]


async def test_manifest_sync_keeps_old_hellen_agent_schema_and_data_readable() -> None:
    old_axis = AxisDefinition(name="hellen.agent.session_title", kind=AxisKind.TEXT)
    old_policy = KindPolicy(
        kind=Kind("hellen.agent.turn"),
        mutation=MutationMode.APPEND_ONLY,
        delete=DeleteMode.FORBID,
    )
    old_schema = StorageSchema(
        version=3,
        axes=(old_axis,),
        kind_policies=(old_policy,),
    )
    storage = StorageAdapter(StorageResolver().make_memory_storage(old_schema))
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    engine = ArchiveEngine(registry, storage)
    provenance = Provenance(actor=Actor.USER, source="test", at=datetime(2026, 1, 1, tzinfo=UTC))
    legacy_entity = Entity(
        id=EntityId("old-session"),
        kind=Kind("hellen.agent.session"),
        provenance=provenance,
        facets={"hellen.agent.session_title": (TextValue(value="Old data"),)},
    )
    assert await storage.put(legacy_entity) == []
    assert await engine.get(EntityId("old-session")) is not None

    changed = await engine.sync_manifests()
    assert "hellen.session.session_title" in changed
    assert "hellen.session.session" in changed
    schema = await storage.get_schema()
    assert schema.version == 4
    assert schema.axis("hellen.agent.session_title") == old_axis
    assert schema.policy("hellen.agent.turn") == old_policy
    assert schema.axis("hellen.session.session_title") is not None
    assert schema.policy("hellen.session.turn").mutation is MutationMode.APPEND_ONLY
    # Old data is not migrated, but remains readable through the composite storage.
    stored = await engine.get(EntityId("old-session"))
    assert stored is not None
    assert stored.kind == Kind("hellen.agent.session")
    assert await engine.list() == (stored,)
    assert await engine.sync_manifests(force=True) == []
