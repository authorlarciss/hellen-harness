"""tau/alpha: archive.type hellen.agent manifest and Agora registry."""

from __future__ import annotations

from importlib.metadata import entry_points

from hellen_agora.psi.contracts.alpha import (
    ARCHIVE_TYPE_CONTRACT_RANGE,
    ArchiveTypeManifest,
)
from hellen_agora.psi.contracts.beta import (
    ARCHIVE_TYPE_ENTRY_GROUP,
    ArchiveTypeRegistry,
)

from hellen_harness.alpha.public.archive_type import (
    AGENT_ARCHIVE_TYPE,
    AGENT_OBJECT_KINDS,
    manifest,
)

EXPECTED_KINDS = (
    "hellen.agent.session",
    "hellen.agent.exchange",
    "hellen.agent.turn",
    "hellen.agent.step",
    "hellen.agent.pin",
    "hellen.agent.note",
    "hellen.agent.summary",
    "hellen.agent.compaction_checkpoint",
    "hellen.agent.model_profile",
    "hellen.agent.project_ref",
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
