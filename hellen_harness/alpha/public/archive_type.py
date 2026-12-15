"""Archive type plugin: hellen.agent.

Манифест — данные для Agora archive engine. Рантайм ledger не переносится:
здесь описаны только namespace, type и object kinds.
"""

from __future__ import annotations

from hellen_agora.psi.contracts.alpha import (
    ARCHIVE_TYPE_CONTRACT_RANGE,
    ArchiveTypeManifest,
)

AGENT_OBJECT_KINDS: tuple[str, ...] = (
    "session",
    "exchange",
    "turn",
    "step",
    "pin",
    "note",
    "summary",
    "compaction_checkpoint",
    "model_profile",
    "project_ref",
)

AGENT_ARCHIVE_TYPE = ArchiveTypeManifest(
    namespace="hellen",
    type_id="agent",
    version="1",
    requires_contract=ARCHIVE_TYPE_CONTRACT_RANGE,
    object_kinds=AGENT_OBJECT_KINDS,
    description="Hellen agent archive: sessions, exchanges, memory and model profiles.",
    first_party=True,
)


def manifest() -> ArchiveTypeManifest:
    """Entry point factory: Agora registry calls it on discovery."""
    return AGENT_ARCHIVE_TYPE


__all__ = ["AGENT_ARCHIVE_TYPE", "AGENT_OBJECT_KINDS", "manifest"]
