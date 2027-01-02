"""tau/psi: ArchiveAccessPolicy DTO, role/profile persistence, child narrowing."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import (
    CategoricalValue,
    Entity,
    EntityId,
    TextValue,
)
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.agent_store import AgentStore
from hellen_harness.beta.public.archive_sessions import ArchiveSessionStore
from hellen_harness.beta.public.identity import (
    archive_policy_from_entity,
    profile_from_entity,
    role_from_entity,
)
from hellen_harness.beta.public.roles import RoleRepository
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    AgentKind,
    AgentRecordData,
    AgentRole,
    ArchiveAccessPolicy,
    ArchiveReadMode,
    ArchiveWriteMode,
    PolicyDeniedError,
    RoleSpec,
    Session,
    SessionId,
    SessionProfile,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _policy() -> ArchiveAccessPolicy:
    return ArchiveAccessPolicy(
        character_id="char-alice",
        character_ref="hellen://axis/entity/char-alice",
        allowed_archive_ids=("legacy", "notes-test"),
        allowed_kinds=("hellen.notes.note", "hellen.notes.character"),
        read_mode=ArchiveReadMode.KIND_FILTER,
        write_mode=ArchiveWriteMode.APPROVAL_ONLY,
    )


def test_archive_access_policy_validation_defaults_and_roundtrip() -> None:
    default = ArchiveAccessPolicy()
    assert default.character_id is None
    assert default.character_ref is None
    assert default.allowed_archive_ids == ()
    assert default.allowed_kinds == ()
    assert default.read_mode is ArchiveReadMode.ALL
    assert default.write_mode is ArchiveWriteMode.ALL
    assert ArchiveAccessPolicy.from_dict(default.to_dict()) == default

    policy = _policy()
    assert policy.character_id == "char-alice"
    assert policy.allowed_archive_ids == ("legacy", "notes-test")
    assert policy.read_mode is ArchiveReadMode.KIND_FILTER
    assert policy.write_mode is ArchiveWriteMode.APPROVAL_ONLY
    assert ArchiveAccessPolicy.from_dict(policy.to_dict()) == policy
    assert policy.to_dict()["read_mode"] == "kind_filter"
    assert policy.to_dict()["write_mode"] == "approval_only"

    # All enum-ish string values accepted and normalized.
    for read_mode in ("all", "shared_related", "kind_filter"):
        assert (
            ArchiveAccessPolicy(read_mode=ArchiveReadMode(read_mode)).read_mode.value == read_mode
        )
    for write_mode in ("all", "edit_own", "append_clarification", "approval_only"):
        assert (
            ArchiveAccessPolicy(write_mode=ArchiveWriteMode(write_mode)).write_mode.value
            == write_mode
        )
    # Runtime accepts raw lower-case strings too.
    assert (
        ArchiveAccessPolicy(
            read_mode="all",  # type: ignore[arg-type]
            write_mode="approval_only",  # type: ignore[arg-type]
        ).write_mode
        is ArchiveWriteMode.APPROVAL_ONLY
    )

    invalid_kwargs = [
        {"character_id": "Char"},
        {"character_id": "char*"},
        {"character_id": "char alice"},
        {"character_id": ""},
        {"character_id": 1},
        {"character_ref": "hellen://axis/entity/Alice"},
        {"character_ref": "char?"},
        {"character_ref": "char ref"},
        {"character_ref": ""},
        {"allowed_archive_ids": "legacy"},
        {"allowed_archive_ids": ("Legacy",)},
        {"allowed_archive_ids": ("legacy",) * 2},
        {"allowed_archive_ids": ("*",)},
        {"allowed_archive_ids": ("legacy*",)},
        {"allowed_archive_ids": ("",)},
        {"allowed_archive_ids": (1,)},
        {"allowed_kinds": "hellen.notes.note"},
        {"allowed_kinds": ("hellen.notes.Note",)},
        {"allowed_kinds": ("hellen.notes.*",)},
        {"allowed_kinds": ("hellen.notes.note", "hellen.notes.note")},
        {"allowed_kinds": ("bad kind",)},
        {"read_mode": "shared+related"},
        {"read_mode": "ALL"},
        {"read_mode": "write"},
        {"read_mode": 1},
        {"write_mode": "write"},
        {"write_mode": "approval-only"},
        {"write_mode": "ALL"},
        {"write_mode": 1},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ValueError):
            ArchiveAccessPolicy(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        ArchiveAccessPolicy.from_dict({"unknown": 1})
    with pytest.raises(ValueError):
        ArchiveAccessPolicy.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ArchiveAccessPolicy.from_dict({"allowed_archive_ids": "legacy"})

    # Attach to AgentRole / SessionProfile / RoleSpec with validation.
    assert AgentRole(id="r", archive_policy=policy).archive_policy == policy
    assert SessionProfile(archive_policy=policy).archive_policy == policy
    assert RoleSpec(id="r", model="echo", archive_policy=policy).archive_policy == policy
    with pytest.raises(ValueError):
        AgentRole(id="r", archive_policy={"read_mode": "all"})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SessionProfile(archive_policy="all")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RoleSpec(id="r", model="echo", archive_policy="all")  # type: ignore[arg-type]


async def test_role_repository_policy_roundtrip_profile_and_legacy_decode() -> None:
    storage = StorageResolver().make_memory_storage()
    roles = RoleRepository(storage, clock=lambda: NOW)
    await roles.ensure_schema()
    schema = await storage.get_schema()
    assert schema.axis("role_archive_policy") is not None
    assert schema.axis("role_archive_read_mode") is not None
    assert schema.axis("role_archive_write_mode") is not None

    policy = _policy()
    entity = await roles.put_role(
        RoleSpec(
            id="role-char",
            model="echo",
            tools=("archive.read",),
            max_depth=2,
            persona="character",
            archive_policy=policy,
        )
    )
    policy_facet = entity.facets["role_archive_policy"][0]
    assert isinstance(policy_facet, TextValue)
    assert json.loads(policy_facet.value) == policy.to_dict()
    assert entity.facets["role_archive_character_id"] == (TextValue(value="char-alice"),)
    assert entity.facets["role_archive_character_ref"] == (
        TextValue(value="hellen://axis/entity/char-alice"),
    )
    assert entity.facets["role_archive_allowed_archive_ids"] == (
        TextValue(value="legacy"),
        TextValue(value="notes-test"),
    )
    assert entity.facets["role_archive_allowed_kinds"] == (
        TextValue(value="hellen.notes.note"),
        TextValue(value="hellen.notes.character"),
    )
    assert entity.facets["role_archive_read_mode"] == (CategoricalValue(value="kind_filter"),)
    assert entity.facets["role_archive_write_mode"] == (CategoricalValue(value="approval_only"),)
    assert profile_from_entity(entity) == SessionProfile(
        tools=("archive.read",),
        capabilities=(),
        context_limit=None,
        architecture="",
        workspace_scope=None,
        max_depth=2,
        archive_policy=policy,
    )
    role = role_from_entity(entity)
    assert role.archive_policy == policy
    assert role.persona == "character"

    # Update with a narrower policy overwrites facets; removing policy clears them.
    narrower = ArchiveAccessPolicy(
        character_id="char-alice",
        allowed_archive_ids=("legacy",),
        allowed_kinds=("hellen.notes.note",),
        read_mode=ArchiveReadMode.SHARED_RELATED,
        write_mode=ArchiveWriteMode.APPROVAL_ONLY,
    )
    updated = await roles.put_role(RoleSpec(id="role-char", model="echo", archive_policy=narrower))
    assert profile_from_entity(updated).archive_policy == narrower
    cleared = await roles.put_role(RoleSpec(id="role-char", model="echo"))
    assert "role_archive_policy" not in cleared.facets
    assert "role_archive_read_mode" not in cleared.facets
    assert profile_from_entity(cleared).archive_policy is None
    assert role_from_entity(cleared).archive_policy is None

    # Legacy role entity without policy axes decodes as None.
    legacy = Entity(
        id=EntityId("legacy-role"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={"persona": (TextValue(value="legacy"),)},
    )
    assert profile_from_entity(legacy).archive_policy is None
    assert role_from_entity(legacy).archive_policy is None

    # Granular-only policy facets decode as ArchiveAccessPolicy too.
    granular = Entity(
        id=EntityId("granular-role"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={
            "role_archive_character_id": (TextValue(value="char-bob"),),
            "role_archive_allowed_archive_ids": (TextValue(value="legacy"),),
            "role_archive_allowed_kinds": (TextValue(value="hellen.notes.note"),),
            "role_archive_read_mode": (CategoricalValue(value="shared_related"),),
            "role_archive_write_mode": (CategoricalValue(value="edit_own"),),
        },
    )
    assert archive_policy_from_entity(granular) == ArchiveAccessPolicy(
        character_id="char-bob",
        allowed_archive_ids=("legacy",),
        allowed_kinds=("hellen.notes.note",),
        read_mode=ArchiveReadMode.SHARED_RELATED,
        write_mode=ArchiveWriteMode.EDIT_OWN,
    )

    malformed = Entity(
        id=EntityId("bad-role"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
        facets={"role_archive_policy": (TextValue(value="{bad"),)},
    )
    with pytest.raises(ValueError, match="invalid role archive_policy"):
        profile_from_entity(malformed)


@pytest.mark.parametrize("backend", ["memory", "json"])
async def test_session_and_agent_profiles_persist_archive_policy(
    backend: str,
    tmp_path: Path,
) -> None:
    resolver = StorageResolver()
    storage = (
        resolver.make_memory_storage()
        if backend == "memory"
        else resolver.make_json_storage(tmp_path / "sessions")
    )
    registry = ArchiveTypeRegistry(builtins=[manifest()])
    engine = ArchiveEngine(registry, StorageAdapter(storage))
    sessions_store = ArchiveSessionStore(engine, clock=lambda: NOW)
    await sessions_store.ensure_schema()
    policy = _policy()
    profile = SessionProfile(
        tools=("archive.read",),
        context_limit=1000,
        max_depth=2,
        archive_policy=policy,
    )
    session = Session(
        id=SessionId("s-policy"),
        role="role-char",
        cwd=None,
        created_at=NOW,
        profile=profile,
    )
    await sessions_store.create_session(session)
    entity = await engine.get(EntityId("s-policy"))
    assert entity is not None
    raw_profile = entity.facets["hellen.session.session_profile"][0]
    assert isinstance(raw_profile, TextValue)
    assert json.loads(raw_profile.value)["archive_policy"] == policy.to_dict()
    loaded = await sessions_store.get_session(SessionId("s-policy"))
    assert loaded is not None
    assert loaded.profile == profile

    agent_store = AgentStore(engine, clock=lambda: NOW)
    await agent_store.ensure_schema()
    record = AgentRecordData(
        agent_id="agent-policy",
        session_id=SessionId("s-policy"),
        parent_session_id=SessionId("s-parent"),
        role_id="role-char",
        kind=AgentKind.SUBAGENT,
        profile=profile,
        cwd=None,
    )
    # Parent session required by agent store references.
    await sessions_store.create_session(
        Session(
            id=SessionId("s-parent"),
            role="role-parent",
            cwd=None,
            created_at=NOW,
        )
    )
    saved = await agent_store.save_agent(record)
    assert saved.profile == profile

    if backend == "json":
        reopened_store = ArchiveSessionStore(
            ArchiveEngine(
                registry, StorageAdapter(resolver.make_json_storage(tmp_path / "sessions"))
            ),
            clock=lambda: NOW,
        )
        await reopened_store.ensure_schema()
        reopened = await reopened_store.get_session(SessionId("s-policy"))
        assert reopened is not None
        assert reopened.profile == profile
        reopened_agent_store = AgentStore(
            ArchiveEngine(
                registry, StorageAdapter(resolver.make_json_storage(tmp_path / "sessions"))
            ),
            clock=lambda: NOW,
        )
        await reopened_agent_store.ensure_schema()
        reopened_agent = await reopened_agent_store.get_agent("agent-policy")
        assert reopened_agent is not None
        assert reopened_agent.profile == profile


async def test_child_profile_cannot_widen_archive_policy(tmp_path: Path) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    parent_policy = ArchiveAccessPolicy(
        character_id="char-parent",
        character_ref="hellen://axis/entity/char-parent",
        allowed_archive_ids=("legacy", "notes"),
        allowed_kinds=("hellen.notes.note", "hellen.notes.character"),
        read_mode=ArchiveReadMode.KIND_FILTER,
        write_mode=ArchiveWriteMode.EDIT_OWN,
    )
    await runtime.put_role(
        RoleSpec(
            id="role-parent",
            model="echo",
            tools=("archive.read", "workspace.read"),
            archive_policy=parent_policy,
        )
    )
    await runtime.put_role(RoleSpec(id="role-child", model="echo", tools=("archive.read",)))
    parent = await runtime.create_session(
        "role-parent",
        cwd="/work",
        profile=SessionProfile(
            tools=("archive.read", "workspace.read"),
            archive_policy=parent_policy,
        ),
    )

    narrow_child_policy = ArchiveAccessPolicy(
        allowed_archive_ids=("legacy",),
        allowed_kinds=("hellen.notes.note",),
        read_mode=ArchiveReadMode.KIND_FILTER,
        write_mode=ArchiveWriteMode.APPROVAL_ONLY,
    )
    result = await runtime.spawn_agent(
        parent.id,
        "role-child",
        "task",
        profile=SessionProfile(
            tools=("archive.read",),
            archive_policy=narrow_child_policy,
        ),
    )
    assert result.session_id
    child = await runtime.sessions.session(result.session_id)
    assert child.profile is not None
    assert child.profile.archive_policy == ArchiveAccessPolicy(
        character_id="char-parent",
        character_ref="hellen://axis/entity/char-parent",
        allowed_archive_ids=("legacy",),
        allowed_kinds=("hellen.notes.note",),
        read_mode=ArchiveReadMode.KIND_FILTER,
        write_mode=ArchiveWriteMode.APPROVAL_ONLY,
    )

    # Child with no policy inherits the parent archive policy.
    inherited = await runtime.spawn_agent(
        parent.id,
        "role-child",
        "task",
        profile=SessionProfile(tools=("archive.read",)),
    )
    inherited_child = await runtime.sessions.session(inherited.session_id)
    assert inherited_child.profile is not None
    assert inherited_child.profile.archive_policy == parent_policy

    # Explicit widening attempts fail closed.
    widening_policies = [
        ArchiveAccessPolicy(allowed_archive_ids=(), allowed_kinds=("hellen.notes.note",)),
        ArchiveAccessPolicy(
            allowed_archive_ids=("legacy",),
            allowed_kinds=("hellen.notes.note", "hellen.media.photo"),
        ),
        ArchiveAccessPolicy(
            allowed_archive_ids=("legacy",),
            allowed_kinds=("hellen.notes.note",),
            read_mode=ArchiveReadMode.ALL,
        ),
        ArchiveAccessPolicy(
            allowed_archive_ids=("legacy",),
            allowed_kinds=("hellen.notes.note",),
            read_mode=ArchiveReadMode.SHARED_RELATED,
        ),
        ArchiveAccessPolicy(
            allowed_archive_ids=("legacy",),
            allowed_kinds=("hellen.notes.note",),
            write_mode=ArchiveWriteMode.ALL,
        ),
        ArchiveAccessPolicy(
            character_id="char-other",
            allowed_archive_ids=("legacy",),
            allowed_kinds=("hellen.notes.note",),
        ),
        ArchiveAccessPolicy(
            character_ref="hellen://axis/entity/char-other",
            allowed_archive_ids=("legacy",),
            allowed_kinds=("hellen.notes.note",),
        ),
    ]
    for wide_policy in widening_policies:
        with pytest.raises(PolicyDeniedError):
            await runtime.spawn_agent(
                parent.id,
                "role-child",
                "task",
                profile=SessionProfile(
                    tools=("archive.read",),
                    archive_policy=wide_policy,
                ),
            )


async def test_no_workspace_character_role_and_optional_policy_narrowing(
    tmp_path: Path,
) -> None:
    runtime = await build_runtime(tmp_path / "ledger", tmp_path / "model")
    policy = _policy()
    role = await runtime.put_role(
        RoleSpec(
            id="role-character",
            model="echo",
            tools=("archive.read",),
            archive_policy=policy,
        )
    )
    assert role.facets["role_archive_policy"]
    session = await runtime.create_session("role-character")
    assert session.cwd is None
    assert session.profile is not None
    assert session.profile.archive_policy == policy
    reply = await runtime.send(session.id, "hello")
    assert reply.agent_turn.text == "echo: hello"
    history = await runtime.history(session.id)
    assert [turn.text for turn in history] == ["hello", "echo: hello"]

    # Parent with no policy (legacy unrestricted) may have a restricted child.
    await runtime.put_role(RoleSpec(id="role-legacy", model="echo"))
    await runtime.put_role(RoleSpec(id="role-child", model="echo"))
    legacy_parent = await runtime.create_session("role-legacy")
    child_policy = ArchiveAccessPolicy(allowed_archive_ids=("legacy",))
    child = await runtime.spawn_agent(
        legacy_parent.id,
        "role-child",
        "task",
        profile=SessionProfile(
            tools=(),
            archive_policy=child_policy,
        ),
    )
    child_session = await runtime.sessions.session(child.session_id)
    assert child_session.profile is not None
    assert child_session.profile.archive_policy == child_policy
