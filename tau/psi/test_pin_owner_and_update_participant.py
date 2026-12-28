"""tau/psi: Pin owner archive API and public participant updates."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from hellen_agora.delta.public import StorageAdapter
from hellen_agora.psi.contracts.beta import ArchiveEngine, ArchiveTypeRegistry
from hellen_storage.psi.contracts.delta import StorageResolver

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.beta.public.archive_sessions import (
    ArchiveSessionStore,
    ArchiveSessionStoreError,
)
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ContextMode,
    ContextSettings,
    DynOwner,
    Participant,
    ParticipantKind,
    ParticipantStatus,
    Pin,
    PinAuthor,
    PinId,
    ResponderReply,
    RoleSpec,
    Session,
    SessionId,
    StreamChunk,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class Capture:
    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return ResponderReply(text="ok")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(text="ok")


def _store(tmp_path: Path) -> ArchiveSessionStore:
    storage = StorageResolver().make_json_storage(tmp_path / "ledger")
    engine = ArchiveEngine(
        ArchiveTypeRegistry(builtins=[manifest()]),
        StorageAdapter(storage),
    )
    return ArchiveSessionStore(engine, clock=lambda: NOW)


def _session(session_id: str = "s-pins") -> Session:
    return Session(
        id=SessionId(session_id),
        role="role-dev",
        cwd="/work",
        created_at=NOW,
    )


def _pin(
    pin_id: str,
    text: str,
    *,
    session_id: str = "s-pins",
    owner: DynOwner | str = "shared",
    author: PinAuthor = PinAuthor.USER,
    supersedes: PinId | None = None,
) -> Pin:
    return Pin(
        id=PinId(pin_id),
        session_id=SessionId(session_id),
        text=text,
        created_at=NOW,
        author=author,
        supersedes=supersedes,
        owner=DynOwner.coerce(owner),
    )


def _participant(
    participant_id: str,
    *,
    session_id: str = "s-pin-runtime",
    kind: ParticipantKind = ParticipantKind.AGENT,
    metadata: dict[str, Any] | None = None,
) -> Participant:
    return Participant(
        participant_id=participant_id,
        session_id=SessionId(session_id),
        kind=kind,
        display_name=participant_id.title(),
        metadata={} if metadata is None else metadata,
    )


async def test_pin_archive_owner_supersedes_reopen_and_legacy(tmp_path: Path) -> None:
    item = manifest()
    for axis in (
        "hellen.session.pin_owner",
        "hellen.session.pin_author",
        "hellen.session.pin_supersedes",
    ):
        assert axis in item.canonical_axis_ids

    store = _store(tmp_path)
    await store.ensure_schema()
    session = _session()
    await store.create_session(session)
    shared = _pin("p-shared", "SHARED-PIN")
    alice = _pin(
        "p-alice",
        "ALICE-PIN",
        owner="participant:alice",
        author=PinAuthor.AGENT,
    )
    bob = _pin(
        "p-bob",
        "BOB-PIN",
        owner="participant:bob",
        author=PinAuthor.AGENT,
    )
    assert await store.append_pin(shared) == shared
    assert await store.append_pin(session.id, alice) == alice
    assert await store.append_pin(pin=bob) == bob
    assert [pin.id for pin in await store.list_pins(session.id)] == [
        PinId("p-shared"),
        PinId("p-alice"),
        PinId("p-bob"),
    ]
    assert [pin.id for pin in await store.list_pins(session.id, owner="shared")] == [
        PinId("p-shared")
    ]
    assert [pin.id for pin in await store.list_pins(session.id, owner="participant:alice")] == [
        PinId("p-alice")
    ]
    assert await store.get_pin(session.id, PinId("p-alice")) == alice
    assert await store.get_pin(session.id, PinId("missing")) is None
    assert await store.get_pin(SessionId("other"), PinId("p-alice")) is None

    # Same-owner supersedes allowed; cross-owner rejected; active_only hides old.
    replacement = _pin(
        "p-shared-2",
        "SHARED-PIN-2",
        supersedes=shared.id,
    )
    await store.append_pin(replacement)
    assert [pin.id for pin in await store.list_pins(session.id, active_only=True)] == [
        PinId("p-alice"),
        PinId("p-bob"),
        PinId("p-shared-2"),
    ]
    with pytest.raises(ArchiveSessionStoreError, match="another owner"):
        await store.append_pin(
            _pin(
                "p-bad-supersede",
                "bad",
                owner="participant:alice",
                supersedes=shared.id,
            )
        )
    with pytest.raises(ArchiveSessionStoreError, match="already exists"):
        await store.append_pin(shared)

    # JSON reopen preserves owner/author/supersedes/order.
    reopened = _store(tmp_path)
    reopened_pins = await reopened.list_pins(session.id)
    assert reopened_pins[0] == shared
    assert reopened_pins[1] == alice
    assert reopened_pins[2] == bob
    assert reopened_pins[3] == replacement
    assert reopened_pins[3].owner == "shared"
    assert reopened_pins[3].supersedes == shared.id
    assert reopened_pins[1].author is PinAuthor.AGENT
    assert [pin.id for pin in await reopened.list_pins(session.id, active_only=True)] == [
        PinId("p-alice"),
        PinId("p-bob"),
        PinId("p-shared-2"),
    ]

    # Legacy entity missing owner/author/supersedes reads defaults shared/user/none.
    legacy_pin = _pin("p-legacy", "LEGACY")
    legacy_entity = store._pin_entity(  # noqa: SLF001
        legacy_pin,
        order=9,
        created_at=NOW,
        updated_at=NOW,
    )
    legacy_facets = dict(legacy_entity.facets)
    for axis in (
        "hellen.session.pin_owner",
        "hellen.session.pin_author",
        "hellen.session.pin_supersedes",
    ):
        legacy_facets.pop(axis, None)
    parsed = store._pin_from_entity(  # noqa: SLF001
        replace(legacy_entity, facets=legacy_facets)
    )
    assert parsed.owner == "shared"
    assert parsed.author is PinAuthor.USER
    assert parsed.supersedes is None
    assert parsed.text == "LEGACY"


async def test_pin_runtime_api_and_owner_visible_context(tmp_path: Path) -> None:
    capture = Capture()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(RoleSpec(id="role-assistant", model="echo"))
    session = await runtime.create_session("role-assistant", cwd="/work")
    await runtime.append_participant(
        session.id,
        _participant("alice", session_id=str(session.id)),
    )
    await runtime.set_context(
        session.id,
        ContextSettings(mode=ContextMode.DYNAMIC, raw_tail=0),
    )
    await runtime.write_pin(
        session.id,
        "SHARED-PIN",
        owner="shared",
    )
    await runtime.write_pin(
        session.id,
        "ALICE-PIN",
        owner="participant:alice",
        author=PinAuthor.AGENT,
    )
    await runtime.append_pin(
        session.id,
        Pin(
            id=PinId("p-bob"),
            session_id=session.id,
            text="BOB-PIN",
            created_at=NOW,
            author=PinAuthor.AGENT,
            owner=DynOwner.participant("bob"),
        ),
    )
    assert [pin.text for pin in await runtime.pins(session.id)] == [
        "SHARED-PIN",
        "ALICE-PIN",
        "BOB-PIN",
    ]
    shared_pins = await runtime.pins(session.id, owner="shared")
    assert [pin.text for pin in shared_pins] == ["SHARED-PIN"]
    alice_pins = await runtime.pins(
        session.id,
        owner=DynOwner.participant("alice"),
    )
    assert [pin.text for pin in alice_pins] == ["ALICE-PIN"]
    assert [pin.text for pin in await runtime.list_pins(session.id)] == [
        "SHARED-PIN",
        "ALICE-PIN",
        "BOB-PIN",
    ]
    assert (await runtime.get_pin(session.id, alice_pins[0].id)) == alice_pins[0]

    await runtime.send(session.id, "to alice", participant_id="alice")
    prompt = capture.requests[-1].prompt
    assert "SHARED-PIN" in prompt
    assert "ALICE-PIN" in prompt
    assert "BOB-PIN" not in prompt

    # Legacy/default send sees shared pins only.
    await runtime.send(session.id, "legacy")
    legacy_prompt = capture.requests[-1].prompt
    assert "SHARED-PIN" in legacy_prompt
    assert "ALICE-PIN" not in legacy_prompt
    assert "BOB-PIN" not in legacy_prompt

    # Reopen keeps pin owner and filtering.
    reopened = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=Capture(),
    )
    reopened_pins = await reopened.pins(session.id)
    assert [(pin.text, pin.owner) for pin in reopened_pins] == [
        ("SHARED-PIN", "shared"),
        ("ALICE-PIN", "participant:alice"),
        ("BOB-PIN", "participant:bob"),
    ]


async def test_public_update_participant_metadata_status_reopen_no_secrets(
    tmp_path: Path,
) -> None:
    capture = Capture()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=capture,
    )
    await runtime.put_role(RoleSpec(id="role-assistant", model="echo"))
    session = await runtime.create_session("role-assistant", cwd="/work")
    added = await runtime.append_participant(
        session.id,
        _participant(
            "worker",
            session_id=str(session.id),
            metadata={"team": "core", "api_key": "append-secret"},
        ),
    )
    assert added.metadata == {"team": "core", "api_key": "<redacted>"}
    assert "append-secret" not in json.dumps(added.metadata)

    disabled = await runtime.update_participant(
        session.id,
        "worker",
        status="disabled",
    )
    assert disabled.status is ParticipantStatus.DISABLED
    assert disabled.metadata == {"team": "core", "api_key": "<redacted>"}

    metadata_only = await runtime.update_participant(
        session.id,
        "worker",
        metadata={"team": "meta-only"},
    )
    assert metadata_only.status is ParticipantStatus.DISABLED
    assert metadata_only.metadata == {"team": "meta-only"}

    updated = await runtime.update_participant(
        session.id,
        "worker",
        status=ParticipantStatus.ACTIVE,
        metadata={
            "team": "new",
            "password": "pw",
            "nested": {"token": "secret-token", "safe": 1},
            "items": [{"api_key": "x"}],
        },
    )
    assert updated.status is ParticipantStatus.ACTIVE
    assert updated.metadata["password"] == "<redacted>"
    assert updated.metadata["nested"] == {"token": "<redacted>", "safe": 1}
    assert updated.metadata["items"] == [{"api_key": "<redacted>"}]
    dumped = json.dumps(updated.metadata)
    assert "pw" not in dumped
    assert "secret-token" not in dumped
    assert "append-secret" not in dumped

    # Defaults/no-op and validation.
    unchanged = await runtime.update_participant(session.id, "worker")
    assert unchanged == updated
    with pytest.raises(ValueError, match="invalid participant status"):
        await runtime.update_participant(session.id, "worker", status="bogus")
    with pytest.raises(ValueError, match="object"):
        await runtime.update_participant(
            session.id,
            "worker",
            metadata=cast(Any, ["bad"]),
        )
    with pytest.raises(ValueError, match="JSON-safe"):
        await runtime.update_participant(
            session.id,
            "worker",
            metadata={"bad": b"bytes"},
        )
    with pytest.raises(ArchiveSessionStoreError, match="not found"):
        await runtime.update_participant(session.id, "missing", status="active")

    # Store-level owner checks: wrong session cannot update existing participant.
    store = _store(tmp_path)
    other = _session("s-other")
    await store.create_session(other)
    with pytest.raises(ArchiveSessionStoreError, match="not found"):
        await store.update_participant(
            other.id,
            "worker",
            status="disabled",
        )
    # Store-level metadata/status update also works directly.
    direct = await store.update_participant(
        session.id,
        "worker",
        status="disabled",
        metadata={"team": "direct"},
    )
    assert direct.status is ParticipantStatus.DISABLED
    assert direct.metadata == {"team": "direct"}

    # Reopen persists updated status/metadata and no secrets.
    reopened = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=Capture(),
    )
    loaded = await reopened.get_participant(session.id, "worker")
    assert loaded is not None
    assert loaded.status is ParticipantStatus.DISABLED
    assert loaded.metadata == {"team": "direct"}
    assert "secret" not in json.dumps(loaded.metadata)
    listed = await reopened.participants(session.id)
    assert loaded in listed
