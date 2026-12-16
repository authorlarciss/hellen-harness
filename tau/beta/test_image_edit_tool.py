"""tau/beta: image.edit tool with MemoryBlobStore + fake ImageBackend."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId
from hellen_storage.psi.contracts.alpha import BlobRef
from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_harness.beta.public.builtin_tools import ImageEditTool
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ChatRequest,
    ImageBackend,
    ModelManifest,
    ResponderReply,
    Session,
    SessionId,
    ToolCall,
    ToolContext,
    ToolRisk,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


class FakeImageBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str, str, dict[str, Any]]] = []

    async def edit(
        self,
        init_bytes: bytes,
        media_type: str,
        prompt: str,
        params: Any,
    ) -> tuple[bytes, str]:
        copied = dict(params)
        self.calls.append((init_bytes, media_type, prompt, copied))
        return init_bytes + b"|" + prompt.encode(), "image/png"


class CorruptBlobStore(MemoryBlobStore):
    async def get(self, sha256: str) -> bytes | None:
        return b"corrupt"


class ScriptedProvider:
    manifest = ModelManifest(
        provider_id="scripted",
        model="scripted-1",
        capabilities=("chat", "tools"),
        context_window=8192,
        max_output=1024,
        tools=True,
    )

    def __init__(self, replies: list[ResponderReply]) -> None:
        self._replies = list(replies)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return self._replies.pop(0)

    def stream(self, request: ChatRequest) -> Any:
        async def gen() -> Any:
            yield await self.complete(request)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


def _context() -> ToolContext:
    return ToolContext(scopes=frozenset({"image.edit"}))


def _request() -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="edit",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt="edit image")


async def _setup() -> tuple[MemoryBlobStore, BlobRef, FakeImageBackend]:
    store = MemoryBlobStore()
    init_ref = await store.put(b"input-image", "image/png")
    backend = FakeImageBackend()
    assert isinstance(backend, ImageBackend)
    return store, init_ref, backend


def test_image_edit_manifest() -> None:
    spec = ImageEditTool.manifest.specs[0]
    assert spec.name == "image.edit"
    assert spec.risk is ToolRisk.EXECUTE
    assert spec.requires_approval is True
    assert spec.scopes == ("image.edit",)
    assert "init" in spec.input_schema["properties"]
    assert "prompt" in spec.input_schema["properties"]


async def test_image_edit_output_roundtrip_and_params() -> None:
    store, init_ref, backend = await _setup()
    tool = ImageEditTool(store, backend)
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate(),
    )
    result = await dispatcher.execute(
        ToolCall(
            id="img-1",
            name="image.edit",
            arguments={
                "init": f"blob://{init_ref.sha256}",
                "prompt": "make blue",
                "denoise": 0.5,
                "steps": 4,
                "seed": 7,
            },
        ),
        _context(),
    )
    assert result.ok is True
    output = result.output
    assert isinstance(output, dict)
    assert output["uri"] == f"blob://{output['sha256']}"
    assert output["blob_ref"]["sha256"] == output["sha256"]
    assert "base64" not in json.dumps(output)
    stored = await store.get(output["sha256"])
    assert stored == b"input-image|make blue"
    assert backend.calls == [
        (b"input-image", "image/png", "make blue", {"denoise": 0.5, "steps": 4, "seed": 7})
    ]

    # BlobRef and dict init forms also work.
    backend2 = FakeImageBackend()
    tool2 = ImageEditTool(store, backend2)
    dispatcher2 = ToolDispatcher(
        ToolRegistry(builtins=[tool2]),
        approval_gate=AllowGate(),
    )
    result_ref = await dispatcher2.execute(
        ToolCall(
            id="img-2",
            name="image.edit",
            arguments={"init": init_ref, "prompt": "ref"},
        ),
        _context(),
    )
    assert result_ref.ok is True
    result_dict = await dispatcher2.execute(
        ToolCall(
            id="img-3",
            name="image.edit",
            arguments={
                "init": {
                    "sha256": init_ref.sha256,
                    "media_type": "image/png",
                    "size": init_ref.size,
                },
                "prompt": "dict",
            },
        ),
        _context(),
    )
    assert result_dict.ok is True


async def test_image_edit_requires_approval() -> None:
    store, init_ref, backend = await _setup()
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[ImageEditTool(store, backend)]))
    with pytest.raises(ApprovalRequiredError):
        await dispatcher.execute(
            ToolCall(
                id="img-1",
                name="image.edit",
                arguments={"init": f"blob://{init_ref.sha256}", "prompt": "x"},
            ),
            _context(),
        )


async def test_image_edit_validation_missing_integrity_and_prompt() -> None:
    store, init_ref, backend = await _setup()
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[ImageEditTool(store, backend)]),
        approval_gate=AllowGate(),
    )

    missing = await dispatcher.execute(
        ToolCall(
            id="img-1",
            name="image.edit",
            arguments={"init": "blob://" + "0" * 64, "prompt": "x"},
        ),
        _context(),
    )
    assert missing.ok is False and "not found" in (missing.error or "")

    bad_prompt = await dispatcher.execute(
        ToolCall(
            id="img-2",
            name="image.edit",
            arguments={"init": f"blob://{init_ref.sha256}", "prompt": "   "},
        ),
        _context(),
    )
    assert bad_prompt.ok is False

    bad_init = await dispatcher.execute(
        ToolCall(
            id="img-3",
            name="image.edit",
            arguments={"init": "not-a-blob", "prompt": "x"},
        ),
        _context(),
    )
    assert bad_init.ok is False

    wrong_ref = BlobRef(
        sha256=init_ref.sha256,
        media_type="image/jpeg",
        size=init_ref.size,
    )
    mismatch = await dispatcher.execute(
        ToolCall(
            id="img-4",
            name="image.edit",
            arguments={"init": wrong_ref, "prompt": "x"},
        ),
        _context(),
    )
    assert mismatch.ok is False and "metadata" in (mismatch.error or "")

    bad_denoise = await dispatcher.execute(
        ToolCall(
            id="img-5",
            name="image.edit",
            arguments={
                "init": f"blob://{init_ref.sha256}",
                "prompt": "x",
                "denoise": 2,
            },
        ),
        _context(),
    )
    assert bad_denoise.ok is False

    corrupt_store = CorruptBlobStore()
    corrupt_ref = await corrupt_store.put(b"good-image", "image/png")
    corrupt = ToolDispatcher(
        ToolRegistry(builtins=[ImageEditTool(corrupt_store, FakeImageBackend())]),
        approval_gate=AllowGate(),
    )
    integrity = await corrupt.execute(
        ToolCall(
            id="img-6",
            name="image.edit",
            arguments={"init": f"blob://{corrupt_ref.sha256}", "prompt": "x"},
        ),
        _context(),
    )
    assert integrity.ok is False and "integrity" in (integrity.error or "")


async def test_image_edit_tool_loop_roundtrip() -> None:
    store, init_ref, backend = await _setup()
    provider = ScriptedProvider(
        [
            ResponderReply(
                tool_calls=(
                    ToolCall(
                        id="call-img",
                        name="image.edit",
                        arguments={
                            "init": f"blob://{init_ref.sha256}",
                            "prompt": "loop",
                        },
                    ),
                )
            ),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(
            ToolRegistry(builtins=[ImageEditTool(store, backend)]),
            approval_gate=AllowGate(),
        ),
    )
    result = await loop.run(_request(), _context())
    assert result.text == "done"
    assert len(result.steps) == 1
    step = result.steps[0]
    assert step.tool_result.ok is True
    output = step.tool_result.output
    assert isinstance(output, dict)
    assert output["uri"].startswith("blob://")
    assert await store.get(output["sha256"]) == b"input-image|loop"


async def test_build_runtime_optional_image_tool_registration(tmp_path: Any) -> None:
    store, _, backend = await _setup()
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        blob_store=store,
        backend=backend,
    )
    assert runtime.tool_registry is not None
    registration = runtime.tool_registry.get("image.edit")
    assert registration.spec.name == "image.edit"
    assert registration.spec.requires_approval is True
    assert runtime.tool_loop is not None
    direct = ToolRegistry(blob_store=store, image_backend=backend)
    assert direct.get("image.edit").spec.name == "image.edit"
