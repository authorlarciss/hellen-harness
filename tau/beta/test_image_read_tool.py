"""tau/beta: image.read tool via IBlobStore with header metadata parsing."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId
from hellen_storage.psi.contracts.alpha import BlobRef
from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_harness.beta.public.builtin_tools import ImageReadTool
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ModelManifest,
    ResponderReply,
    Session,
    SessionId,
    StreamChunk,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolRisk,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolLoop, ToolRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def png_bytes(width: int, height: int) -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\rIHDR"
        + width.to_bytes(4, "big")
        + height.to_bytes(4, "big")
        + b"\x08\x06\x00\x00\x00\x00\x00\x00\x00"
    )


def jpeg_bytes(width: int, height: int) -> bytes:
    return (
        b"\xff\xd8\xff\xc0\x00\x0b\x08"
        + height.to_bytes(2, "big")
        + width.to_bytes(2, "big")
        + b"\x01\x01\x11\x00\xff\xd9"
    )


def webp_bytes(width: int, height: int) -> bytes:
    return (
        b"RIFF"
        + (22).to_bytes(4, "little")
        + b"WEBP"
        + b"VP8X"
        + (10).to_bytes(4, "little")
        + b"\x00\x00\x00\x00"
        + (width - 1).to_bytes(3, "little")
        + (height - 1).to_bytes(3, "little")
    )


class CorruptGetStore(MemoryBlobStore):
    async def get(self, sha256: str) -> bytes | None:
        return b"corrupt"


class WrongSizeStore(MemoryBlobStore):
    async def stat(self, sha256: str) -> BlobRef | None:
        ref = await super().stat(sha256)
        if ref is None:
            return None
        return BlobRef(sha256=ref.sha256, media_type=ref.media_type, size=ref.size + 1)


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
        self.replies = list(replies)
        self.requests: list[ChatRequest] = []

    async def complete(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return self.replies.pop(0)

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async def gen() -> AsyncIterator[StreamChunk]:
            reply = await self.complete(request)
            yield StreamChunk(text=reply.text, usage=reply.usage, tool_calls=reply.tool_calls)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


def _context() -> ToolContext:
    return ToolContext(scopes=frozenset({"image.read"}))


def _request() -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="read image",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt="read image")


async def _dispatch(
    store: MemoryBlobStore,
    arguments: dict[str, Any],
) -> ToolResult:
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[ImageReadTool(store)]))
    return await dispatcher.execute(
        ToolCall(id="img-read", name="image.read", arguments=arguments),
        _context(),
    )


def test_image_read_manifest() -> None:
    spec = ImageReadTool.manifest.specs[0]
    assert spec.name == "image.read"
    assert spec.risk is ToolRisk.READ
    assert spec.requires_approval is False
    assert spec.scopes == ("image.read",)
    props = spec.input_schema["properties"]
    for key in ("blob", "sha256", "uri", "blob_ref", "max_bytes"):
        assert key in props


async def test_image_read_png_jpeg_webp_and_unknown_dimensions() -> None:
    store = MemoryBlobStore()
    png_ref = await store.put(png_bytes(320, 200), "image/png")
    jpeg_ref = await store.put(jpeg_bytes(640, 480), "image/jpeg")
    webp_ref = await store.put(webp_bytes(111, 222), "image/webp")
    unknown_ref = await store.put(b"GIF89a-not-parsed", "image/gif")

    png_result = await _dispatch(store, {"blob": f"blob://{png_ref.sha256}"})
    assert png_result.ok is True
    assert png_result.output == {
        "blob_ref": {
            "sha256": png_ref.sha256,
            "media_type": "image/png",
            "size": png_ref.size,
        },
        "sha256": png_ref.sha256,
        "media_type": "image/png",
        "size": png_ref.size,
        "uri": f"blob://{png_ref.sha256}",
        "width": 320,
        "height": 200,
    }
    assert "base64" not in json.dumps(png_result.output).lower()
    assert "data:" not in json.dumps(png_result.output).lower()

    jpeg_result = await _dispatch(store, {"sha256": jpeg_ref.sha256})
    assert jpeg_result.ok is True and isinstance(jpeg_result.output, dict)
    assert (jpeg_result.output["width"], jpeg_result.output["height"]) == (640, 480)

    webp_result = await _dispatch(store, {"uri": f"blob://{webp_ref.sha256}"})
    assert webp_result.ok is True and isinstance(webp_result.output, dict)
    assert (webp_result.output["width"], webp_result.output["height"]) == (111, 222)

    unknown_result = await _dispatch(store, {"blob_ref": unknown_ref})
    assert unknown_result.ok is True and isinstance(unknown_result.output, dict)
    assert unknown_result.output["width"] is None
    assert unknown_result.output["height"] is None


async def test_image_read_reference_forms_and_metadata_check() -> None:
    store = MemoryBlobStore()
    ref = await store.put(png_bytes(10, 20), "image/png")

    forms: list[dict[str, Any]] = [
        {"blob": f"blob://{ref.sha256}"},
        {"blob": ref},
        {"sha256": ref.sha256},
        {"uri": f"blob://{ref.sha256}"},
        {"blob_ref": ref},
        {
            "blob_ref": {
                "sha256": ref.sha256,
                "media_type": ref.media_type,
                "size": ref.size,
            }
        },
    ]
    for arguments in forms:
        result = await _dispatch(store, arguments)
        assert result.ok is True, (arguments, result.error)
        assert isinstance(result.output, dict)
        assert result.output["width"] == 10 and result.output["height"] == 20

    wrong_metadata = {
        "blob_ref": {
            "sha256": ref.sha256,
            "media_type": "image/jpeg",
            "size": ref.size,
        }
    }
    mismatch = await _dispatch(store, wrong_metadata)
    assert mismatch.ok is False
    assert "metadata" in (mismatch.error or "")

    conflict = await _dispatch(
        store,
        {
            "sha256": ref.sha256,
            "uri": f"blob://{'0' * 64}",
        },
    )
    assert conflict.ok is False
    assert "conflicting" in (conflict.error or "")


async def test_image_read_missing_mime_integrity_size_and_max_bytes() -> None:
    store = MemoryBlobStore()
    ref = await store.put(png_bytes(16, 16), "image/png")

    missing = await _dispatch(store, {"sha256": "0" * 64})
    assert missing.ok is False and "not found" in (missing.error or "")

    no_source = await _dispatch(store, {})
    assert no_source.ok is False

    text_ref = await store.put(b"plain text", "text/plain")
    wrong_mime = await _dispatch(store, {"blob_ref": text_ref})
    assert wrong_mime.ok is False
    assert "media_type" in (wrong_mime.error or "")

    corrupt_store = CorruptGetStore()
    corrupt_ref = await corrupt_store.put(png_bytes(5, 5), "image/png")
    integrity = await _dispatch(corrupt_store, {"sha256": corrupt_ref.sha256})
    assert integrity.ok is False
    assert "integrity" in (integrity.error or "")

    wrong_size_store = WrongSizeStore()
    wrong_size_ref = await wrong_size_store.put(png_bytes(7, 7), "image/png")
    wrong_size = await _dispatch(wrong_size_store, {"sha256": wrong_size_ref.sha256})
    assert wrong_size.ok is False
    assert "size mismatch" in (wrong_size.error or "")

    too_big = await _dispatch(
        store,
        {"sha256": ref.sha256, "max_bytes": ref.size - 1},
    )
    assert too_big.ok is False and "max_bytes" in (too_big.error or "")
    exact = await _dispatch(
        store,
        {"sha256": ref.sha256, "max_bytes": ref.size},
    )
    assert exact.ok is True


async def test_image_read_tool_loop_and_optional_registration(tmp_path: Path) -> None:
    store = MemoryBlobStore()
    ref = await store.put(png_bytes(128, 64), "image/png")
    provider = ScriptedProvider(
        [
            ResponderReply(
                tool_calls=(
                    ToolCall(
                        id="call-img-read",
                        name="image.read",
                        arguments={"blob_ref": ref},
                    ),
                )
            ),
            ResponderReply(text="done"),
        ]
    )
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[ImageReadTool(store)])),
    )
    result = await loop.run(_request(), _context())
    assert result.text == "done"
    assert len(result.steps) == 1
    step = result.steps[0]
    assert step.tool_result.ok is True
    output = step.tool_result.output
    assert isinstance(output, dict)
    assert output["width"] == 128 and output["height"] == 64
    assert provider.requests[1].tool_results[0].output == output

    registry = ToolRegistry(blob_store=store)
    registration = registry.get("image.read")
    assert registration.spec.name == "image.read"
    assert registration.spec.risk is ToolRisk.READ

    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        blob_store=store,
    )
    assert runtime.tool_registry is not None
    assert runtime.tool_registry.get("image.read").spec.scopes == ("image.read",)
    assert runtime.tool_loop is not None
