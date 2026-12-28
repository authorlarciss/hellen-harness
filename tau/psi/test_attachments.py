"""tau/psi: user turn attachments through send/stream/history/reopen."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_harness.alpha.public.archive_type import manifest
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import (
    BlobRefBlock,
    ChatRequest,
    ResponderReply,
    RoleSpec,
    StreamChunk,
    StreamKind,
    TextBlock,
)


class CaptureResponder:
    def __init__(self) -> None:
        self.requests: list[ChatRequest] = []

    async def respond(self, request: ChatRequest) -> ResponderReply:
        self.requests.append(request)
        return ResponderReply(text=f"reply: {request.user_turn.text}")

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.requests.append(request)
        yield StreamChunk(text="reply: ")
        yield StreamChunk(text=request.user_turn.text)


async def _runtime(root: Path, responder: Any) -> Any:
    runtime = await build_runtime(root / "sessions", root / "model", responder=responder)
    await runtime.put_role(RoleSpec(id="role-dev", model="echo"))
    return runtime


async def test_send_with_blob_attachment_and_history(tmp_path: Path) -> None:
    capture = CaptureResponder()
    runtime = await _runtime(tmp_path, capture)
    store = MemoryBlobStore()
    ref = await store.put(b"\x89PNG\r\n\x1a\nimg", "image/png")
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "look", attachments=(ref,))
    assert result.user_turn.attachments == (ref,)
    assert result.agent_turn.attachments == ()
    request = capture.requests[-1]
    assert request.blocks[0] == TextBlock(request.prompt)
    assert request.blocks[1] == BlobRefBlock(blob_ref=ref)
    assert len(request.blocks) == 2

    history = await runtime.history(session.id)
    assert history[0].attachments == (ref,)
    assert history[1].attachments == ()
    line = await runtime.line(session.id)
    assert line[0].attachments == (ref,)
    assert "hellen.session.turn_attachments" in manifest().canonical_axis_ids


async def test_send_blocks_derives_attachments(tmp_path: Path) -> None:
    capture = CaptureResponder()
    runtime = await _runtime(tmp_path, capture)
    store = MemoryBlobStore()
    ref = await store.put(b"image", "image/png")
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(
        session.id,
        "look",
        blocks=(TextBlock("custom text"), BlobRefBlock(blob_ref=ref)),
    )
    assert result.user_turn.attachments == (ref,)
    request = capture.requests[-1]
    assert request.blocks == (TextBlock("custom text"), BlobRefBlock(blob_ref=ref))


async def test_stream_with_blob_attachment(tmp_path: Path) -> None:
    capture = CaptureResponder()
    runtime = await _runtime(tmp_path, capture)
    store = MemoryBlobStore()
    ref = await store.put(b"stream-image", "image/jpeg")
    session = await runtime.create_session("role-dev", cwd="/work")
    events = [
        event async for event in runtime.stream(session.id, "stream look", attachments=(ref,))
    ]
    user_event = next(event for event in events if event.kind is StreamKind.USER)
    assert user_event.turn is not None
    assert user_event.turn.attachments == (ref,)
    request = capture.requests[-1]
    assert request.blocks[0] == TextBlock(request.prompt)
    assert request.blocks[1] == BlobRefBlock(blob_ref=ref)
    done = next(event for event in events if event.kind is StreamKind.DONE)
    assert done.turn is not None and done.turn.attachments == ()
    line = await runtime.line(session.id)
    assert line[0].attachments == (ref,)


async def test_attachments_persist_after_json_reopen(tmp_path: Path) -> None:
    capture = CaptureResponder()
    first = await _runtime(tmp_path / "persist", capture)
    store = MemoryBlobStore()
    ref = await store.put(b"persisted-image", "image/png")
    session = await first.create_session("role-dev", cwd="/work")
    await first.send(session.id, "with image", attachments=(ref,))

    second_capture = CaptureResponder()
    second = await build_runtime(
        tmp_path / "persist" / "sessions",
        tmp_path / "persist" / "model",
        responder=second_capture,
    )
    history = await second.history(session.id)
    assert history[0].attachments == (ref,)
    line = await second.line(session.id)
    assert line[0].attachments == (ref,)

    # No-attachment path stays backward compatible.
    result = await second.send(session.id, "plain")
    assert result.user_turn.attachments == ()
    request = second_capture.requests[-1]
    assert request.blocks == (TextBlock(request.prompt),)
    assert all(not isinstance(block, BlobRefBlock) for block in request.blocks)
