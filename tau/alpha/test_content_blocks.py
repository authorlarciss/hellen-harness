"""tau/alpha: multimodal ContentBlocks и ChatRequest compatibility."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId
from hellen_storage.psi.contracts.alpha import BlobRef

from hellen_harness.psi.contracts.alpha import (
    BlobRefBlock,
    ChatRequest,
    Session,
    SessionId,
    TextBlock,
    ToolCall,
    ToolCallBlock,
    ToolResult,
    ToolResultBlock,
    Turn,
    TurnAuthor,
    TurnId,
    block_from_data,
    block_to_data,
    blocks_from_data,
    blocks_from_prompt,
    blocks_from_tool_results,
    blocks_to_data,
    build_blocks,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
SHA = hashlib.sha256(b"image").hexdigest()


def _request(**kwargs: object) -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text="hello",
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, **kwargs)  # type: ignore[arg-type]


def test_block_roundtrip_and_no_base64() -> None:
    ref = BlobRef(sha256=SHA, media_type="image/png", size=123)
    call = ToolCall(id="c1", name="echo", arguments={"text": "hi"})
    result = ToolResult(call_id="c1", name="echo", ok=True, output={"text": "hi"})
    blocks = (
        TextBlock("look"),
        BlobRefBlock(blob_ref=ref),
        BlobRefBlock(sha256=SHA, media_type="image/png", size=123),
        ToolCallBlock(tool_call=call),
        ToolResultBlock(tool_result=result),
    )
    data = blocks_to_data(blocks)
    assert all("data" not in item and "base64" not in item for item in data)
    assert data[1] == {
        "type": "blob_ref",
        "sha256": SHA,
        "media_type": "image/png",
        "size": 123,
    }
    assert blocks_from_data(data) == blocks
    assert block_from_data(block_to_data(blocks[1])) == blocks[1]

    blob = blocks[1]
    assert isinstance(blob, BlobRefBlock)
    assert blob.sha256 == SHA
    assert blob.media_type == "image/png"
    assert blob.size == 123
    assert blob.uri == f"blob://{SHA}"
    assert blobs_equal(blob, blocks[2])


def blobs_equal(left: BlobRefBlock, right: BlobRefBlock) -> bool:
    return (
        left.sha256 == right.sha256
        and left.media_type == right.media_type
        and left.size == right.size
    )


def test_block_validation() -> None:
    with pytest.raises(ValueError):
        TextBlock("")
    with pytest.raises(ValueError):
        BlobRefBlock(sha256="bad", media_type="image/png", size=1)
    with pytest.raises(ValueError):
        BlobRefBlock(sha256=SHA, media_type="bad", size=1)
    with pytest.raises(ValueError):
        BlobRefBlock()
    with pytest.raises(ValueError):
        block_from_data(
            {
                "type": "blob_ref",
                "sha256": SHA,
                "media_type": "image/png",
                "size": 1,
                "data": "...",
            }
        )
    with pytest.raises(ValueError):
        block_from_data({"type": "unknown"})
    with pytest.raises(ValueError):
        block_from_data({"type": "tool_call", "tool_call": "bad"})
    with pytest.raises(ValueError):
        block_from_data({"type": "tool_result"})


def test_helpers_from_prompt_and_tool_results() -> None:
    assert blocks_from_prompt("") == ()
    assert blocks_from_prompt("hello") == (TextBlock("hello"),)
    result = ToolResult(call_id="c1", name="echo", ok=True, output="ok")
    blocks = build_blocks("hello", tool_results=(result,))
    assert blocks == (TextBlock("hello"), ToolResultBlock(tool_result=result))
    assert blocks_from_tool_results((result,)) == (ToolResultBlock(tool_result=result),)
    assert blocks[1].result == result


def test_chat_request_prompt_backward_compat_and_blocks() -> None:
    legacy = _request(prompt="legacy prompt")
    assert legacy.prompt == "legacy prompt"
    assert legacy.blocks == (TextBlock("legacy prompt"),)
    assert legacy.content == legacy.blocks

    from_blocks = _request(blocks=(TextBlock("from blocks"),))
    assert from_blocks.prompt == "from blocks"
    assert from_blocks.content == (TextBlock("from blocks"),)

    from_content = _request(content=(TextBlock("from content"),))
    assert from_content.blocks == (TextBlock("from content"),)

    both = _request(prompt="p", blocks=(TextBlock("p"),))
    assert both.prompt == "p"
    assert both.content == both.blocks

    with pytest.raises(ValueError):
        _request(content=(TextBlock("a"),), blocks=(TextBlock("b"),))
    with pytest.raises(ValueError):
        _request(blocks=(object(),))
