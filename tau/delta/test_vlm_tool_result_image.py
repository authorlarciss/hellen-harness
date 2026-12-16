"""tau/delta: VLM sees image.edit result as vision block on next call."""

from __future__ import annotations

import base64
import json
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId
from hellen_storage.psi.contracts.alpha import BlobRef
from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_harness.beta.public.builtin_tools import ImageEditTool
from hellen_harness.delta.public import HttpModelProvider
from hellen_harness.psi.contracts.alpha import (
    BlobRefBlock,
    ChatRequest,
    ModelManifest,
    ResponderReply,
    Session,
    SessionId,
    TextBlock,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolRisk,
    ToolSpec,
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
    async def edit(
        self,
        init_bytes: bytes,
        media_type: str,
        prompt: str,
        params: Any,
    ) -> tuple[bytes, str]:
        return init_bytes + b"|" + prompt.encode(), "image/png"


class FakeVLM(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []
    turn = 0
    stream_mode = False
    init_sha = ""

    def _send_json(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_sse(self, frames: list[str]) -> None:
        body = "".join(f"data: {frame}\n\n" for frame in frames).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        FakeVLM.calls.append({"body": body})
        FakeVLM.turn += 1
        if FakeVLM.turn == 1:
            args = json.dumps(
                {
                    "init": f"blob://{FakeVLM.init_sha}",
                    "prompt": "make blue",
                }
            )
            if body.get("stream"):
                self._send_sse(
                    [
                        json.dumps(
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "id": "call_img",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "image_edit",
                                                        "arguments": args,
                                                    },
                                                }
                                            ]
                                        }
                                    }
                                ]
                            }
                        ),
                        "[DONE]",
                    ]
                )
            else:
                self._send_json(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_img",
                                            "type": "function",
                                            "function": {
                                                "name": "image_edit",
                                                "arguments": args,
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                )
            return
        if body.get("stream"):
            self._send_sse(
                [
                    json.dumps({"choices": [{"delta": {"content": "final "}}]}),
                    json.dumps({"choices": [{"delta": {"content": "vlm"}}]}),
                    "[DONE]",
                ]
            )
        else:
            self._send_json({"choices": [{"message": {"content": "final vlm"}}]})

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def vlm_url() -> Any:
    FakeVLM.calls = []
    FakeVLM.turn = 0
    FakeVLM.stream_mode = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeVLM)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request(prompt: str = "edit image") -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text=prompt,
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(session=session, user_turn=turn, role=role, prompt=prompt)


async def _setup(vlm_url: str) -> tuple[MemoryBlobStore, BlobRef, ToolLoop, ToolContext]:
    store = MemoryBlobStore()
    init_ref = await store.put(b"init-image", "image/png")
    FakeVLM.init_sha = init_ref.sha256
    tool = ImageEditTool(store, FakeImageBackend())
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate(),
    )
    provider = HttpModelProvider(vlm_url, "vlm-model", blob_store=store, timeout=5)
    loop = ToolLoop(provider, dispatcher)
    return store, init_ref, loop, ToolContext(scopes=frozenset({"image.edit"}))


def _assert_second_request_image(
    body: dict[str, Any],
    output_sha: str,
    expected_bytes: bytes,
) -> None:
    content = body["messages"][0]["content"]
    assert isinstance(content, list)
    assert any(part.get("type") == "text" for part in content)
    images = [part for part in content if part.get("type") == "image_url"]
    assert len(images) == 1
    expected = f"data:image/png;base64,{base64.b64encode(expected_bytes).decode('ascii')}"
    assert images[0]["image_url"]["url"] == expected
    assert output_sha != FakeVLM.init_sha


async def test_vlm_tool_result_image_sync(vlm_url: str) -> None:
    store, _, loop, context = await _setup(vlm_url)
    result = await loop.run(_request(), context)
    assert result.text == "final vlm"
    assert len(result.steps) == 1
    output = result.steps[0].tool_result.output
    assert isinstance(output, dict)
    expected_bytes = b"init-image|make blue"
    assert await store.get(output["sha256"]) == expected_bytes
    assert len(FakeVLM.calls) == 2
    _assert_second_request_image(
        FakeVLM.calls[1]["body"],
        output["sha256"],
        expected_bytes,
    )
    # Tool loop's second request also kept the original text block.
    blocks = FakeVLM.calls[1]["body"]["messages"][0]["content"]
    assert blocks[0] == {"type": "text", "text": "edit image"}


async def test_vlm_tool_result_image_stream(vlm_url: str) -> None:
    store, _, loop, context = await _setup(vlm_url)
    result = await loop.run_stream(_request(), context)
    assert result.text == "final vlm"
    output = result.steps[0].tool_result.output
    assert isinstance(output, dict)
    expected_bytes = b"init-image|make blue"
    assert await store.get(output["sha256"]) == expected_bytes
    _assert_second_request_image(
        FakeVLM.calls[1]["body"],
        output["sha256"],
        expected_bytes,
    )


class CaptureProvider:
    manifest = ModelManifest(
        provider_id="capture",
        model="capture-1",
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

    def stream(self, request: ChatRequest) -> Any:
        async def gen() -> Any:
            yield await self.complete(request)

        return gen()

    def count_tokens(self, text: str) -> int | None:
        return None


class BlobOutputTool:
    def __init__(self, outputs: list[ToolResult]) -> None:
        self.outputs = list(outputs)
        self.manifest = ToolSpec(
            name="blob_output",
            description="Returns a blob output",
            risk=ToolRisk.READ,
        )

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        return self.outputs.pop(0)


async def test_tool_loop_dedups_and_skips_invalid_image_outputs() -> None:
    ref = BlobRef(
        sha256="b" * 64,
        media_type="image/png",
        size=10,
    )
    valid = ToolResult(
        ok=True,
        output={
            "blob_ref": {
                "sha256": ref.sha256,
                "media_type": ref.media_type,
                "size": ref.size,
            },
            "uri": f"blob://{ref.sha256}",
        },
    )
    invalid = ToolResult(
        ok=True,
        output={"sha256": "bad", "media_type": "image/png", "size": 1},
    )
    non_image = ToolResult(
        ok=True,
        output={"sha256": "c" * 64, "media_type": "text/plain", "size": 1},
    )
    provider = CaptureProvider(
        [
            ResponderReply(
                tool_calls=(
                    ToolCall(id="c1", name="blob_output", arguments={}),
                    ToolCall(id="c2", name="blob_output", arguments={}),
                    ToolCall(id="c3", name="blob_output", arguments={}),
                    ToolCall(id="c4", name="blob_output", arguments={}),
                )
            ),
            ResponderReply(text="done"),
        ]
    )
    tool = BlobOutputTool([valid, valid, invalid, non_image])
    loop = ToolLoop(provider, ToolDispatcher(ToolRegistry(builtins=[tool])))
    result = await loop.run(_request("plain"))
    assert result.text == "done"
    blocks = provider.requests[1].blocks
    image_blocks = [block for block in blocks if isinstance(block, BlobRefBlock)]
    assert image_blocks == [BlobRefBlock(blob_ref=ref)]
    assert blocks[0] == TextBlock("plain")
