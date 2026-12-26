"""tau/delta: production HttpModelProvider over OpenAI-compatible HTTP."""

from __future__ import annotations

import base64
import json
import re
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId
from hellen_storage.psi.contracts.alpha import BlobRef
from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_harness.beta.public.builtin_tools import WorkspaceTool
from hellen_harness.delta.public import AgentResolver, HttpModelProvider
from hellen_harness.psi.contracts.alpha import (
    BlobRefBlock,
    ChatRequest,
    DescriptionSource,
    EchoTool,
    IModelProvider,
    ResponderError,
    Session,
    SessionId,
    TextBlock,
    ToolCall,
    ToolContext,
    ToolResult,
    ToolSpec,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import (
    ModelRegistry,
    ToolDispatcher,
    ToolLoop,
    ToolRegistry,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _usage() -> dict[str, int]:
    return {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


class FakeModel(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []
    mode = "ok"
    turn = 0
    tool_name = "echo"
    tool_arguments = '{"text":"hi"}'

    def _send_json(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_sse(self, frames: list[str]) -> None:
        payload = "".join(f"data: {frame}\n\n" for frame in frames).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        FakeModel.calls.append({"body": body, "auth": self.headers.get("Authorization")})
        FakeModel.turn += 1
        stream = bool(body.get("stream"))
        if self.mode == "fail":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"boom")
            return
        if self.mode == "bad":
            payload = b"not json"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.mode in {"tool", "tool_second", "tool_stream", "loop", "loop_stream"}:
            first = self.mode.startswith("tool") or FakeModel.turn == 1
            if first and stream:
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
                                                    "id": "call_1",
                                                    "type": "function",
                                                    "function": {
                                                        "name": FakeModel.tool_name,
                                                        "arguments": FakeModel.tool_arguments[
                                                            : len(FakeModel.tool_arguments) // 2
                                                        ],
                                                    },
                                                }
                                            ]
                                        }
                                    }
                                ]
                            }
                        ),
                        json.dumps(
                            {
                                "choices": [
                                    {
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": 0,
                                                    "function": {
                                                        "arguments": FakeModel.tool_arguments[
                                                            len(FakeModel.tool_arguments) // 2 :
                                                        ]
                                                    },
                                                }
                                            ]
                                        }
                                    }
                                ]
                            }
                        ),
                        json.dumps({"choices": [{"delta": {}}], "usage": _usage()}),
                        "[DONE]",
                    ]
                )
                return
            if first:
                self._send_json(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": (
                                                    FakeModel.tool_name
                                                    if self.mode != "tool_second"
                                                    else body["tools"][-1]["function"]["name"]
                                                ),
                                                "arguments": FakeModel.tool_arguments,
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": _usage(),
                    }
                )
                return
            tool_messages = [
                item.get("content", "")
                for item in body.get("messages", [])
                if isinstance(item, dict) and item.get("role") == "tool"
            ]
            final = "final:" + "|".join(str(item) for item in tool_messages)
            if stream:
                self._send_sse(
                    [
                        json.dumps({"choices": [{"delta": {"content": "final: "}}]}),
                        json.dumps({"choices": [{"delta": {"content": "done"}}]}),
                        json.dumps({"choices": [{"delta": {}}], "usage": _usage()}),
                        "[DONE]",
                    ]
                )
            else:
                self._send_json(
                    {
                        "choices": [{"message": {"content": final}}],
                        "usage": _usage(),
                    }
                )
            return
        if stream:
            self._send_sse(
                [
                    json.dumps({"choices": [{"delta": {"content": "he"}}]}),
                    json.dumps({"choices": [{"delta": {"content": "llo"}}]}),
                    json.dumps({"choices": [{"delta": {}}], "usage": _usage()}),
                    "[DONE]",
                ]
            )
            return
        self._send_json(
            {
                "choices": [{"message": {"content": "http: hello"}}],
                "usage": _usage(),
            }
        )

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def url() -> Any:
    FakeModel.calls = []
    FakeModel.mode = "ok"
    FakeModel.turn = 0
    FakeModel.tool_name = "echo"
    FakeModel.tool_arguments = '{"text":"hi"}'
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request(
    text: str = "hello",
    *,
    tools: tuple[Any, ...] = (),
    tool_calls: tuple[ToolCall, ...] = (),
    tool_results: tuple[Any, ...] = (),
    blocks: tuple[Any, ...] = (),
) -> ChatRequest:
    session = Session(id=SessionId("s1"), role="role-dev", cwd="/work", created_at=NOW)
    turn = Turn(
        id=TurnId("t1"),
        session_id=session.id,
        author=TurnAuthor.USER,
        text=text,
        created_at=NOW,
    )
    role = Entity(
        id=EntityId("role-dev"),
        kind=Kind("role"),
        provenance=Provenance(actor=Actor.USER, source="test", at=NOW),
    )
    return ChatRequest(
        session=session,
        user_turn=turn,
        role=role,
        prompt=f"user: {text}",
        tools=tools,
        tool_calls=tool_calls,
        tool_results=tool_results,
        blocks=blocks,
    )


def test_http_model_provider_manifest_and_secret_repr(url: str) -> None:
    provider = HttpModelProvider(url, "test-model", api_key="super-secret", timeout=5)
    manifest = provider.manifest
    assert isinstance(provider, IModelProvider)
    assert manifest.provider_id == "http"
    assert manifest.model == "test-model"
    assert manifest.capabilities == ("chat", "stream", "usage")
    assert manifest.context_window == 8192
    assert manifest.max_output == 1024
    assert manifest.tools is True
    assert manifest.vision is False
    assert manifest.usage is True
    assert manifest.tokenizer == "heuristic"
    assert "super-secret" not in repr(provider)
    assert "super-secret" not in repr(manifest)
    assert "api_key" not in repr(provider)
    assert HttpModelProvider(url, "test-model", tools=False).manifest.tools is False

    registry = ModelRegistry(builtins=[provider])
    assert registry.get("http", "test-model").provider is provider
    assert registry.models[0].key == "http/test-model"


async def test_http_model_provider_complete_stream_usage(url: str) -> None:
    provider = AgentResolver().make_http_model_provider(
        url,
        "test-model",
        api_key="super-secret",
        timeout=5,
    )
    reply = await provider.complete(_request())
    assert reply.text == "http: hello"
    assert reply.usage is not None
    assert reply.usage.total_tokens == 5
    assert FakeModel.calls[-1]["auth"] == "Bearer super-secret"
    assert FakeModel.calls[-1]["body"]["model"] == "test-model"

    chunks = [chunk async for chunk in provider.stream(_request())]
    assert "".join(chunk.text for chunk in chunks) == "hello"
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.total_tokens == 5
    assert FakeModel.calls[-1]["body"]["stream"] is True


async def test_http_model_provider_errors(url: str) -> None:
    provider = HttpModelProvider(url, "test-model", timeout=5)
    FakeModel.mode = "fail"
    with pytest.raises(ResponderError):
        await provider.complete(_request())
    with pytest.raises(ResponderError):
        _ = [chunk async for chunk in provider.stream(_request())]

    FakeModel.mode = "bad"
    with pytest.raises(ResponderError):
        await provider.complete(_request())


def test_http_model_provider_count_tokens_and_resolver(url: str) -> None:
    provider = HttpModelProvider(url, "test-model")
    assert provider.count_tokens("") == 0
    tokens = provider.count_tokens("hello world")
    assert tokens is not None and tokens > 0
    no_tokenizer = HttpModelProvider(url, "test-model", tokenizer=None)
    assert no_tokenizer.count_tokens("hello") is None
    resolved = AgentResolver().resolve_http_model_provider(
        url,
        "other-model",
        provider_id="custom",
        context_window=4096,
        max_output=512,
        tokenizer=None,
        tools=False,
    )
    assert resolved.manifest.provider_id == "custom"
    assert resolved.manifest.context_window == 4096
    assert resolved.manifest.max_output == 512
    assert resolved.manifest.tokenizer is None
    assert resolved.manifest.tools is False


async def test_http_model_provider_sends_tools_and_parses_tool_call(url: str) -> None:
    provider = HttpModelProvider(url, "test-model", timeout=5)
    spec = EchoTool().manifest.specs[0]
    FakeModel.mode = "tool"
    reply = await provider.complete(_request(tools=(spec,)))
    assert reply.text == ""
    assert len(reply.tool_calls) == 1
    assert reply.tool_calls[0] == ToolCall(
        id="call_1",
        name="echo",
        arguments={"text": "hi"},
    )
    body = FakeModel.calls[-1]["body"]
    assert body["tools"][0]["type"] == "function"
    assert body["tools"][0]["function"]["name"] == "echo"
    assert body["tools"][0]["function"]["parameters"] == spec.input_schema


async def test_http_model_provider_stream_parses_tool_calls(url: str) -> None:
    provider = HttpModelProvider(url, "test-model", timeout=5)
    FakeModel.mode = "tool_stream"
    spec = EchoTool().manifest.specs[0]
    chunks = [chunk async for chunk in provider.stream(_request(tools=(spec,)))]
    calls = [call for chunk in chunks for call in chunk.tool_calls]
    assert calls == [ToolCall(id="call_1", name="echo", arguments={"text": "hi"})]
    assert chunks[-1].usage is not None and chunks[-1].usage.total_tokens == 5


async def test_http_model_provider_tool_loop_with_echo_tool(url: str) -> None:
    provider = HttpModelProvider(url, "test-model", timeout=5)
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
    )
    FakeModel.mode = "loop"
    result = await loop.run(_request())
    assert result.text.startswith("final:")
    assert len(result.steps) == 1
    assert result.steps[0].tool_call.name == "echo"
    assert result.steps[0].tool_result.output == "echo: hi"
    first = FakeModel.calls[0]["body"]
    assert first["tools"][0]["function"]["name"] == "echo"
    second = FakeModel.calls[1]["body"]
    roles = [item["role"] for item in second["messages"]]
    assert roles[-2:] == ["assistant", "tool"]
    assert "echo: hi" in second["messages"][-1]["content"]


async def test_http_model_provider_stream_tool_loop(url: str) -> None:
    provider = HttpModelProvider(url, "test-model", timeout=5)
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
    )
    FakeModel.mode = "loop_stream"
    result = await loop.run_stream(_request())
    assert result.text == "final: done"
    assert len(result.steps) == 1
    assert result.steps[0].tool_result.output == "echo: hi"


async def test_http_model_provider_alias_mapping_and_collision(url: str) -> None:
    provider = HttpModelProvider(url, "test-model", timeout=5)
    spec = ToolSpec(
        name="workspace.write",
        description="Write file",
        input_schema={"type": "object"},
    )
    FakeModel.mode = "tool"
    FakeModel.tool_name = "workspace_write"
    FakeModel.tool_arguments = '{"path":"a.txt","content":"x"}'
    reply = await provider.complete(_request(tools=(spec,)))
    assert reply.tool_calls[0].name == "workspace.write"
    body = FakeModel.calls[-1]["body"]
    assert body["tools"][0]["function"]["name"] == "workspace_write"

    # assistant tool_calls and tool result messages use alias/call id.
    FakeModel.mode = "ok"
    request = _request(
        tools=(spec,),
        tool_calls=(
            ToolCall(
                id="call_prev",
                name="workspace.write",
                arguments={"path": "prev.txt"},
            ),
        ),
        tool_results=(
            ToolResult(call_id="call_prev", name="workspace.write", ok=True, output="ok"),
        ),
    )
    await provider.complete(request)
    messages = FakeModel.calls[-1]["body"]["messages"]
    assert messages[1]["tool_calls"][0]["function"]["name"] == "workspace_write"
    assert messages[2]["role"] == "tool"
    assert messages[2]["tool_call_id"] == "call_prev"

    # Collision-safe: a.b and a_b map to distinct valid aliases.
    first = ToolSpec(name="a.b", description="dotted", input_schema={"type": "object"})
    second = ToolSpec(name="a_b", description="plain", input_schema={"type": "object"})
    await provider.complete(_request(tools=(first, second)))
    names = [item["function"]["name"] for item in FakeModel.calls[-1]["body"]["tools"]]
    assert len(set(names)) == 2
    assert names[0] == "a_b"
    assert all(re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names)
    FakeModel.mode = "tool_second"
    FakeModel.tool_arguments = '{"value":1}'
    collision_reply = await provider.complete(_request(tools=(first, second)))
    assert collision_reply.tool_calls[0].name == "a_b"


async def test_http_model_provider_alias_stream_and_workspace_tool_loop(
    url: str,
    tmp_path: Path,
) -> None:
    provider = HttpModelProvider(url, "test-model", timeout=5)
    spec = WorkspaceTool().manifest.specs[1]
    assert spec.name == "workspace.write"
    FakeModel.mode = "tool_stream"
    FakeModel.tool_name = "workspace_write"
    FakeModel.tool_arguments = '{"path":"stream.txt","content":"stream"}'
    chunks = [chunk async for chunk in provider.stream(_request(tools=(spec,)))]
    assert [call.name for chunk in chunks for call in chunk.tool_calls] == ["workspace.write"]

    root = tmp_path / "ws"
    root.mkdir()
    FakeModel.mode = "loop"
    FakeModel.turn = 0
    FakeModel.tool_name = "workspace_write"
    FakeModel.tool_arguments = '{"path":"ws.txt","content":"ws"}'
    loop = ToolLoop(
        provider,
        ToolDispatcher(
            ToolRegistry(builtins=[WorkspaceTool(root=root)]),
            approval_gate=AllowGate(),
        ),
    )
    result = await loop.run(
        _request(),
        ToolContext(scopes=frozenset({"workspace.write"})),
    )
    assert result.text.startswith("final:")
    assert result.steps[0].tool_call.name == "workspace.write"
    assert result.steps[0].tool_result.output["path"].endswith("ws.txt")
    assert (root / "ws.txt").read_text(encoding="utf-8") == "ws"
    first = FakeModel.calls[-2]["body"]
    second = FakeModel.calls[-1]["body"]
    tool_names = [item["function"]["name"] for item in first["tools"]]
    assert "workspace_write" in tool_names
    assert second["messages"][1]["tool_calls"][0]["function"]["name"] == "workspace_write"
    assert second["messages"][2]["tool_call_id"] == "call_1"


class CorruptBlobStore(MemoryBlobStore):
    async def get(self, sha256: str) -> bytes | None:
        return b"corrupt"


async def test_http_model_provider_vision_image_block(url: str) -> None:
    store = MemoryBlobStore()
    image = b"\x89PNG\r\n\x1a\nvision"
    ref = await store.put(image, "image/png")
    provider = HttpModelProvider(
        url,
        "test-model",
        api_key="secret",
        blob_store=store,
        timeout=5,
    )
    assert provider.manifest.vision is True
    assert "secret" not in repr(provider)
    assert "secret" not in repr(provider.manifest)
    request = _request(
        blocks=(
            TextBlock("look at this"),
            BlobRefBlock(blob_ref=ref),
        )
    )
    reply = await provider.complete(request)
    assert reply.text == "http: hello"
    content = FakeModel.calls[-1]["body"]["messages"][0]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "look at this"}
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{base64.b64encode(image).decode('ascii')}"},
    }

    chunks = [
        chunk async for chunk in provider.stream(_request(blocks=(BlobRefBlock(blob_ref=ref),)))
    ]
    assert "".join(chunk.text for chunk in chunks) == "hello"
    stream_content = FakeModel.calls[-1]["body"]["messages"][0]["content"]
    assert isinstance(stream_content, list)
    assert stream_content[0] == {"type": "text", "text": "user: hello"}
    assert stream_content[1]["type"] == "image_url"


async def test_http_model_provider_vision_errors(url: str) -> None:
    store = MemoryBlobStore()
    ref = await store.put(b"image", "image/png")
    provider = HttpModelProvider(url, "test-model", blob_store=store, timeout=5)
    missing_ref = BlobRef(sha256="0" * 64, media_type="image/png", size=5)
    with pytest.raises(ResponderError, match="not found"):
        await provider.complete(_request(blocks=(BlobRefBlock(blob_ref=missing_ref),)))

    no_store = HttpModelProvider(url, "test-model", timeout=5)
    with pytest.raises(ResponderError, match="requires blob_store"):
        await no_store.complete(_request(blocks=(BlobRefBlock(blob_ref=ref),)))

    mismatch = BlobRefBlock(
        sha256=ref.sha256,
        media_type="image/jpeg",
        size=ref.size,
    )
    with pytest.raises(ResponderError, match="integrity"):
        await provider.complete(_request(blocks=(mismatch,)))

    corrupt_store = CorruptBlobStore()
    corrupt_ref = await corrupt_store.put(b"good", "image/png")
    corrupt = HttpModelProvider(
        url,
        "test-model",
        blob_store=corrupt_store,
        timeout=5,
    )
    with pytest.raises(ResponderError, match="integrity"):
        await corrupt.complete(_request(blocks=(BlobRefBlock(blob_ref=corrupt_ref),)))


async def test_http_model_provider_vision_with_tools_and_vision_flag(url: str) -> None:
    store = MemoryBlobStore()
    ref = await store.put(b"image", "image/png")
    spec = EchoTool().manifest.specs[0]
    provider = HttpModelProvider(
        url,
        "test-model",
        blob_store=store,
        vision=True,
        timeout=5,
    )
    assert provider.manifest.vision is True
    reply = await provider.complete(
        _request(
            tools=(spec,),
            blocks=(TextBlock("look"), BlobRefBlock(blob_ref=ref)),
        )
    )
    assert reply.text == "http: hello"
    body = FakeModel.calls[-1]["body"]
    assert body["tools"][0]["function"]["name"] == spec.name
    assert isinstance(body["messages"][0]["content"], list)

    assert HttpModelProvider(url, "test-model").manifest.vision is False
    assert HttpModelProvider(url, "test-model", vision=True).manifest.vision is True


async def test_http_model_provider_extracts_tool_description(url: str) -> None:
    provider = HttpModelProvider(url, "test-model", timeout=5)
    FakeModel.mode = "tool"
    FakeModel.tool_name = "echo"
    FakeModel.tool_arguments = '{"text":"hi","description":"say hi"}'
    reply = await provider.complete(_request())
    call = reply.tool_calls[0]
    assert call.description == "say hi"
    assert call.arguments == {"text": "hi"}

    FakeModel.mode = "tool_stream"
    chunks = [chunk async for chunk in provider.stream(_request())]
    stream_calls = [call for chunk in chunks for call in chunk.tool_calls]
    assert stream_calls[0].description == "say hi"
    assert stream_calls[0].arguments == {"text": "hi"}

    FakeModel.mode = "loop"
    FakeModel.turn = 0
    FakeModel.tool_name = "echo"
    FakeModel.tool_arguments = '{"text":"hi","description":"loop why"}'
    loop = ToolLoop(
        provider,
        ToolDispatcher(ToolRegistry(builtins=[EchoTool()])),
    )
    result = await loop.run(_request())
    step = result.steps[0]
    assert step.tool_call.arguments == {"text": "hi"}
    assert step.tool_call.description == "loop why"
    assert step.description == "loop why"
    assert step.description_source is DescriptionSource.AGENT
    second = FakeModel.calls[-1]["body"]
    assistant = second["messages"][1]["tool_calls"][0]
    assert json.loads(assistant["function"]["arguments"]) == {"text": "hi"}
