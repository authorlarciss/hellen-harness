"""tau/delta: production HttpModelProvider over OpenAI-compatible HTTP."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor, Kind, Provenance
from hellen_axis.psi.contracts.alpha import Entity, EntityId

from hellen_harness.delta.public import AgentResolver, HttpModelProvider
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    IModelProvider,
    ResponderError,
    Session,
    SessionId,
    Turn,
    TurnAuthor,
    TurnId,
)
from hellen_harness.psi.contracts.beta import ModelRegistry

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class FakeModel(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []
    mode = "ok"

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        FakeModel.calls.append({"body": body, "auth": self.headers.get("Authorization")})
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
        if body.get("stream"):
            payload = (
                b'data: {"choices":[{"delta":{"content":"he"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
                b'data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":2,'
                b'"completion_tokens":3,"total_tokens":5}}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        payload = json.dumps(
            {
                "choices": [{"message": {"content": "http: hello"}}],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                },
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def url() -> Any:
    FakeModel.calls = []
    FakeModel.mode = "ok"
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _request(text: str = "hello") -> ChatRequest:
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
    return ChatRequest(session=session, user_turn=turn, role=role, prompt=f"user: {text}")


def test_http_model_provider_manifest_and_secret_repr(url: str) -> None:
    provider = HttpModelProvider(url, "test-model", api_key="super-secret", timeout=5)
    manifest = provider.manifest
    assert isinstance(provider, IModelProvider)
    assert manifest.provider_id == "http"
    assert manifest.model == "test-model"
    assert manifest.capabilities == ("chat", "stream", "usage")
    assert manifest.context_window == 8192
    assert manifest.max_output == 1024
    assert manifest.tools is False
    assert manifest.vision is False
    assert manifest.usage is True
    assert manifest.tokenizer == "heuristic"
    assert "super-secret" not in repr(provider)
    assert "super-secret" not in repr(manifest)
    assert "api_key" not in repr(provider)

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
    )
    assert resolved.manifest.provider_id == "custom"
    assert resolved.manifest.context_window == 4096
    assert resolved.manifest.max_output == 512
    assert resolved.manifest.tokenizer is None
