"""tau/delta: HttpResponder — OpenAI-совместимый endpoint."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.delta._internal.http import HttpResponder
from hellen_harness.psi.bootstrap import build_runtime
from hellen_harness.psi.contracts.alpha import ResponderError, RoleSpec


class FakeModel(BaseHTTPRequestHandler):
    calls: list[dict[str, Any]] = []
    mode = "ok"

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        FakeModel.calls.append({"body": body, "auth": self.headers.get("Authorization")})
        if body.get("stream"):
            payload = (
                b'data: {"choices":[{"delta":{"content":"he"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"llo"}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.mode == "fail":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"boom")
            return
        if self.mode == "bad":
            payload = b"not json"
        else:
            payload = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "http:" + body["messages"][0]["content"].splitlines()[0]
                            }
                        }
                    ],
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


def start(server: ThreadingHTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


@pytest.fixture()
def model() -> Any:
    FakeModel.calls = []
    FakeModel.mode = "ok"
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    thread = start(server)
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


async def test_http_responder_sends_prompt_and_auth(model: str, tmp_path: Path) -> None:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=HttpResponder(model, "test-model", api_key="secret"),
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="test-model", persona="dev"))
    session = await runtime.create_session("role-dev", cwd="/work")
    result = await runtime.send(session.id, "hello")
    assert result.agent_turn.text == "http:HELLEN CONTEXT v1"
    assert result.usage is not None
    assert result.usage.total_tokens == 5
    call = FakeModel.calls[-1]
    assert call["auth"] == "Bearer secret"
    assert call["body"]["model"] == "test-model"
    assert "developer" not in call["body"]["messages"][0]["content"]
    assert "current user:\nhello" in call["body"]["messages"][0]["content"]


async def test_http_responder_streams_deltas(model: str, tmp_path: Path) -> None:
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=HttpResponder(model, "test-model"),
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="test-model"))
    session = await runtime.create_session("role-dev", cwd="/work")
    events = [event async for event in runtime.stream(session.id, "hello")]
    text = "".join(event.text or "" for event in events if event.text is not None)
    assert text == "hello"
    assert FakeModel.calls[-1]["body"]["stream"] is True


async def test_http_responder_failure(model: str, tmp_path: Path) -> None:
    FakeModel.mode = "fail"
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=HttpResponder(model, "test-model"),
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="test-model"))
    session = await runtime.create_session("role-dev", cwd="/work")
    with pytest.raises(ResponderError):
        await runtime.send(session.id, "hello")


async def test_http_responder_bad_json(model: str, tmp_path: Path) -> None:
    FakeModel.mode = "bad"
    runtime = await build_runtime(
        tmp_path / "ledger",
        tmp_path / "model",
        responder=HttpResponder(model, "test-model"),
    )
    await runtime.put_role(RoleSpec(id="role-dev", model="test-model"))
    session = await runtime.create_session("role-dev", cwd="/work")
    with pytest.raises(ResponderError):
        await runtime.send(session.id, "hello")
