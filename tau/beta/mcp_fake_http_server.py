"""Fake MCP Streamable HTTP/SSE server on stdlib only."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast
from urllib.parse import urlsplit


@dataclass
class FakeMcpHttpState:
    server_id: str = "fake-http"
    tools: list[dict[str, Any]] = field(default_factory=list)
    resources: list[dict[str, Any]] = field(default_factory=list)
    resource_templates: list[dict[str, Any]] = field(default_factory=list)
    prompts: list[dict[str, Any]] = field(default_factory=list)
    instructions: str | None = "HTTP server instructions"
    server_info: dict[str, Any] = field(
        default_factory=lambda: {"name": "fake-http", "version": "1.0"}
    )
    sse: bool = False
    session_id: str = "sess-http-1"
    require_session: bool = False
    slow_delay_s: float = 0.5
    requests: list[dict[str, Any]] = field(default_factory=list)
    cancelled: list[dict[str, Any]] = field(default_factory=list)
    deleted_sessions: list[str] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _public_descriptor(item: dict[str, Any]) -> dict[str, Any]:
    hidden = {"text", "blob", "contents", "slow", "callMode", "error"}
    return {key: value for key, value in item.items() if key not in hidden}


class _FakeHandler(BaseHTTPRequestHandler):
    server_version = "FakeMcpHttp/1.0"
    protocol_version = "HTTP/1.1"

    @property
    def state(self) -> FakeMcpHttpState:
        return cast(FakeMcpHttpState, self.server.state)  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return

    def _record(self, method: str, body: Any = None) -> None:
        with self.state.lock:
            self.state.requests.append(
                {
                    "method": method,
                    "path": self.path,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "body": body,
                }
            )

    def _send_json(
        self,
        payload: Any,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return

    def _send_empty(self, status: int = 202) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()
        self.wfile.flush()

    def _send_sse(
        self,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()

        def chunk(text: str) -> None:
            data = text.encode("utf-8")
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

        chunk(": keepalive\n\n")
        chunk(
            'event: message\ndata: {"jsonrpc":"2.0",'
            '"method":"notifications/progress","params":{"done":0}}\n\n'
        )
        chunk("event: message\ndata: " + json.dumps(payload, separators=(",", ":")) + "\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _respond(
        self,
        payload: dict[str, Any],
        *,
        sse: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        if sse or self.state.sse:
            self._send_sse(payload, headers=headers)
        else:
            self._send_json(payload, headers=headers)

    def do_DELETE(self) -> None:
        self._record("DELETE")
        session_id = self.headers.get("Mcp-Session-Id")
        if session_id:
            with self.state.lock:
                self.state.deleted_sessions.append(session_id)
        self._send_empty(204)

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b""
        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body else None
        except json.JSONDecodeError:
            body = None
        self._record("POST", body)
        if path == "/redirect":
            self.send_response(307)
            self.send_header("Location", "/mcp")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path == "/redirect-loop":
            self.send_response(302)
            self.send_header("Location", "/redirect-loop")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path == "/error":
            body_text = (
                "boom "
                + str(self.headers.get("Authorization", ""))
                + " "
                + str(self.headers.get("X-Secret", ""))
            ).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body_text)))
            self.end_headers()
            self.wfile.write(body_text)
            return
        if path != "/mcp":
            self._send_json({"error": "not found"}, status=404)
            return
        if not isinstance(body, dict):
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "parse error"},
                },
                status=400,
            )
            return
        method = body.get("method")
        request_id = body.get("id")
        if (
            self.state.require_session
            and method != "initialize"
            and self.headers.get("Mcp-Session-Id") != self.state.session_id
        ):
            self._send_json({"error": "missing session"}, status=400)
            return
        if method == "initialize":
            capabilities: dict[str, Any] = {"tools": {}}
            if self.state.resources or self.state.resource_templates:
                resources_cap: dict[str, Any] = {}
                if self.state.resource_templates:
                    resources_cap["templates"] = True
                capabilities["resources"] = resources_cap
            if self.state.prompts:
                capabilities["prompts"] = {}
            self._respond(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": capabilities,
                        "serverInfo": self.state.server_info,
                        "instructions": self.state.instructions,
                    },
                },
                headers={"Mcp-Session-Id": self.state.session_id},
            )
            return
        if method == "notifications/initialized":
            self._send_empty(202)
            return
        if method == "notifications/cancelled":
            params = body.get("params") or {}
            with self.state.lock:
                self.state.cancelled.append(dict(params) if isinstance(params, dict) else {})
            self._send_empty(202)
            return
        if method == "tools/list":
            self._respond(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"tools": self.state.tools},
                }
            )
            return
        if method == "tools/call":
            params = body.get("params") or {}
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            descriptor = next(
                (item for item in self.state.tools if item.get("name") == tool_name),
                {},
            )
            mode = str(descriptor.get("callMode", "echo"))
            if mode == "slow":
                time.sleep(self.state.slow_delay_s)
                self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": "late"}],
                            "isError": False,
                        },
                    }
                )
                return
            if mode == "rpc_error":
                self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32000,
                            "message": "http rpc boom",
                            "data": {"x": 1},
                        },
                    }
                )
                return
            if mode == "is_error":
                self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": "tool failed"}],
                            "isError": True,
                        },
                    }
                )
                return
            if mode == "json":
                self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": '{"ok":true}'}],
                            "structuredContent": {
                                "ok": True,
                                "echo": arguments,
                            },
                            "isError": False,
                        },
                    }
                )
                return
            text = str(arguments.get("text", tool_name))
            self._respond(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "content": [{"type": "text", "text": f"echo: {text}"}],
                        "isError": False,
                    },
                },
                sse=mode == "sse",
            )
            return
        if method == "resources/list":
            self._respond(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "resources": [_public_descriptor(item) for item in self.state.resources]
                    },
                }
            )
            return
        if method == "resources/templates/list":
            if not self.state.resource_templates:
                self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32601,
                            "message": "resources/templates/list not supported",
                        },
                    }
                )
                return
            self._respond(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "resourceTemplates": [
                            _public_descriptor(item) for item in self.state.resource_templates
                        ]
                    },
                }
            )
            return
        if method == "resources/read":
            params = body.get("params") or {}
            uri = params.get("uri")
            item = next(
                (
                    entry
                    for entry in self.state.resources
                    if str(entry.get("uri")) == str(uri)
                    or (
                        entry.get("uriTemplate")
                        and str(uri).startswith(str(entry.get("uriTemplate")).split("{")[0])
                    )
                ),
                None,
            )
            if item is None:
                self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32002,
                            "message": f"resource not found: {uri}",
                        },
                    }
                )
                return
            mode = str(item.get("callMode", "echo"))
            if mode == "slow" or item.get("slow"):
                time.sleep(self.state.slow_delay_s)
            if mode == "rpc_error" or item.get("error"):
                self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32000,
                            "message": "resource rpc boom",
                        },
                    }
                )
                return
            if isinstance(item.get("contents"), list):
                contents = [dict(entry) for entry in item["contents"]]
            else:
                entry = {"uri": str(item.get("uri", ""))}
                if item.get("mimeType"):
                    entry["mimeType"] = item["mimeType"]
                if item.get("text") is not None:
                    entry["text"] = str(item["text"])
                if item.get("blob") is not None:
                    entry["blob"] = str(item["blob"])
                contents = [entry]
            self._respond(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"contents": contents},
                }
            )
            return
        if method == "prompts/list":
            self._respond(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "prompts": [
                            {
                                key: value
                                for key, value in item.items()
                                if key not in {"messages", "text", "slow", "callMode", "error"}
                            }
                            for item in self.state.prompts
                        ]
                    },
                }
            )
            return
        if method == "prompts/get":
            params = body.get("params") or {}
            prompt_name = params.get("name")
            arguments = params.get("arguments")
            item = next(
                (
                    entry
                    for entry in self.state.prompts
                    if str(entry.get("name")) == str(prompt_name)
                ),
                None,
            )
            if item is None:
                self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32002,
                            "message": f"prompt not found: {prompt_name}",
                        },
                    }
                )
                return
            mode = str(item.get("callMode", "echo"))
            if mode == "slow" or item.get("slow"):
                time.sleep(self.state.slow_delay_s)
            if mode == "rpc_error" or item.get("error"):
                self._respond(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32000,
                            "message": "prompt rpc boom",
                        },
                    }
                )
                return
            result: dict[str, Any] = {}
            if item.get("description") is not None:
                result["description"] = item["description"]
            if isinstance(item.get("messages"), list):
                result["messages"] = [dict(entry) for entry in item["messages"]]
            else:
                prompt_text_raw = item.get("text")
                prompt_text = (
                    prompt_text_raw
                    if isinstance(prompt_text_raw, str)
                    else f"prompt: {item.get('name')}"
                )
                if isinstance(arguments, dict) and arguments:
                    prompt_text = f"{prompt_text} {json.dumps(arguments, sort_keys=True)}"
                result["messages"] = [
                    {
                        "role": "user",
                        "content": {"type": "text", "text": prompt_text},
                    }
                ]
            self._respond(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": result,
                }
            )
            return
        self._respond(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"unknown method {method}"},
            }
        )


class FakeMcpHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        *,
        state: FakeMcpHttpState | None = None,
    ) -> None:
        super().__init__(("127.0.0.1", 0), _FakeHandler)
        self.state = state or FakeMcpHttpState()
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        host = str(self.server_address[0])
        port = int(self.server_address[1])
        return f"http://{host}:{port}"

    @property
    def url(self) -> str:
        return f"{self.base_url}/mcp"

    def start(self) -> FakeMcpHttpServer:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def start_fake_http_server(
    *,
    tools: list[dict[str, Any]] | None = None,
    resources: list[dict[str, Any]] | None = None,
    resource_templates: list[dict[str, Any]] | None = None,
    prompts: list[dict[str, Any]] | None = None,
    instructions: str | None = "HTTP server instructions",
    server_info: dict[str, Any] | None = None,
    sse: bool = False,
    require_session: bool = False,
    slow_delay_s: float = 0.5,
) -> FakeMcpHttpServer:
    state = FakeMcpHttpState(
        tools=list(tools or []),
        resources=list(resources or []),
        resource_templates=list(resource_templates or []),
        prompts=list(prompts or []),
        instructions=instructions,
        server_info=server_info or {"name": "fake-http", "version": "1.0"},
        sse=sse,
        require_session=require_session,
        slow_delay_s=slow_delay_s,
    )
    return FakeMcpHttpServer(state=state).start()


__all__ = [
    "FakeMcpHttpServer",
    "FakeMcpHttpState",
    "start_fake_http_server",
]
