"""tau/beta: optional MCP HTTP/2 transport tests (h2 optional dependency)."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import shutil
import ssl
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

import hellen_harness.beta.public.mcp as mcp_module
from hellen_harness.beta.public.mcp import (
    McpHttpClient,
    McpHttpError,
    McpServerConfig,
    McpTimeoutError,
    McpToolAdapter,
    McpUnavailableError,
)

sys.path.insert(0, str(Path(__file__).parent))
_fake_http = importlib.import_module("mcp_fake_http_server")
start_fake_http_server: Any = _fake_http.start_fake_http_server

try:
    import h2.config
    import h2.connection
    import h2.events
except Exception as error:  # pragma: no cover - optional dependency guard
    pytestmark = pytest.mark.skip(reason=f"h2 optional dependency unavailable: {error}")
    h2 = None  # type: ignore[assignment]


H2_AVAILABLE = h2 is not None


def _h2_available() -> bool:
    try:
        import h2.connection  # noqa: F401
    except Exception:
        return False
    return True


def _tool(name: str = "echo_tool") -> dict[str, Any]:
    return {
        "name": name,
        "description": "echo",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    }


class _H2TestServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.deleted: list[str | None] = []
        self.resets: list[tuple[int, int]] = []
        self.connections = 0
        self.active_connections = 0
        self.goaway_sent = False
        self.reset_sent = False
        self.redirect_to: str | None = None
        self.server: asyncio.AbstractServer | None = None
        self.port: int = 0
        self.url: str = ""

    async def start(
        self,
        *,
        tls: bool = False,
        cert: Path | None = None,
        key: Path | None = None,
    ) -> None:
        if not _h2_available():
            pytest.skip("h2 optional dependency unavailable")
        ssl_context: ssl.SSLContext | None = None
        if tls:
            if cert is None or key is None:
                raise AssertionError("TLS h2 server requires cert/key")
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_context.load_cert_chain(certfile=str(cert), keyfile=str(key))
            ssl_context.set_alpn_protocols(["h2", "http/1.1"])
        self.server = await asyncio.start_server(
            self._handle,
            "127.0.0.1",
            0,
            ssl=ssl_context,
        )
        self.port = int(self.server.sockets[0].getsockname()[1])
        scheme = "https" if tls else "http"
        self.url = f"{scheme}://{'localhost' if tls else '127.0.0.1'}:{self.port}"

    async def close(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()

    async def _handle(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        self.connections += 1
        self.active_connections += 1
        from h2.config import H2Configuration
        from h2.connection import H2Connection
        from h2.events import (
            ConnectionTerminated,
            DataReceived,
            RequestReceived,
            StreamEnded,
            StreamReset,
        )

        connection = H2Connection(
            config=H2Configuration(client_side=False, header_encoding="utf-8")
        )
        connection.initiate_connection()
        writer.write(connection.data_to_send())
        await writer.drain()
        streams: dict[int, dict[str, Any]] = {}
        try:
            while True:
                data = await reader.read(65536)
                if not data:
                    break
                events = connection.receive_data(data)
                for event in events:
                    if isinstance(event, RequestReceived):
                        stream: dict[str, Any] = {
                            "headers": {str(k).lower(): str(v) for k, v in event.headers},
                            "body": bytearray(),
                            "ended": getattr(event, "stream_ended", None) is not None,
                        }
                        streams[event.stream_id] = stream
                    elif isinstance(event, DataReceived):
                        existing_stream = streams.get(event.stream_id)
                        if existing_stream is None:
                            continue
                        existing_stream["body"].extend(event.data)
                        connection.acknowledge_received_data(
                            event.flow_controlled_length,
                            event.stream_id,
                        )
                        if getattr(event, "stream_ended", None) is not None:
                            existing_stream["ended"] = True
                    elif isinstance(event, StreamEnded):
                        if event.stream_id in streams:
                            streams[event.stream_id]["ended"] = True
                    elif isinstance(event, StreamReset):
                        self.resets.append((event.stream_id, int(event.error_code)))
                    elif isinstance(event, ConnectionTerminated):
                        return
                close_after = False
                for stream_id, stream in list(streams.items()):
                    if not stream.get("ended"):
                        continue
                    del streams[stream_id]
                    if await self._respond(
                        connection,
                        stream_id,
                        stream,
                        writer,
                    ):
                        close_after = True
                outbound = connection.data_to_send()
                if outbound:
                    writer.write(outbound)
                    await writer.drain()
                if close_after:
                    return
        except (asyncio.CancelledError, ConnectionError, OSError):
            return
        except Exception:  # noqa: BLE001 - test server closes on protocol errors
            return
        finally:
            self.active_connections = max(0, self.active_connections - 1)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _respond(
        self,
        connection: Any,
        stream_id: int,
        stream: dict[str, Any],
        writer: asyncio.StreamWriter,
    ) -> bool:
        headers = stream["headers"]
        raw_body = bytes(stream["body"])
        parsed_url = urlsplit(headers.get(":path", "/"))
        mode = parse_qs(parsed_url.query).get("mode", ["json"])[0]
        try:
            payload = json.loads(raw_body) if raw_body else None
        except json.JSONDecodeError:
            payload = None
        self.requests.append(
            {
                "stream_id": stream_id,
                "method": headers.get(":method"),
                "path": headers.get(":path"),
                "authority": headers.get(":authority"),
                "headers": dict(headers),
                "body": payload,
            }
        )
        http_method = headers.get(":method")
        if http_method == "DELETE":
            session = headers.get("mcp-session-id")
            self.deleted.append(session)
            connection.send_headers(stream_id, [(":status", "204")], end_stream=True)
            return False
        if not isinstance(payload, dict) or "id" not in payload:
            connection.send_headers(stream_id, [(":status", "202")], end_stream=True)
            return False
        arguments = (
            payload.get("params", {}).get("arguments", {})
            if isinstance(payload.get("params"), dict)
            else {}
        )
        if mode == "slow" or (mode == "slow_on_arg" and arguments.get("slow")):
            return False
        if mode == "reset":
            connection.reset_stream(stream_id, error_code=2)
            return False
        if mode == "reset_once" and not self.reset_sent:
            self.reset_sent = True
            connection.reset_stream(stream_id, error_code=2)
            return False
        if mode == "goaway":
            connection.close_connection(error_code=1, last_stream_id=stream_id)
            return False
        if mode == "error":
            error_body = b"h2 upstream boom secret-value"
            connection.send_headers(
                stream_id,
                [
                    (":status", "500"),
                    ("content-type", "text/plain"),
                    ("content-length", str(len(error_body))),
                ],
                end_stream=False,
            )
            connection.send_data(stream_id, error_body, end_stream=True)
            return False
        if mode == "redirect":
            connection.send_headers(
                stream_id,
                [
                    (":status", "302"),
                    ("location", self.redirect_to or "/mcp"),
                ],
                end_stream=True,
            )
            return False
        rpc_method = payload.get("method")
        if rpc_method == "initialize":
            result: Any = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake-h2", "version": "1.0"},
            }
            response: dict[str, Any] = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": result,
            }
        elif rpc_method == "tools/list":
            response = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"tools": [_tool()]},
            }
        else:
            response = {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {
                    "content": [
                        {"type": "text", "text": "h2-ok"},
                        {
                            "type": "text",
                            "text": (
                                f"auth={headers.get('authorization')} "
                                f"custom={headers.get('x-custom')}"
                            ),
                        },
                    ],
                    "structuredContent": {
                        "method": rpc_method,
                        "params": (
                            payload.get("params")
                            if len(json.dumps(payload.get("params"))) <= 4096
                            else {"truncated": True}
                        ),
                    },
                },
            }
        encoded = json.dumps(response, separators=(",", ":")).encode("utf-8")
        if mode in {"sse", "sse_server_request"}:
            connection.send_headers(
                stream_id,
                [
                    (":status", "200"),
                    ("content-type", "text/event-stream"),
                    ("mcp-session-id", "sess-h2-header"),
                    ("x-h2-header", "header-value"),
                ],
                end_stream=False,
            )
            connection.send_data(stream_id, b": keepalive\n\n", end_stream=False)
            connection.send_data(
                stream_id,
                b'event: message\ndata: {"jsonrpc":"2.0","method":'
                b'"notifications/progress","params":{"done":0}}\n\n',
                end_stream=False,
            )
            if mode == "sse_server_request":
                server_req = {
                    "jsonrpc": "2.0",
                    "id": 77,
                    "method": "ping",
                    "params": {},
                }
                connection.send_data(
                    stream_id,
                    b"event: message\ndata: "
                    + json.dumps(server_req, separators=(",", ":")).encode()
                    + b"\n\n",
                    end_stream=False,
                )
            connection.send_data(
                stream_id,
                b"event: message\ndata: " + encoded[:9],
                end_stream=False,
            )
            connection.send_data(
                stream_id,
                encoded[9:] + b"\n\n",
                end_stream=False,
            )
            connection.send_headers(
                stream_id,
                [
                    ("x-h2-trailer", "trailer-value"),
                    ("mcp-session-id", "sess-h2-trailer"),
                ],
                end_stream=True,
            )
            return False
        if mode == "trailers_json":
            connection.send_headers(
                stream_id,
                [
                    (":status", "200"),
                    ("content-type", "application/json"),
                    ("mcp-session-id", "sess-h2-header"),
                ],
                end_stream=False,
            )
            connection.send_data(stream_id, encoded, end_stream=False)
            connection.send_headers(
                stream_id,
                [("x-h2-trailer", "trailer-value")],
                end_stream=True,
            )
            return False
        connection.send_headers(
            stream_id,
            [
                (":status", "200"),
                ("content-type", "application/json"),
                ("content-length", str(len(encoded))),
                ("mcp-session-id", "sess-h2-header"),
            ],
            end_stream=False,
        )
        connection.send_data(stream_id, encoded, end_stream=True)
        if mode == "goaway_after" and not self.goaway_sent:
            self.goaway_sent = True
            connection.close_connection(error_code=0, last_stream_id=stream_id)
        return bool(mode == "close_after")


def _make_cert(tmp_path: Path) -> tuple[Path, Path] | None:
    openssl = shutil.which("openssl")
    if openssl is None:
        return None
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    try:
        result = subprocess.run(
            [
                openssl,
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-keyout",
                str(key),
                "-out",
                str(cert),
                "-days",
                "1",
                "-nodes",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=DNS:localhost,IP:127.0.0.1",
            ],
            check=False,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0 or not cert.exists() or not key.exists():
        return None
    return cert, key


def test_mcp_http2_config_defaults_validation_mapping_and_repr() -> None:
    default = McpServerConfig(
        server_id="h2-default",
        transport="http",
        url="http://127.0.0.1:1/mcp",
    )
    assert default.http2 == "auto"
    for mode in ("auto", "off", "required"):
        cfg = McpServerConfig(
            server_id=f"h2-{mode}",
            transport="http",
            url="http://127.0.0.1:1/mcp",
            http2=mode,
        )
        assert cfg.http2 == mode
    cfg_true = McpServerConfig(
        server_id="h2-true",
        transport="http",
        url="http://127.0.0.1:1/mcp",
        http2=True,
    )
    assert cfg_true.http2 == "auto"
    cfg_false = McpServerConfig(
        server_id="h2-false",
        transport="http",
        url="http://127.0.0.1:1/mcp",
        http2=False,
    )
    assert cfg_false.http2 == "off"
    mapped = McpServerConfig.from_mapping(
        {
            "id": "h2-mapped",
            "transport": "http",
            "url": "http://127.0.0.1:1/mcp",
            "http2": "required",
        }
    )
    assert mapped.http2 == "required"
    assert "http2='required'" in repr(mapped)
    with pytest.raises(ValueError, match="http2"):
        McpServerConfig(
            server_id="bad",
            transport="http",
            url="http://127.0.0.1:1/mcp",
            http2="bogus",
        )
    with pytest.raises(ValueError, match="http2"):
        McpServerConfig.from_mapping(
            {
                "id": "bad",
                "transport": "http",
                "url": "http://127.0.0.1:1/mcp",
                "http2": "bogus",
            }
        )


def test_mcp_http2_stream_limit_idle_config_mapping_env_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default = McpServerConfig(
        server_id="tune-defaults",
        transport="http",
        url="http://127.0.0.1:1/mcp",
    )
    assert default.http2_max_streams is None
    assert default.http2_idle_timeout is None
    configured = McpServerConfig(
        server_id="tune",
        transport="http",
        url="http://127.0.0.1:1/mcp",
        http2_max_streams=4,
        http2_idle_timeout=2.5,
    )
    assert configured.http2_max_streams == 4
    assert configured.http2_idle_timeout == 2.5
    assert "http2_max_streams=4" in repr(configured)
    assert "http2_idle_timeout=2.5" in repr(configured)
    for kwargs in (
        {"http2_max_streams": 0},
        {"http2_max_streams": -1},
        {"http2_max_streams": True},
        {"http2_max_streams": 1.5},
        {"http2_idle_timeout": 0},
        {"http2_idle_timeout": -0.1},
        {"http2_idle_timeout": True},
        {"http2_idle_timeout": float("nan")},
        {"http2_idle_timeout": float("inf")},
    ):
        with pytest.raises(ValueError):
            McpServerConfig(
                server_id="tune-bad",
                transport="http",
                url="http://127.0.0.1:1/mcp",
                **kwargs,
            )
    mapped = McpServerConfig.from_mapping(
        {
            "id": "tune-mapped",
            "transport": "http",
            "url": "http://127.0.0.1:1/mcp",
            "http2MaxStreams": 2,
            "http2IdleTimeout": 1.25,
        }
    )
    assert mapped.http2_max_streams == 2
    assert mapped.http2_idle_timeout == 1.25
    mapped_snake = McpServerConfig.from_mapping(
        {
            "id": "tune-snake",
            "transport": "http",
            "url": "http://127.0.0.1:1/mcp",
            "http2_max_concurrent_streams": 3,
            "http2_idle_timeout_s": 0.5,
        }
    )
    assert mapped_snake.http2_max_streams == 3
    assert mapped_snake.http2_idle_timeout == 0.5
    with pytest.raises(ValueError, match="http2_max_streams"):
        McpServerConfig.from_mapping(
            {
                "id": "tune-map-bad",
                "transport": "http",
                "url": "http://127.0.0.1:1/mcp",
                "http2_max_streams": 0,
            }
        )

    monkeypatch.setenv("MCP_HTTP2_MAX_STREAMS", "5")
    monkeypatch.setenv("HELLEN_MCP_HTTP2_IDLE_TIMEOUT", "0.75")
    env_mapped = McpServerConfig.from_mapping(
        {
            "id": "tune-env",
            "transport": "http",
            "url": "http://127.0.0.1:1/mcp",
        }
    )
    assert env_mapped.http2_max_streams == 5
    assert env_mapped.http2_idle_timeout == 0.75
    explicit = McpServerConfig.from_mapping(
        {
            "id": "tune-env-override",
            "transport": "http",
            "url": "http://127.0.0.1:1/mcp",
            "http2_max_streams": 7,
            "http2_idle_timeout": None,
        }
    )
    assert explicit.http2_max_streams == 7
    assert explicit.http2_idle_timeout is None
    monkeypatch.setenv("MCP_HTTP2_MAX_STREAMS", "bad")
    with pytest.raises(ValueError, match="numeric"):
        McpServerConfig.from_mapping(
            {
                "id": "tune-env-bad",
                "transport": "http",
                "url": "http://127.0.0.1:1/mcp",
            }
        )

    client_config = McpServerConfig(
        server_id="tune-client",
        transport="http",
        url="http://127.0.0.1:1/mcp",
        http2_max_streams=3,
        http2_idle_timeout=1.5,
    )
    client = McpHttpClient(client_config)
    try:
        assert client.http2_max_streams == 3
        assert client.http2_idle_timeout == 1.5
        meta = client.http2_metadata
        assert meta["max_streams"] == 3
        assert meta["idle_timeout"] == 1.5
        assert meta["pool"]["max_streams"] == 3
        assert meta["pool"]["idle_timeout"] == 1.5
        assert meta["pool"]["waited"] == 0
        assert meta["pool"]["idle_closed"] == 0
    finally:
        asyncio.run(client.close())
    client_override = McpHttpClient(
        "http://127.0.0.1:1/mcp",
        http2_max_streams=2,
        http2_idle_timeout=0.25,
    )
    try:
        assert client_override.http2_max_streams == 2
        assert client_override.http2_idle_timeout == 0.25
    finally:
        asyncio.run(client_override.close())


async def test_mcp_http2_h2c_required_and_auto_json_rpc_headers_session_delete() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    server = _H2TestServer()
    await server.start()
    try:
        for mode in ("required", "auto"):
            client = McpHttpClient(
                McpServerConfig(
                    server_id="h2c",
                    transport="http",
                    url=server.url + "/mcp",
                    http2=mode,
                    headers={"X-Custom": "custom-value"},
                    bearer_token="bearer-secret",
                ),
                timeout_s=3.0,
            )
            try:
                init = await client.initialize()
                assert init["serverInfo"]["name"] == "fake-h2"
                assert client.session_id == "sess-h2-header"
                assert client.http2_metadata["mode"] == mode
                assert client.http2_metadata["available"] is True
                assert client.http2_metadata["enabled"] is True
                assert client.http2_metadata["negotiated"] == "h2"
                assert client.http2_metadata["fallback"] is False
                assert client.http2_metadata["reason"] is None
                tools = await client.list_tools()
                assert tools[0]["name"] == "echo_tool"
                called = await client.call_tool("echo_tool", {"text": "hi"})
                assert called["content"][0]["text"] == "h2-ok"
                assert "Bearer bearer-secret" in called["content"][1]["text"]
                assert "custom=custom-value" in called["content"][1]["text"]
                assert client.capabilities["mcp.http2"]["negotiated"] == "h2"
                await client.close()
                assert "sess-h2-header" in server.deleted
            finally:
                await client.close()
        h2_requests = [item for item in server.requests if item["method"] == "POST"]
        assert h2_requests
        assert all(item["authority"] == f"127.0.0.1:{server.port}" for item in h2_requests)
        assert any(
            item["headers"].get("authorization") == "Bearer bearer-secret" for item in h2_requests
        )
        assert any(item["headers"].get("x-custom") == "custom-value" for item in h2_requests)
    finally:
        await server.close()


async def test_mcp_http2_large_request_body_flow_control() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    server = _H2TestServer()
    await server.start()
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-large",
                transport="http",
                url=server.url + "/mcp",
                http2="required",
            ),
            timeout_s=5.0,
        )
        try:
            large_text = "x" * 200_000
            result = await client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": large_text}},
            )
            assert result["content"][0]["text"] == "h2-ok"
            assert result["structuredContent"]["params"] == {"truncated": True}
            sent = next(
                item
                for item in server.requests
                if isinstance(item["body"], dict) and item["body"].get("method") == "tools/call"
            )
            assert len(sent["body"]["params"]["arguments"]["text"]) == 200_000
        finally:
            await client.close()
    finally:
        await server.close()


async def test_mcp_http2_sse_data_frames_notifications_trailers_and_auth() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    server = _H2TestServer()
    await server.start()
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-sse",
                transport="http",
                url=server.url + "/mcp?mode=sse",
                http2="required",
                headers={"X-Custom": "sse-custom"},
                bearer_token="sse-token",
            ),
            timeout_s=3.0,
        )
        try:
            result = await client.request("tools/call", {"name": "echo_tool", "arguments": {}})
            assert result["content"][0]["text"] == "h2-ok"
            assert client.http2_negotiated == "h2"
            assert client.session_id == "sess-h2-header"
            assert client.http2_last_headers.get("x-h2-header") == "header-value"
            assert client.http2_last_trailers.get("x-h2-trailer") == "trailer-value"
            assert any(
                item.get("method") == "notifications/progress" for item in client.notifications
            )
            req = next(item for item in server.requests if item["body"] and item["body"].get("id"))
            assert req["headers"].get("authorization") == "Bearer sse-token"
            assert req["headers"].get("x-custom") == "sse-custom"
            assert req["path"] == "/mcp?mode=sse"
        finally:
            await client.close()
    finally:
        await server.close()


async def test_mcp_http2_json_trailers_and_server_request_response() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    server = _H2TestServer()
    await server.start()
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-trailers",
                transport="http",
                url=server.url + "/mcp?mode=trailers_json",
                http2="required",
            ),
            timeout_s=3.0,
        )
        try:
            result = await client.request("tools/call", {"name": "echo_tool", "arguments": {}})
            assert result["content"][0]["text"] == "h2-ok"
            assert client.http2_last_trailers.get("x-h2-trailer") == "trailer-value"
        finally:
            await client.close()

        sse_client = McpHttpClient(
            McpServerConfig(
                server_id="h2-sse-req",
                transport="http",
                url=server.url + "/mcp?mode=sse_server_request",
                http2="required",
            ),
            timeout_s=3.0,
        )
        try:
            result = await sse_client.request("tools/call", {"name": "echo_tool", "arguments": {}})
            assert result["content"][0]["text"] == "h2-ok"
            assert len(sse_client.server_requests) == 1
            assert sse_client.server_requests[0]["method"] == "ping"
            response_posts = [
                item
                for item in server.requests
                if isinstance(item["body"], dict)
                and item["body"].get("id") == 77
                and "result" in item["body"]
            ]
            assert response_posts
            assert response_posts[-1]["body"]["result"] == {}
        finally:
            await sse_client.close()
    finally:
        await server.close()


async def test_mcp_http2_pool_sequential_and_concurrent_multiplexing() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    server = _H2TestServer()
    await server.start()
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-pool",
                transport="http",
                url=server.url + "/mcp",
                http2="required",
            ),
            timeout_s=5.0,
        )
        try:
            await client.initialize()
            await client.list_tools()
            await client.call_tool("echo_tool", {"text": "seq"})
            assert server.connections == 1
            stats = client.http2_pool_stats
            assert stats["connections"] == 1
            assert stats["active_connections"] == 1
            assert stats["reused"] >= 2
            assert stats["streams"] >= 3

            before_streams = stats["streams"]
            results = await asyncio.gather(
                *[
                    client.request(
                        "tools/call",
                        {
                            "name": "echo_tool",
                            "arguments": {"text": f"concurrent-{index}"},
                        },
                    )
                    for index in range(6)
                ]
            )
            assert all(item["content"][0]["text"] == "h2-ok" for item in results)
            assert server.connections == 1
            stats = client.http2_pool_stats
            assert stats["connections"] == 1
            assert stats["active_connections"] == 1
            assert stats["reused"] >= 7
            assert stats["streams"] >= before_streams + 6
            post_streams = sorted(
                item["stream_id"] for item in server.requests if item["method"] == "POST"
            )
            assert len(post_streams) == len(set(post_streams))
            assert post_streams == sorted(post_streams)
            assert max(post_streams) >= 9
            assert "mcp.http2" in client.capabilities
            pool_caps = client.capabilities["mcp.http2"]["pool"]
            assert pool_caps["connections"] == 1
            assert pool_caps["reused"] == stats["reused"]
            assert pool_caps["streams"] == stats["streams"]
        finally:
            await client.close()
        assert client.closed is True
        assert client.http2_pool_stats["active_connections"] == 0
        assert client.http2_pool_stats["closed_connections"] >= 1
        for _ in range(100):
            if server.active_connections == 0:
                break
            await asyncio.sleep(0.02)
        assert server.active_connections == 0
    finally:
        await server.close()


async def test_mcp_http2_pool_timeout_cancel_keep_connection() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    server = _H2TestServer()
    await server.start()
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-pool-timeout",
                transport="http",
                url=server.url + "/mcp?mode=slow_on_arg",
                http2="required",
            ),
            timeout_s=3.0,
        )
        try:
            await client.initialize()
            await client.list_tools()
            assert server.connections == 1
            with pytest.raises(McpTimeoutError):
                await client.request(
                    "tools/call",
                    {
                        "name": "echo_tool",
                        "arguments": {"slow": True},
                    },
                    timeout_s=0.15,
                )
            assert client.closed is False
            assert client.failed is False
            assert client.http2_pool_stats["active_connections"] == 1
            for _ in range(100):
                if any(code == 8 for _sid, code in server.resets):
                    break
                await asyncio.sleep(0.02)
            assert any(code == 8 for _sid, code in server.resets)
            # Same connection remains usable after per-stream timeout/RST.
            result = await client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": "after-timeout"}},
            )
            assert result["content"][0]["text"] == "h2-ok"
            assert server.connections == 1
            assert client.http2_pool_stats["active_connections"] == 1
            assert client.http2_pool_stats["reused"] >= 3

            # Per-stream task cancellation also resets only the stream.
            slow_task = asyncio.create_task(
                client.request(
                    "tools/call",
                    {
                        "name": "echo_tool",
                        "arguments": {"slow": True, "text": "cancel"},
                    },
                )
            )
            for _ in range(100):
                if any(
                    isinstance(item["body"], dict) and item["body"].get("id") == client._next_id  # noqa: SLF001
                    for item in server.requests
                ):
                    break
                await asyncio.sleep(0.01)
            slow_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await slow_task
            assert client.closed is False
            assert client.http2_pool_stats["active_connections"] == 1
            after_cancel = await client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": "after-cancel"}},
            )
            assert after_cancel["content"][0]["text"] == "h2-ok"
            assert server.connections == 1
        finally:
            await client.close()
    finally:
        await server.close()


async def test_mcp_http2_pool_goaway_and_eof_reconnect() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    server = _H2TestServer()
    await server.start()
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-pool-reconnect",
                transport="http",
                url=server.url + "/mcp?mode=goaway_after",
                http2="required",
            ),
            timeout_s=3.0,
        )
        try:
            first = await client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": "before-goaway"}},
            )
            assert first["content"][0]["text"] == "h2-ok"
            for _ in range(100):
                if client.http2_pool_stats["active_connections"] == 0:
                    break
                await asyncio.sleep(0.02)
            assert client.http2_pool_stats["active_connections"] == 0
            assert client.http2_pool_stats["goaway_events"] >= 1
            second = await client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": "after-goaway"}},
            )
            assert second["content"][0]["text"] == "h2-ok"
            assert server.connections == 2
            assert client.http2_pool_stats["connections"] == 2
            assert client.http2_pool_stats["active_connections"] == 1
        finally:
            await client.close()
    finally:
        await server.close()

    eof_server = _H2TestServer()
    await eof_server.start()
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-pool-eof",
                transport="http",
                url=eof_server.url + "/mcp?mode=close_after",
                http2="required",
            ),
            timeout_s=3.0,
        )
        try:
            first = await client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": "before-eof"}},
            )
            assert first["content"][0]["text"] == "h2-ok"
            for _ in range(100):
                if client.http2_pool_stats["active_connections"] == 0:
                    break
                await asyncio.sleep(0.02)
            assert client.http2_pool_stats["active_connections"] == 0
            second = await client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": "after-eof"}},
            )
            assert second["content"][0]["text"] == "h2-ok"
            assert eof_server.connections == 2
        finally:
            await client.close()
    finally:
        await eof_server.close()


async def test_mcp_http2_pool_max_streams_queue_and_timeout() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    server = _H2TestServer()
    await server.start()
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-max-streams",
                transport="http",
                url=server.url + "/mcp?mode=slow_on_arg",
                http2="required",
                http2_max_streams=1,
            ),
            timeout_s=3.0,
        )
        try:
            await client.initialize()
            await client.list_tools()
            assert client.http2_pool_stats["active_connections"] == 1
            connection = next(iter(client._h2_pool.values()))  # noqa: SLF001
            assert connection.max_streams == 1
            assert connection.active_streams == 0
            baseline_waited = client.http2_pool_stats["waited"]

            slow_task = asyncio.create_task(
                client.request(
                    "tools/call",
                    {"name": "echo_tool", "arguments": {"slow": True, "text": "slow-1"}},
                    timeout_s=0.8,
                )
            )
            for _ in range(100):
                if any(
                    isinstance(item["body"], dict)
                    and item["body"].get("params", {}).get("arguments", {}).get("text") == "slow-1"
                    for item in server.requests
                ):
                    break
                await asyncio.sleep(0.01)
            assert connection.active_streams == 1

            # A queued request that exceeds its own timeout must not be sent.
            queued_timeout = asyncio.create_task(
                client.request(
                    "tools/call",
                    {
                        "name": "echo_tool",
                        "arguments": {"slow": False, "text": "queued-timeout"},
                    },
                    timeout_s=0.12,
                )
            )
            with pytest.raises(McpTimeoutError):
                await queued_timeout
            assert connection.active_streams == 1
            assert not any(
                isinstance(item["body"], dict)
                and item["body"].get("params", {}).get("arguments", {}).get("text")
                == "queued-timeout"
                for item in server.requests
            )
            assert client.http2_pool_stats["waited"] >= baseline_waited + 1

            assert connection.active_streams == 1
            # A queued request that waits within its timeout runs after slot frees.
            queued_fast = asyncio.create_task(
                client.request(
                    "tools/call",
                    {
                        "name": "echo_tool",
                        "arguments": {"slow": False, "text": "queued-fast"},
                    },
                    timeout_s=2.0,
                )
            )
            await asyncio.sleep(0.05)
            assert connection.active_streams == 1
            with pytest.raises(McpTimeoutError):
                await slow_task
            fast_result = await queued_fast
            assert fast_result["content"][0]["text"] == "h2-ok"
            assert connection.active_streams == 0
            assert server.connections == 1
            assert client.http2_pool_stats["connections"] == 1
            assert client.http2_pool_stats["waited"] >= baseline_waited + 2
            assert client.http2_metadata["max_streams"] == 1
            assert client.http2_metadata["pool"]["waited"] >= baseline_waited + 2
        finally:
            await client.close()
    finally:
        await server.close()


async def test_mcp_http2_pool_idle_timeout_reconnect_and_cancel_on_close() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    server = _H2TestServer()
    await server.start()
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-idle",
                transport="http",
                url=server.url + "/mcp?mode=slow_on_arg",
                http2="required",
                http2_idle_timeout=0.12,
            ),
            timeout_s=3.0,
        )
        try:
            await client.initialize()
            assert client.http2_pool_stats["active_connections"] == 1
            assert client.http2_pool_stats["idle_closed"] == 0
            # A new active stream cancels the idle timer.
            slow_task = asyncio.create_task(
                client.request(
                    "tools/call",
                    {"name": "echo_tool", "arguments": {"slow": True, "text": "idle-hold"}},
                )
            )
            for _ in range(100):
                if any(
                    isinstance(item["body"], dict)
                    and item["body"].get("params", {}).get("arguments", {}).get("text")
                    == "idle-hold"
                    for item in server.requests
                ):
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.25)
            assert client.http2_pool_stats["active_connections"] == 1
            assert client.http2_pool_stats["idle_closed"] == 0
            slow_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await slow_task
            assert client.http2_pool_stats["active_connections"] == 1
            # After the last stream ends, idle timeout closes/invalidate pool.
            for _ in range(200):
                if client.http2_pool_stats["active_connections"] == 0:
                    break
                await asyncio.sleep(0.02)
            assert client.http2_pool_stats["active_connections"] == 0
            assert client.http2_pool_stats["idle_closed"] >= 1
            assert client.http2_pool_stats["closed_connections"] >= 1
            for _ in range(100):
                if server.active_connections == 0:
                    break
                await asyncio.sleep(0.02)
            assert server.active_connections == 0
            # Next request reconnects with a new h2 connection.
            reconnected = await client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"slow": False, "text": "after-idle"}},
            )
            assert reconnected["content"][0]["text"] == "h2-ok"
            assert server.connections == 2
            assert client.http2_pool_stats["connections"] == 2
            assert client.http2_pool_stats["active_connections"] == 1
            assert client.http2_metadata["idle_timeout"] == 0.12
            assert client.http2_metadata["pool"]["idle_closed"] >= 1
        finally:
            await client.close()

        # close() cancels a pending idle timer; no deferred idle close occurs.
        close_server = _H2TestServer()
        await close_server.start()
        try:
            close_client = McpHttpClient(
                McpServerConfig(
                    server_id="h2-idle-close",
                    transport="http",
                    url=close_server.url + "/mcp",
                    http2="required",
                    http2_idle_timeout=0.12,
                ),
                timeout_s=3.0,
            )
            await close_client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": "close-me"}},
            )
            await close_client.close()
            await asyncio.sleep(0.25)
            assert close_client.http2_pool_stats["active_connections"] == 0
            assert close_client.http2_pool_stats["idle_closed"] == 0
            assert close_client.http2_pool_stats["closed_connections"] >= 1
            assert close_client.closed is True
        finally:
            await close_server.close()
    finally:
        await server.close()


async def test_mcp_http2_redirect_auth_drop_and_errors() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    target = _H2TestServer()
    await target.start()
    redirector = _H2TestServer()
    redirector.redirect_to = target.url + "/target?mode=json"
    await redirector.start()
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-redirect",
                transport="http",
                url=redirector.url + "/mcp?mode=redirect",
                http2="required",
                headers={"X-Custom": "secret-custom"},
                bearer_token="secret-bearer",
            ),
            timeout_s=3.0,
        )
        try:
            result = await client.request("tools/call", {"name": "echo_tool", "arguments": {}})
            assert result["content"][0]["text"] == "h2-ok"
            assert target.requests
            target_headers = target.requests[-1]["headers"]
            assert "authorization" not in target_headers
            assert "x-custom" not in target_headers
        finally:
            await client.close()

        error_client = McpHttpClient(
            McpServerConfig(
                server_id="h2-error",
                transport="http",
                url=target.url + "/mcp?mode=error",
                http2="required",
                bearer_token="top-secret-token",
            ),
            timeout_s=3.0,
        )
        with pytest.raises(McpHttpError) as error:
            await error_client.request("tools/call", {"name": "echo_tool", "arguments": {}})
        assert error.value.status_code == 500
        assert "top-secret-token" not in str(error.value)
        await error_client.close()
    finally:
        await redirector.close()
        await target.close()


async def test_mcp_http2_timeout_reset_and_goaway() -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    server = _H2TestServer()
    await server.start()
    try:
        slow_client = McpHttpClient(
            McpServerConfig(
                server_id="h2-slow",
                transport="http",
                url=server.url + "/mcp?mode=slow",
                http2="required",
            ),
            timeout_s=0.15,
        )
        with pytest.raises(McpTimeoutError):
            await slow_client.request("tools/call", {"name": "echo_tool", "arguments": {}})
        assert slow_client.http2_metadata["fallback"] is False
        with contextlib.suppress(Exception):
            await slow_client.close()
        # Timeout cancels the stream with RST_STREAM CANCEL best-effort.
        for _ in range(100):
            if server.resets:
                break
            await asyncio.sleep(0.02)
        assert server.resets
        assert any(code == 8 for _sid, code in server.resets)

        reset_client = McpHttpClient(
            McpServerConfig(
                server_id="h2-reset",
                transport="http",
                url=server.url + "/mcp?mode=reset",
                http2="required",
            ),
            timeout_s=3.0,
        )
        with pytest.raises(McpUnavailableError, match="reset"):
            await reset_client.request("tools/call", {"name": "echo_tool", "arguments": {}})
        await reset_client.close()

        goaway_client = McpHttpClient(
            McpServerConfig(
                server_id="h2-goaway",
                transport="http",
                url=server.url + "/mcp?mode=goaway",
                http2="required",
            ),
            timeout_s=3.0,
        )
        with pytest.raises(McpUnavailableError, match="GOAWAY"):
            await goaway_client.request("tools/call", {"name": "echo_tool", "arguments": {}})
        await goaway_client.close()

        # Server RST_STREAM on one stream leaves the pooled connection usable.
        connections_before = server.connections
        reset_once_client = McpHttpClient(
            McpServerConfig(
                server_id="h2-reset-once",
                transport="http",
                url=server.url + "/mcp?mode=reset_once",
                http2="required",
            ),
            timeout_s=3.0,
        )
        try:
            with pytest.raises(McpUnavailableError, match="reset"):
                await reset_once_client.request(
                    "tools/call",
                    {"name": "echo_tool", "arguments": {"text": "reset"}},
                )
            assert reset_once_client.closed is False
            assert reset_once_client.http2_pool_stats["active_connections"] == 1
            recovered = await reset_once_client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": "after-reset"}},
            )
            assert recovered["content"][0]["text"] == "h2-ok"
            assert server.connections == connections_before + 1
            assert reset_once_client.http2_pool_stats["connections"] == 1
            assert reset_once_client.http2_pool_stats["reused"] >= 1
        finally:
            await reset_once_client.close()
    finally:
        await server.close()


async def test_mcp_http2_tls_alpn_h2_and_auto_fallback(tmp_path: Path) -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    generated = _make_cert(tmp_path)
    if generated is None:
        pytest.skip("openssl unavailable for TLS HTTP/2 test")
    cert, key = generated
    try:
        server = _H2TestServer()
        await server.start(tls=True, cert=cert, key=key)
        try:
            client = McpHttpClient(
                McpServerConfig(
                    server_id="h2-tls",
                    transport="https",
                    url=server.url + "/mcp",
                    ca_bundle=cert,
                    http2="required",
                ),
                timeout_s=4.0,
            )
            try:
                result = await client.request("initialize", {})
                assert result["serverInfo"]["name"] == "fake-h2"
                assert client.http2_metadata["negotiated"] == "h2"
                assert client.http2_metadata["fallback"] is False
                second = await client.request(
                    "tools/call",
                    {"name": "echo_tool", "arguments": {"text": "tls-reuse"}},
                )
                assert second["content"][0]["text"] == "h2-ok"
                assert server.connections == 1
                assert client.http2_pool_stats["reused"] >= 1
                assert client.http2_pool_stats["active_connections"] == 1
            finally:
                await client.close()
        finally:
            await server.close()
        # Existing fake HTTP/1.1 TLS server: auto falls back, required fails closed.
        tls_tests: Any = importlib.import_module("test_mcp_tls")
        http1_server = tls_tests._start_tls_fake_server(cert, key)  # noqa: SLF001
        try:
            auto = McpHttpClient(
                McpServerConfig(
                    server_id="tls-fallback",
                    transport="https",
                    url=http1_server.base_url + "/mcp",
                    ca_bundle=cert,
                    http2="auto",
                ),
                timeout_s=3.0,
            )
            try:
                result = await auto.initialize()
                assert result["serverInfo"]["name"] == "fake-http"
                assert auto.http2_metadata["fallback"] is True
                assert auto.http2_metadata["negotiated"] == "http/1.1"
            finally:
                await auto.close()

            required = McpHttpClient(
                McpServerConfig(
                    server_id="tls-required",
                    transport="https",
                    url=http1_server.base_url + "/mcp",
                    ca_bundle=cert,
                    http2="required",
                ),
                timeout_s=3.0,
            )
            with pytest.raises(McpUnavailableError, match="HTTP/2 required"):
                await required.initialize()
            await required.close()
        finally:
            http1_server.stop()
    finally:
        cert.unlink(missing_ok=True)
        key.unlink(missing_ok=True)


async def test_mcp_http2_tls_through_proxy_connect(tmp_path: Path) -> None:
    if not _h2_available():
        pytest.skip("h2 optional dependency unavailable")
    generated = _make_cert(tmp_path)
    if generated is None:
        pytest.skip("openssl unavailable for TLS HTTP/2 proxy test")
    cert, key = generated
    server = _H2TestServer()
    await server.start(tls=True, cert=cert, key=key)
    proxy_module: Any = importlib.import_module("test_mcp_proxy")
    proxy_state: Any = proxy_module._ProxyState()  # noqa: SLF001
    proxy: Any = proxy_module._start_proxy(proxy_state)  # noqa: SLF001
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h2-tls-proxy",
                transport="https",
                url=server.url + "/mcp",
                ca_bundle=cert,
                proxy_url=proxy.url,
                http2="required",
            ),
            timeout_s=5.0,
        )
        try:
            result = await client.request("initialize", {})
            assert result["serverInfo"]["name"] == "fake-h2"
            assert client.http2_metadata["negotiated"] == "h2"
            assert client.http2_metadata["fallback"] is False
            second = await client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": "proxy-reuse"}},
            )
            assert second["content"][0]["text"] == "h2-ok"
            assert server.connections == 1
            assert len(proxy_state.connects) == 1
            assert client.http2_pool_stats["reused"] >= 1
            assert proxy_state.connects[-1]["target"].endswith(f":{server.port}")
        finally:
            await client.close()
    finally:
        proxy.stop()
        await server.close()


async def test_mcp_http2_off_fallback_and_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = start_fake_http_server(tools=[_tool()])
    try:
        off = McpHttpClient(
            McpServerConfig(
                server_id="http1-off",
                transport="http",
                url=server.url,
                http2="off",
            ),
            timeout_s=3.0,
        )
        try:
            init = await off.initialize()
            assert init["serverInfo"]["name"] == "fake-http"
            assert off.http2_metadata["mode"] == "off"
            assert off.http2_metadata["enabled"] is False
            assert off.http2_metadata["negotiated"] is None
            assert off.http2_metadata["fallback"] is False
        finally:
            await off.close()

        auto = McpHttpClient(
            McpServerConfig(
                server_id="http1-auto",
                transport="http",
                url=server.url,
                http2="auto",
            ),
            timeout_s=3.0,
        )
        try:
            init = await auto.initialize()
            assert init["serverInfo"]["name"] == "fake-http"
            assert auto.http2_metadata["fallback"] is True
            assert auto.http2_metadata["negotiated"] == "http/1.1"
            assert auto.http2_metadata["reason"]
            assert auto.capabilities["mcp.http2"]["fallback"] is True
        finally:
            await auto.close()

        required = McpHttpClient(
            McpServerConfig(
                server_id="http1-required",
                transport="http",
                url=server.url,
                http2="required",
            ),
            timeout_s=3.0,
        )
        with pytest.raises(McpUnavailableError, match="HTTP/2"):
            await required.initialize()
        await required.close()

        monkeypatch.setattr(mcp_module, "_load_h2_impl", lambda: None)
        missing_auto = McpHttpClient(
            McpServerConfig(
                server_id="missing-h2-auto",
                transport="http",
                url=server.url,
                http2="auto",
            ),
            timeout_s=3.0,
        )
        try:
            init = await missing_auto.initialize()
            assert init["serverInfo"]["name"] == "fake-http"
            assert missing_auto.http2_metadata["available"] is False
            assert missing_auto.http2_metadata["fallback"] is True
            assert "h2" in str(missing_auto.http2_metadata["reason"])
        finally:
            await missing_auto.close()

        missing_required = McpHttpClient(
            McpServerConfig(
                server_id="missing-h2-required",
                transport="http",
                url=server.url,
                http2="required",
            ),
            timeout_s=3.0,
        )
        with pytest.raises(McpUnavailableError, match="h2.*unavailable"):
            await missing_required.start()
        await missing_required.close()

        missing_off = McpHttpClient(
            McpServerConfig(
                server_id="missing-h2-off",
                transport="http",
                url=server.url,
                http2="off",
            ),
            timeout_s=3.0,
        )
        try:
            init = await missing_off.initialize()
            assert init["serverInfo"]["name"] == "fake-http"
            assert missing_off.http2_metadata["mode"] == "off"
            assert missing_off.http2_metadata["enabled"] is False
        finally:
            await missing_off.close()
    finally:
        server.stop()


def test_mcp_http2_proxy_cleartext_required_fail_closed_and_capabilities_metadata() -> None:
    proxy_cfg = McpServerConfig(
        server_id="proxy-h2",
        transport="http",
        url="http://127.0.0.1:1/mcp",
        proxy_url="http://127.0.0.1:9",
        http2="required",
    )
    client = McpHttpClient(proxy_cfg)
    with pytest.raises(McpUnavailableError, match="proxy"):
        asyncio.run(client.start())
    asyncio.run(client.close())

    h2_server_url = "http://127.0.0.1:1/mcp"
    config = McpServerConfig(
        server_id="h2-meta",
        transport="http",
        url=h2_server_url,
        http2="required",
    )
    assert config.http2 == "required"
    fake_client = McpHttpClient(config)
    assert fake_client.capabilities["mcp.http2"]["mode"] == "required"
    assert fake_client.capabilities["mcp.http2"]["available"] == _h2_available()
    asyncio.run(fake_client.close())

    # Tool metadata carries safe mcp.http2 capability data, no secrets.
    monkeypatchless_server = start_fake_http_server(tools=[_tool()])
    try:
        adapter = McpToolAdapter(
            [
                McpServerConfig(
                    server_id="meta-srv",
                    transport="http",
                    url=monkeypatchless_server.url,
                    http2="off",
                    bearer_token="metadata-secret",
                    headers={"X-Custom": "metadata-header-secret"},
                )
            ]
        )
        asyncio.run(adapter.discover())
        spec = adapter.specs[0]
        assert spec.metadata["http2"] == "off"
        assert spec.metadata["capabilities"]["mcp.http2"]["mode"] == "off"
        assert "metadata-secret" not in json.dumps(spec.metadata)
        assert "metadata-header-secret" not in json.dumps(spec.metadata)
        asyncio.run(adapter.close())
    finally:
        monkeypatchless_server.stop()


def test_mcp_http2_requires_h2_extra_in_pyproject() -> None:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    assert "mcp-http2" in text
    assert "h2" in text
