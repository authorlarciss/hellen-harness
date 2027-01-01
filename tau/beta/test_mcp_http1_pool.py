"""tau/beta: MCP HTTP/1.1 keep-alive connection pooling tests."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from hellen_harness.beta.public.mcp import (
    McpHttpClient,
    McpServerConfig,
    McpTimeoutError,
    McpToolAdapter,
)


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


class Http1TestServer:
    def __init__(self) -> None:
        self.server: asyncio.AbstractServer | None = None
        self.port = 0
        self.url = ""
        self.connections = 0
        self.active_connections = 0
        self.requests: list[dict[str, Any]] = []
        self.active_requests = 0
        self.max_active_requests = 0
        self.delay_s = 0.35
        self.redirect_to: str | None = None
        self.close_events: list[int] = []

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = int(self.server.sockets[0].getsockname()[1])
        self.url = f"http://127.0.0.1:{self.port}"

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
        connection_id = self.connections
        self.active_connections += 1
        try:
            while True:
                try:
                    request_line = await reader.readline()
                except (ConnectionError, OSError):
                    break
                if not request_line:
                    break
                if request_line in {b"\r\n", b"\n"}:
                    continue
                try:
                    method, target, version = request_line.decode("latin-1").strip().split()
                except ValueError:
                    break
                headers: dict[str, str] = {}
                while True:
                    line = await reader.readline()
                    if not line:
                        return
                    if line in {b"\r\n", b"\n"}:
                        break
                    text = line.decode("latin-1").strip()
                    if ":" in text:
                        name, value = text.split(":", 1)
                        headers[name.strip().lower()] = value.strip()
                content_length = int(headers.get("content-length", "0") or "0")
                raw_body = b""
                if content_length:
                    raw_body = await reader.readexactly(content_length)
                try:
                    parsed_body = json.loads(raw_body) if raw_body else None
                except json.JSONDecodeError:
                    parsed_body = None
                parsed_target = urlsplit(target)
                query = parse_qs(parsed_target.query)
                mode = query.get("mode", ["json"])[0]
                self.requests.append(
                    {
                        "connection_id": connection_id,
                        "method": method,
                        "target": target,
                        "version": version,
                        "headers": headers,
                        "body": parsed_body,
                    }
                )
                self.active_requests += 1
                self.max_active_requests = max(self.max_active_requests, self.active_requests)
                close_after = False
                try:
                    close_after = await self._respond(
                        writer,
                        method,
                        target,
                        version,
                        headers,
                        parsed_body,
                        mode,
                    )
                    await writer.drain()
                except (ConnectionError, OSError):
                    close_after = True
                finally:
                    self.active_requests -= 1
                if close_after or headers.get("connection", "").lower() == "close":
                    break
        finally:
            self.active_connections -= 1
            self.close_events.append(connection_id)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def _respond(
        self,
        writer: asyncio.StreamWriter,
        method: str,
        target: str,
        version: str,
        headers: dict[str, str],
        payload: Any,
        mode: str,
    ) -> bool:
        del target, version
        if method == "DELETE":
            connection_header = "close" if mode in {"close", "noframing"} else "keep-alive"
            writer.write(
                (
                    "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n"
                    f"Connection: {connection_header}\r\n\r\n"
                ).encode("latin-1")
            )
            return mode in {"close", "noframing"}
        if not isinstance(payload, dict) or "id" not in payload:
            connection_header = "close" if mode in {"close", "noframing"} else "keep-alive"
            writer.write(
                (
                    "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n"
                    f"Connection: {connection_header}\r\n\r\n"
                ).encode("latin-1")
            )
            return mode in {"close", "noframing"}
        if mode == "delay":
            await asyncio.sleep(self.delay_s)
        if mode == "redirect":
            location = self.redirect_to or "/mcp"
            connection_value = "close" if "close" in headers.get("connection", "") else "keep-alive"
            writer.write(
                (
                    "HTTP/1.1 302 Found\r\n"
                    f"Location: {location}\r\n"
                    "Content-Length: 0\r\n"
                    f"Connection: {connection_value}\r\n\r\n"
                ).encode("latin-1")
            )
            return "connection" in headers and headers["connection"].lower() == "close"
        rpc_method = payload.get("method")
        if rpc_method == "initialize":
            result: Any = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "h1-pool", "version": "1.0"},
            }
        elif rpc_method == "tools/list":
            result = {"tools": [_tool()]}
        else:
            result = {
                "content": [{"type": "text", "text": f"ok:{mode}"}],
                "structuredContent": {"echo": mode},
            }
        response = {
            "jsonrpc": "2.0",
            "id": payload["id"],
            "result": result,
        }
        encoded = json.dumps(response, separators=(",", ":")).encode("utf-8")
        close_after = False
        connection_header = "keep-alive"
        if mode == "close":
            close_after = True
            connection_header = "close"
        if mode == "noframing":
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Connection: close\r\n\r\n" + encoded
            )
            return True
        if mode == "sse":
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Mcp-Session-Id: sess-h1\r\n\r\n"
            )

            def chunk(data: bytes) -> None:
                writer.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")

            chunk(b": keepalive\n\n")
            chunk(
                b'event: message\ndata: {"jsonrpc":"2.0","method":'
                b'"notifications/progress","params":{"done":0}}\n\n'
            )
            payload_bytes = b"event: message\ndata: " + encoded + b"\n\n"
            chunk(payload_bytes)
            writer.write(b"0\r\n\r\n")
            return False
        if mode == "chunked":
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Mcp-Session-Id: sess-h1\r\n"
                b"Connection: keep-alive\r\n\r\n"
            )
            writer.write(f"{len(encoded):x}\r\n".encode("ascii") + encoded + b"\r\n0\r\n\r\n")
            return False
        writer.write(
            (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(encoded)}\r\n"
                "Mcp-Session-Id: sess-h1\r\n"
                f"Connection: {connection_header}\r\n\r\n"
            ).encode("latin-1")
            + encoded
        )
        return close_after


def _config(url: str, **overrides: Any) -> McpServerConfig:
    values: dict[str, Any] = {
        "server_id": "h1-pool",
        "transport": "http",
        "url": url,
        "http2": "off",
        "timeout_s": 3.0,
    }
    values.update(overrides)
    return McpServerConfig(**values)


def test_http1_pool_config_validation_aliases_env_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default = McpServerConfig(
        server_id="h1-default",
        transport="http",
        url="http://127.0.0.1:1/mcp",
    )
    assert default.http1_max_connections == 4
    assert default.http1_idle_timeout is None
    configured = McpServerConfig(
        server_id="h1-configured",
        transport="http",
        url="http://127.0.0.1:1/mcp",
        http1_max_connections=2,
        http1_idle_timeout=1.5,
    )
    assert configured.http1_max_connections == 2
    assert configured.http1_idle_timeout == 1.5
    assert "http1_max_connections=2" in repr(configured)
    assert "http1_idle_timeout=1.5" in repr(configured)
    for kwargs in (
        {"http1_max_connections": 0},
        {"http1_max_connections": -1},
        {"http1_max_connections": True},
        {"http1_max_connections": 1.5},
        {"http1_idle_timeout": 0},
        {"http1_idle_timeout": -1},
        {"http1_idle_timeout": True},
        {"http1_idle_timeout": float("nan")},
        {"http1_idle_timeout": float("inf")},
    ):
        with pytest.raises(ValueError):
            McpServerConfig(
                server_id="h1-bad",
                transport="http",
                url="http://127.0.0.1:1/mcp",
                **kwargs,
            )
    mapped = McpServerConfig.from_mapping(
        {
            "id": "h1-mapped",
            "transport": "http",
            "url": "http://127.0.0.1:1/mcp",
            "http1MaxConnections": 3,
            "http1IdleTimeout": 0.25,
        }
    )
    assert mapped.http1_max_connections == 3
    assert mapped.http1_idle_timeout == 0.25
    mapped_snake = McpServerConfig.from_mapping(
        {
            "id": "h1-snake",
            "transport": "http",
            "url": "http://127.0.0.1:1/mcp",
            "http1_max_connections": 2,
            "http1_idle_timeout_s": 0.5,
        }
    )
    assert mapped_snake.http1_max_connections == 2
    assert mapped_snake.http1_idle_timeout == 0.5
    monkeypatch.setenv("MCP_HTTP1_MAX_CONNECTIONS", "5")
    monkeypatch.setenv("HELLEN_MCP_HTTP1_IDLE_TIMEOUT", "0.75")
    env_mapped = McpServerConfig.from_mapping(
        {
            "id": "h1-env",
            "transport": "http",
            "url": "http://127.0.0.1:1/mcp",
        }
    )
    assert env_mapped.http1_max_connections == 5
    assert env_mapped.http1_idle_timeout == 0.75
    explicit = McpServerConfig.from_mapping(
        {
            "id": "h1-env-override",
            "transport": "http",
            "url": "http://127.0.0.1:1/mcp",
            "http1_max_connections": 2,
            "http1_idle_timeout": None,
        }
    )
    assert explicit.http1_max_connections == 2
    assert explicit.http1_idle_timeout is None
    monkeypatch.setenv("MCP_HTTP1_MAX_CONNECTIONS", "bad")
    with pytest.raises(ValueError, match="numeric"):
        McpServerConfig.from_mapping(
            {
                "id": "h1-env-bad",
                "transport": "http",
                "url": "http://127.0.0.1:1/mcp",
            }
        )

    client = McpHttpClient(
        McpServerConfig(
            server_id="h1-meta",
            transport="http",
            url="http://127.0.0.1:1/mcp",
            http1_max_connections=2,
            http1_idle_timeout=0.5,
        )
    )
    try:
        assert client.http1_max_connections == 2
        assert client.http1_idle_timeout == 0.5
        meta = client.http1_metadata
        assert meta["max_connections"] == 2
        assert meta["idle_timeout"] == 0.5
        assert meta["pool"]["connections"] == 0
        assert meta["pool"]["reused"] == 0
        assert meta["pool"]["waited"] == 0
        assert meta["pool"]["idle_closed"] == 0
        caps = client.capabilities
        assert caps["mcp.http1"]["max_connections"] == 2
        assert "mcp.http2" in caps
    finally:
        asyncio.run(client.close())
    client_override = McpHttpClient(
        "http://127.0.0.1:1/mcp",
        http1_max_connections=3,
        http1_idle_timeout=0.25,
    )
    try:
        assert client_override.http1_max_connections == 3
        assert client_override.http1_idle_timeout == 0.25
    finally:
        asyncio.run(client_override.close())


async def test_http1_pool_sequential_reuse_headers_stats_and_close() -> None:
    server = Http1TestServer()
    await server.start()
    try:
        client = McpHttpClient(
            _config(
                server.url + "/mcp",
                headers={"X-Custom": "pool-header"},
                bearer_token="pool-secret",
            )
        )
        try:
            await client.initialize()
            await client.list_tools()
            result = await client.call_tool("echo_tool", {"text": "hi"})
            assert result["content"][0]["text"] == "ok:json"
            assert server.connections == 1
            assert len({item["connection_id"] for item in server.requests}) == 1
            assert all(
                item["headers"].get("authorization") == "Bearer pool-secret"
                for item in server.requests
            )
            assert all(item["headers"].get("x-custom") == "pool-header" for item in server.requests)
            assert all(
                item["headers"].get("connection") == "keep-alive" for item in server.requests
            )
            stats = client.http1_pool_stats
            assert stats["connections"] == 1
            assert stats["active_connections"] == 1
            assert stats["idle_connections"] == 1
            assert stats["reused"] >= 2
            assert client.http1_metadata["connections"] == 1
            caps = client.capabilities["mcp.http1"]
            assert caps["pool"]["connections"] == 1
            assert caps["max_connections"] == 4

            # Payload responses reuse the same socket.
            chunk_server = Http1TestServer()
            await chunk_server.start()
            try:
                chunk_client = McpHttpClient(_config(chunk_server.url + "/mcp?mode=chunked"))
                try:
                    await chunk_client.initialize()
                    await chunk_client.list_tools()
                    assert chunk_server.connections == 1
                    assert chunk_client.http1_pool_stats["reused"] >= 1
                finally:
                    await chunk_client.close()
            finally:
                await chunk_server.close()
        finally:
            await client.close()
        assert client.http1_pool_stats["active_connections"] == 0
        assert client.http1_pool_stats["closed_connections"] >= 1
        for _ in range(100):
            if server.active_connections == 0:
                break
            await asyncio.sleep(0.02)
        assert server.active_connections == 0
    finally:
        await server.close()


async def test_http1_pool_connection_close_noframing_and_sse_no_reuse() -> None:
    close_server = Http1TestServer()
    await close_server.start()
    try:
        client = McpHttpClient(_config(close_server.url + "/mcp?mode=close"))
        try:
            await client.initialize()
            await client.list_tools()
            await client.call_tool("echo_tool", {"text": "x"})
            assert close_server.connections == 4
            assert client.http1_pool_stats["connections"] == 4
            assert client.http1_pool_stats["reused"] == 0
            assert client.http1_pool_stats["active_connections"] == 0
        finally:
            await client.close()
    finally:
        await close_server.close()

    noframing_server = Http1TestServer()
    await noframing_server.start()
    try:
        client = McpHttpClient(_config(noframing_server.url + "/mcp?mode=noframing"))
        try:
            await client.initialize()
            await client.list_tools()
            assert noframing_server.connections == 3
            assert client.http1_pool_stats["connections"] == 3
            assert client.http1_pool_stats["reused"] == 0
        finally:
            await client.close()
    finally:
        await noframing_server.close()

    sse_server = Http1TestServer()
    await sse_server.start()
    try:
        client = McpHttpClient(_config(sse_server.url + "/mcp?mode=sse"))
        try:
            result = await client.request("tools/call", {"name": "echo_tool", "arguments": {}})
            assert result["content"][0]["text"] == "ok:sse"
            assert any(
                item.get("method") == "notifications/progress" for item in client.notifications
            )
            assert client.http1_pool_stats["active_connections"] == 0
            second = await client.request("tools/call", {"name": "echo_tool", "arguments": {}})
            assert second["content"][0]["text"] == "ok:sse"
            assert sse_server.connections == 2
            assert client.http1_pool_stats["reused"] == 0
        finally:
            await client.close()
    finally:
        await sse_server.close()


async def test_http1_pool_concurrent_max_connections_queue_and_wait() -> None:
    server = Http1TestServer()
    server.delay_s = 0.25
    await server.start()
    try:
        client = McpHttpClient(
            _config(
                server.url + "/mcp?mode=delay",
                http1_max_connections=2,
                timeout_s=5.0,
            )
        )
        try:
            results = await asyncio.gather(
                *[
                    client.request(
                        "tools/call",
                        {"name": "echo_tool", "arguments": {"text": str(i)}},
                    )
                    for i in range(4)
                ]
            )
            assert all(item["content"][0]["text"] == "ok:delay" for item in results)
            assert server.connections == 2
            assert server.max_active_requests <= 2
            stats = client.http1_pool_stats
            assert stats["connections"] == 2
            assert stats["active_connections"] == 2
            assert stats["reused"] >= 2
            assert stats["waited"] >= 2
            assert client.http1_metadata["waited"] >= 2
        finally:
            await client.close()

        timeout_server = Http1TestServer()
        timeout_server.delay_s = 0.5
        await timeout_server.start()
        try:
            timeout_client = McpHttpClient(
                _config(
                    timeout_server.url + "/mcp?mode=delay",
                    http1_max_connections=1,
                    timeout_s=3.0,
                )
            )
            first_task = asyncio.create_task(
                timeout_client.request(
                    "tools/call",
                    {"name": "echo_tool", "arguments": {"text": "first"}},
                )
            )
            for _ in range(100):
                if timeout_server.active_requests == 1:
                    break
                await asyncio.sleep(0.01)
            assert timeout_server.active_requests == 1
            with pytest.raises(McpTimeoutError):
                await timeout_client.request(
                    "tools/call",
                    {"name": "echo_tool", "arguments": {"text": "queued"}},
                    timeout_s=0.1,
                )
            assert timeout_client.http1_pool_stats["waited"] >= 1
            assert not any(
                isinstance(item["body"], dict)
                and item["body"].get("params", {}).get("arguments", {}).get("text") == "queued"
                for item in timeout_server.requests
            )
            with pytest.raises((McpTimeoutError, Exception)):
                await first_task
            await timeout_client.close()
        finally:
            await timeout_server.close()
    finally:
        await server.close()


async def test_http1_pool_idle_timeout_reconnect_redirect_and_restart() -> None:
    server = Http1TestServer()
    await server.start()
    try:
        client = McpHttpClient(
            _config(
                server.url + "/mcp",
                http1_idle_timeout=0.12,
                http1_max_connections=2,
            )
        )
        try:
            await client.request("tools/call", {"name": "echo_tool", "arguments": {}})
            assert client.http1_pool_stats["active_connections"] == 1
            assert client.http1_pool_stats["idle_connections"] == 1
            for _ in range(150):
                if client.http1_pool_stats["active_connections"] == 0:
                    break
                await asyncio.sleep(0.02)
            assert client.http1_pool_stats["active_connections"] == 0
            assert client.http1_pool_stats["idle_closed"] >= 1
            assert client.http1_metadata["idle_timeout"] == 0.12
            for _ in range(100):
                if server.active_connections == 0:
                    break
                await asyncio.sleep(0.02)
            assert server.active_connections == 0
            await client.request("tools/call", {"name": "echo_tool", "arguments": {}})
            assert server.connections == 2
            assert client.http1_pool_stats["connections"] == 2
            assert client.http1_pool_stats["active_connections"] == 1
        finally:
            await client.close()

        redirect_target = Http1TestServer()
        await redirect_target.start()
        redirect_server = Http1TestServer()
        redirect_server.redirect_to = redirect_target.url + "/mcp"
        await redirect_server.start()
        try:
            redirect_client = McpHttpClient(_config(redirect_server.url + "/mcp?mode=redirect"))
            try:
                result = await redirect_client.request(
                    "tools/call", {"name": "echo_tool", "arguments": {}}
                )
                assert result["content"][0]["text"] == "ok:json"
                assert redirect_server.requests
                assert redirect_target.requests
                assert redirect_client.http1_pool_stats["active_connections"] == 1
            finally:
                await redirect_client.close()
        finally:
            await redirect_server.close()
            await redirect_target.close()

        restart_server = Http1TestServer()
        await restart_server.start()
        try:
            restart_client = McpHttpClient(_config(restart_server.url + "/mcp"))
            try:
                await restart_client.initialize()
                await restart_client.list_tools()
                assert restart_client.http1_pool_stats["connections"] == 1
                await restart_client.restart()
                assert restart_client.http1_pool_stats["active_connections"] == 1
                assert restart_client.http1_pool_stats["connections"] == 1
                await restart_client.list_tools()
                assert restart_client.http1_pool_stats["reused"] >= 1
            finally:
                await restart_client.close()
        finally:
            await restart_server.close()
    finally:
        await server.close()


async def test_http1_pool_timeout_closes_affected_connection_and_capabilities_metadata() -> None:
    server = Http1TestServer()
    server.delay_s = 0.5
    await server.start()
    try:
        client = McpHttpClient(_config(server.url + "/mcp?mode=delay", timeout_s=0.12))
        with pytest.raises(McpTimeoutError):
            await client.request(
                "tools/call",
                {"name": "echo_tool", "arguments": {"text": "slow"}},
            )
        assert client.closed is True
        assert client.failed is True
        assert client.http1_pool_stats["active_connections"] == 0
        assert client.http1_pool_stats["closed_connections"] >= 1
        for _ in range(150):
            if server.active_connections == 0:
                break
            await asyncio.sleep(0.02)
        assert server.active_connections == 0
        await client.close()
    finally:
        await server.close()

    # Tool metadata exposes safe mcp.http1 capability stats.
    meta_server = Http1TestServer()
    await meta_server.start()
    try:
        adapter = McpToolAdapter(
            [
                _config(
                    meta_server.url + "/mcp",
                    bearer_token="metadata-secret",
                    headers={"X-Custom": "metadata-header-secret"},
                )
            ]
        )
        await adapter.discover()
        spec = adapter.specs[0]
        caps = spec.metadata["capabilities"]["mcp.http1"]
        assert caps["max_connections"] == 4
        assert caps["pool"]["connections"] == 1
        assert "metadata-secret" not in json.dumps(spec.metadata)
        assert "metadata-header-secret" not in json.dumps(spec.metadata)
        await adapter.close()
    finally:
        await meta_server.close()


async def test_http1_pool_tls_through_proxy_connect_reuse_if_available(
    tmp_path: Path,
) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    tls_tests: Any = importlib.import_module("test_mcp_tls")
    proxy_tests: Any = importlib.import_module("test_mcp_proxy")
    generated = tls_tests._make_cert(tmp_path)  # noqa: SLF001
    if generated is None:
        pytest.skip("openssl unavailable for TLS proxy reuse test")
    cert, key = generated
    tls_server = tls_tests._start_tls_fake_server(cert, key)  # noqa: SLF001
    proxy_state: Any = proxy_tests._ProxyState()  # noqa: SLF001
    proxy: Any = proxy_tests._start_proxy(proxy_state)  # noqa: SLF001
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="h1-tls-proxy",
                transport="https",
                url=tls_server.base_url + "/mcp",
                ca_bundle=cert,
                proxy_url=proxy.url,
                http2="off",
                timeout_s=3.0,
            )
        )
        try:
            await client.initialize()
            await client.list_tools()
            result = await client.call_tool("echo_tool", {"text": "tls"})
            assert result["content"][0]["text"] == "echo: tls"
            assert len(proxy_state.connects) == 1
            assert client.http1_pool_stats["connections"] == 1
            assert client.http1_pool_stats["reused"] >= 2
            assert client.http1_pool_stats["active_connections"] == 1
        finally:
            await client.close()
    finally:
        proxy.stop()
        tls_server.stop()
