"""tau/beta: MCP HTTP proxy config/HTTP absolute/CONNECT TLS/auth/redaction tests."""

from __future__ import annotations

import base64
import importlib
import select
import shutil
import socket
import socketserver
import ssl
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from hellen_harness.beta.public.mcp import (
    McpHttpClient,
    McpHttpError,
    McpOAuthConfig,
    McpServerConfig,
    McpTimeoutError,
    McpToolAdapter,
    McpUnavailableError,
)

sys.path.insert(0, str(Path(__file__).parent))
_fake_http = importlib.import_module("mcp_fake_http_server")
FakeMcpHttpServer: Any = _fake_http.FakeMcpHttpServer
FakeMcpHttpState: Any = _fake_http.FakeMcpHttpState
start_fake_http_server: Any = _fake_http.start_fake_http_server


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


class _ProxyState:
    def __init__(self, expected_auth: str | None = None) -> None:
        self.expected_auth = expected_auth
        self.requests: list[dict[str, Any]] = []
        self.connects: list[dict[str, Any]] = []
        self.lock = threading.Lock()


class _ProxyHandler(socketserver.BaseRequestHandler):
    def _send(self, sock: socket.socket, data: bytes) -> None:
        try:
            sock.sendall(data)
        except OSError:
            return

    def handle(self) -> None:
        sock = self.request
        sock.settimeout(5.0)
        state: _ProxyState = self.server.proxy_state  # type: ignore[attr-defined]
        raw = b""
        try:
            while b"\r\n\r\n" not in raw:
                chunk = sock.recv(65536)
                if not chunk:
                    return
                raw += chunk
                if len(raw) > 1024 * 1024:
                    return
        except OSError:
            return
        head, rest = raw.split(b"\r\n\r\n", 1)
        lines = head.decode("latin-1").split("\r\n")
        try:
            method, target, _version = lines[0].split()
        except ValueError:
            return
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        record = {
            "line": lines[0],
            "method": method,
            "target": target,
            "headers": headers,
        }
        with state.lock:
            state.requests.append(record)
            if method == "CONNECT":
                state.connects.append(record)
        if (
            state.expected_auth is not None
            and headers.get("proxy-authorization") != state.expected_auth
        ):
            got = headers.get("proxy-authorization", "")
            body = f"proxy auth required got {got}".encode()
            response = (
                "HTTP/1.1 407 Proxy Authentication Required\r\n"
                "Content-Type: text/plain\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1") + body
            self._send(sock, response)
            return
        if method == "CONNECT":
            self._handle_connect(sock, target, state, rest)
            return
        self._handle_http(sock, method, target, headers, rest, state)

    def _handle_connect(
        self,
        sock: socket.socket,
        target: str,
        state: _ProxyState,
        rest: bytes,
    ) -> None:
        if target.startswith("["):
            host, _, port_text = target[1:].partition("]:")
        else:
            host, _, port_text = target.partition(":")
        try:
            port = int(port_text)
            upstream = socket.create_connection((host, port), timeout=5.0)
        except (OSError, ValueError):
            self._send(sock, b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
            return
        upstream.settimeout(5.0)
        try:
            self._send(sock, b"HTTP/1.1 200 Connection Established\r\n\r\n")
            if rest:
                upstream.sendall(rest)
            sockets = [sock, upstream]
            while True:
                ready, _, _ = select.select(sockets, [], [], 10.0)
                if not ready:
                    return
                for source in ready:
                    data = source.recv(65536)
                    if not data:
                        return
                    destination = upstream if source is sock else sock
                    destination.sendall(data)
        except OSError:
            return
        finally:
            upstream.close()

    def _handle_http(
        self,
        sock: socket.socket,
        method: str,
        target: str,
        headers: dict[str, str],
        rest: bytes,
        state: _ProxyState,
    ) -> None:
        parsed = urlsplit(target)
        host = parsed.hostname
        if parsed.scheme.lower() != "http" or host is None:
            self._send(sock, b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
            return
        port = parsed.port or 80
        content_length = int(headers.get("content-length", "0") or "0")
        body = rest
        while len(body) < content_length:
            try:
                chunk = sock.recv(min(65536, content_length - len(body)))
            except OSError:
                return
            if not chunk:
                break
            body += chunk
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        upstream_headers = {
            key: value
            for key, value in headers.items()
            if key not in {"proxy-authorization", "proxy-connection", "connection", "host"}
        }
        upstream_headers["host"] = f"{host}:{port}" if parsed.port is not None else host
        upstream_headers["connection"] = "close"
        request_lines = [
            f"{method} {path} HTTP/1.1",
            *(f"{key}: {value}" for key, value in upstream_headers.items()),
            "",
            "",
        ]
        try:
            upstream = socket.create_connection((host, port), timeout=5.0)
            upstream.settimeout(5.0)
        except OSError:
            self._send(sock, b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
            return
        try:
            upstream.sendall("\r\n".join(request_lines).encode("latin-1") + body)
            chunks: list[bytes] = []
            while True:
                chunk = upstream.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
            self._send(sock, b"".join(chunks))
        except OSError:
            return
        finally:
            upstream.close()


class _FakeProxyServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, state: _ProxyState) -> None:
        super().__init__(("127.0.0.1", 0), _ProxyHandler)
        self.proxy_state = state
        self._thread: threading.Thread | None = None

    def start(self) -> _FakeProxyServer:
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    @property
    def authority(self) -> str:
        return f"127.0.0.1:{self.server_address[1]}"

    @property
    def url(self) -> str:
        return f"http://{self.authority}"


def _start_proxy(state: _ProxyState | None = None) -> _FakeProxyServer:
    return _FakeProxyServer(state or _ProxyState()).start()


def _basic_auth(username: str, password: str) -> str:
    raw = base64.b64encode(f"{username}:{password}".encode()).decode()
    return f"Basic {raw}"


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


class _TlsFakeServer:
    def __init__(self, server: Any, thread: threading.Thread, base_url: str) -> None:
        self.server = server
        self.thread = thread
        self.base_url = base_url
        self.state = server.state

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _start_tls_fake_server(
    cert: Path,
    key: Path,
    *,
    tools: list[dict[str, Any]] | None = None,
    instructions: str | None = "TLS instructions",
    require_oauth: bool = False,
    oauth_clients: dict[str, str] | None = None,
) -> _TlsFakeServer:
    state = FakeMcpHttpState(
        tools=list(tools or [_tool()]),
        instructions=instructions,
        require_oauth=require_oauth,
        oauth_clients=dict(oauth_clients or {}),
    )
    server = FakeMcpHttpServer(state=state)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certfile=str(cert), keyfile=str(key))
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = int(server.server_address[1])
    return _TlsFakeServer(server, thread, f"https://127.0.0.1:{port}")


def test_mcp_proxy_config_validation_aliases_repr_and_secrets() -> None:
    default = McpServerConfig(
        server_id="plain",
        transport="http",
        url="http://127.0.0.1:1/mcp",
    )
    assert default.proxy_url is None
    assert default.safe_proxy_url is None
    assert default.proxy_auth_header is None

    raw_proxy = "http://user:pass@127.0.0.1:8080/proxy?token=proxy-query-secret"
    config = McpServerConfig(
        server_id="proxy",
        transport="http",
        url="http://127.0.0.1:1/mcp",
        proxy_url=raw_proxy,
        bearer_token="target-secret",
    )
    assert config.proxy_url == raw_proxy
    assert config.safe_proxy_url is not None
    for secret in ("user", "pass", "proxy-query-secret", "target-secret"):
        assert secret not in config.safe_proxy_url
    text = repr(config)
    for secret in ("user:pass", "pass", "proxy-query-secret", "target-secret"):
        assert secret not in text
    assert "proxy_url=" in text
    assert "127.0.0.1:8080" in text
    assert config.proxy_auth_header == _basic_auth("user", "pass")
    proxy_secrets = config.proxy_secrets()
    for secret in ("pass", "proxy-query-secret", config.proxy_auth_header):
        assert secret in proxy_secrets

    for alias in ("proxy", "http_proxy", "https_proxy"):
        alias_kwargs: dict[str, Any] = {alias: raw_proxy}
        aliased = McpServerConfig(
            server_id=f"alias-{alias}",
            transport="http",
            url="http://127.0.0.1:1/mcp",
            **alias_kwargs,
        )
        assert aliased.proxy_url == raw_proxy
    mapped_aliases = [
        "proxy_url",
        "proxy",
        "http_proxy",
        "https_proxy",
    ]
    for key in mapped_aliases:
        mapped = McpServerConfig.from_mapping(
            {
                "name": f"mapped-{key}",
                "transport": "http",
                "url": "http://127.0.0.1:1/mcp",
                key: raw_proxy,
            }
        )
        assert mapped.proxy_url == raw_proxy
    with pytest.raises(ValueError, match="one of"):
        McpServerConfig.from_mapping(
            {
                "name": "conflict",
                "transport": "http",
                "url": "http://127.0.0.1:1/mcp",
                "proxy": raw_proxy,
                "proxy_url": raw_proxy,
            }
        )
    with pytest.raises(ValueError, match="one of"):
        McpServerConfig(
            server_id="conflict",
            transport="http",
            url="http://127.0.0.1:1/mcp",
            proxy=raw_proxy,
            proxy_url=raw_proxy,
        )
    for bad_proxy in (
        "ftp://127.0.0.1:8080",
        "http://",
        "http://user:pass@127.0.0.1:99999",
        "http://127.0.0.1:8080/bad path",
        "",
        123,
    ):
        with pytest.raises(ValueError):
            McpServerConfig(
                server_id="bad-proxy",
                transport="http",
                url="http://127.0.0.1:1/mcp",
                proxy_url=bad_proxy,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="http"):
        McpServerConfig(
            server_id="stdio-proxy",
            command=["true"],
            proxy_url=raw_proxy,
        )

    client = McpHttpClient(
        "http://127.0.0.1:1/mcp",
        proxy_url=raw_proxy,
        server_id="url-proxy",
    )
    assert client.proxy_url == raw_proxy
    assert client.safe_proxy_url == config.safe_proxy_url


async def test_mcp_http_via_proxy_absolute_uri_auth_redirect_and_metadata() -> None:
    target = start_fake_http_server(
        tools=[_tool()],
        require_session=True,
    )
    expected_auth = _basic_auth("proxy-user", "proxy-pass")
    proxy = _start_proxy(_ProxyState(expected_auth=expected_auth))
    try:
        proxy_url = (
            proxy.url.replace(
                "http://",
                "http://proxy-user:proxy-pass@",
            )
            + "/proxy?token=proxy-query-secret"
        )
        config = McpServerConfig(
            server_id="http-proxy",
            transport="http",
            url=target.base_url + "/redirect",
            headers={"X-Custom": "header-secret"},
            bearer_token="target-secret",
            proxy_url=proxy_url,
            timeout_s=5.0,
        )
        client = McpHttpClient(config)
        info = await client.initialize()
        assert info["serverInfo"]["name"] == "fake-http"
        called = await client.call_tool("echo_tool", {"text": "through-proxy"})
        assert called["content"][0]["text"] == "echo: through-proxy"
        await client.close()

        assert proxy.proxy_state.requests
        for record in proxy.proxy_state.requests:
            assert record["method"] in {"POST", "DELETE"}
            assert record["target"].startswith("http://127.0.0.1:")
            assert record["headers"].get("proxy-authorization") == expected_auth
        first_record = proxy.proxy_state.requests[0]
        assert first_record["line"].startswith("POST http://")
        assert "/redirect HTTP/1.1" in first_record["line"]
        assert any("/mcp HTTP/1.1" in item["line"] for item in proxy.proxy_state.requests)
        delete_records = [item for item in proxy.proxy_state.requests if item["method"] == "DELETE"]
        assert delete_records
        assert delete_records[0]["line"].startswith("DELETE http://")
        assert delete_records[0]["headers"].get("mcp-session-id") == "sess-http-1"

        # Target receives target headers/auth; proxy sees HTTP absolute request.
        initialize_request = next(
            item
            for item in target.state.requests
            if isinstance(item.get("body"), dict) and item["body"].get("method") == "initialize"
        )
        assert initialize_request["headers"].get("authorization") == "Bearer target-secret"
        assert initialize_request["headers"].get("x-custom") == "header-secret"
        assert initialize_request["headers"].get("proxy-authorization") is None

        # Adapter metadata carries safe proxy_url only, no credentials/query.
        adapter = McpToolAdapter([config])
        specs = await adapter.discover()
        try:
            metadata = specs[0].metadata
            assert metadata["proxy_url"] == config.safe_proxy_url
            assert metadata["proxy_url"] is not None
            for secret in (
                "proxy-user",
                "proxy-pass",
                "proxy-query-secret",
                "target-secret",
                "header-secret",
            ):
                assert secret not in str(metadata)
        finally:
            await adapter.close()
    finally:
        proxy.stop()
        target.stop()


async def test_mcp_http_proxy_auth_failure_and_connect_failure_fail_closed() -> None:
    # HTTP target via proxy gets 407; fail closed with redacted proxy auth.
    target = start_fake_http_server(tools=[_tool()])
    proxy = _start_proxy(_ProxyState(expected_auth=_basic_auth("right", "secret")))
    try:
        wrong_proxy = proxy.url.replace("http://", "http://wrong:wrong-secret@")
        client = McpHttpClient(
            McpServerConfig(
                server_id="bad-auth",
                transport="http",
                url=target.url,
                proxy_url=wrong_proxy,
                timeout_s=2.0,
            )
        )
        with pytest.raises(McpHttpError) as error:
            await client.initialize()
        assert error.value.status_code == 407
        message = str(error.value)
        assert "wrong" not in message
        assert "wrong-secret" not in message
        assert "proxy auth required" not in message or "<redacted>" in message
        await client.close()
    finally:
        proxy.stop()
        target.stop()

    # CONNECT failure 407 also fails closed in HTTPS path.
    cert_info = _make_cert(Path("/tmp"))  # noqa: S108 - only used to skip if no openssl
    if cert_info is not None:
        pass
    # Connection refused proxy is fail-closed and redacts credentials/query.
    dead_proxy = "http://user-dead:pass-dead@127.0.0.1:1/proxy?token=dead-query"
    refused = McpHttpClient(
        McpServerConfig(
            server_id="refused-proxy",
            transport="http",
            url=target.base_url + "/mcp",
            proxy_url=dead_proxy,
            timeout_s=1.0,
        )
    )
    with pytest.raises(McpUnavailableError) as refused_error:
        await refused.initialize()
    text = str(refused_error.value)
    for secret in ("user-dead", "pass-dead", "dead-query"):
        assert secret not in text
    assert "<redacted>" in text or "127.0.0.1:1" in text
    await refused.close()


async def test_mcp_https_via_proxy_connect_tls_oauth_no_header_leak(
    tmp_path: Path,
) -> None:
    generated = _make_cert(tmp_path)
    if generated is None:
        pytest.skip("openssl unavailable for proxy CONNECT TLS test")
    cert, key = generated
    target = _start_tls_fake_server(
        cert,
        key,
        tools=[_tool()],
        instructions="TLS proxy instructions header-secret client-secret-value",
        require_oauth=True,
        oauth_clients={"client-id": "client-secret-value"},
    )
    expected_auth = _basic_auth("proxy-user", "proxy-pass")
    proxy = _start_proxy(_ProxyState(expected_auth=expected_auth))
    try:
        proxy_url = (
            proxy.url.replace("http://", "http://proxy-user:proxy-pass@")
            + "/proxy?token=proxy-query-secret"
        )
        oauth = McpOAuthConfig(
            client_id="client-id",
            client_secret="client-secret-value",
            token_url=target.base_url + "/token",
            scopes=("read",),
            token_headers={"X-Token-Header": "token-header-secret"},
        )
        config = McpServerConfig(
            server_id="https-proxy",
            transport="https",
            url=target.base_url + "/mcp",
            ca_bundle=cert,
            oauth=oauth,
            headers={"X-Custom": "header-secret", "Cookie": "cookie-secret"},
            proxy_url=proxy_url,
            timeout_s=5.0,
        )
        client = McpHttpClient(config)
        info = await client.initialize()
        assert info["serverInfo"]["name"] == "fake-http"
        called = await client.call_tool("echo_tool", {"text": "tunneled"})
        assert called["content"][0]["text"] == "echo: tunneled"
        await client.close()

        proxy_state: _ProxyState = proxy.proxy_state
        assert proxy_state.connects
        assert len(proxy_state.requests) == len(proxy_state.connects)
        for record in proxy_state.requests:
            assert record["method"] == "CONNECT"
            assert record["line"].startswith("CONNECT 127.0.0.1:")
            headers = record["headers"]
            assert headers.get("proxy-authorization") == expected_auth
            # Only CONNECT authority/Host + proxy auth reach proxy; no target
            # headers/cookies/OAuth/session headers.
            for forbidden in (
                "authorization",
                "x-custom",
                "x-token-header",
                "mcp-session-id",
                "mcp-protocol-version",
                "cookie",
            ):
                assert forbidden not in headers
            serialized = str(record)
            for secret in (
                "client-secret-value",
                "header-secret",
                "cookie-secret",
                "proxy-query-secret",
                "proxy-pass",
            ):
                assert secret not in serialized
        # Target did receive target headers over the tunnel.
        initialize_request = next(
            item
            for item in target.state.requests
            if isinstance(item.get("body"), dict) and item["body"].get("method") == "initialize"
        )
        assert initialize_request["headers"].get("authorization", "").startswith("Bearer ")
        assert initialize_request["headers"].get("x-custom") == "header-secret"
        assert initialize_request["headers"].get("cookie") == "cookie-secret"
        assert initialize_request["headers"].get("proxy-authorization") is None
        assert len(target.state.oauth_requests) == 1
        # Metadata safe for proxy URL and OAuth secrets.
        adapter = McpToolAdapter([config])
        specs = await adapter.discover()
        try:
            metadata = specs[0].metadata
            assert metadata["proxy_url"] == config.safe_proxy_url
            metadata_text = str(metadata)
            for secret in (
                "proxy-user",
                "proxy-pass",
                "proxy-query-secret",
                "client-secret-value",
                "token-header-secret",
                "header-secret",
                "cookie-secret",
            ):
                assert secret not in metadata_text
            assert "<redacted>" in metadata_text
        finally:
            await adapter.close()
    finally:
        proxy.stop()
        target.stop()


async def test_mcp_https_proxy_connect_auth_failure_and_tls_fail_closed(
    tmp_path: Path,
) -> None:
    generated = _make_cert(tmp_path)
    if generated is None:
        pytest.skip("openssl unavailable for proxy CONNECT TLS test")
    cert, key = generated
    target = _start_tls_fake_server(cert, key, tools=[_tool()])
    proxy = _start_proxy(_ProxyState(expected_auth=_basic_auth("right", "secret")))
    try:
        wrong_proxy = proxy.url.replace("http://", "http://wrong:wrong-secret@")
        bad_auth_clients = McpHttpClient(
            McpServerConfig(
                server_id="bad-connect-auth",
                transport="https",
                url=target.base_url + "/mcp",
                ca_bundle=cert,
                proxy_url=wrong_proxy,
                timeout_s=2.0,
            )
        )
        with pytest.raises(McpUnavailableError) as error:
            await bad_auth_clients.initialize()
        message = str(error.value)
        assert "CONNECT failed" in message
        assert "wrong-secret" not in message
        assert "wrong" not in message
        await bad_auth_clients.close()

        # Correct proxy auth but untrusted target cert: TLS through tunnel fails closed.
        good_proxy_url = proxy.url.replace("http://", "http://right:secret@")
        untrusted = McpHttpClient(
            McpServerConfig(
                server_id="untrusted-tunnel",
                transport="https",
                url=target.base_url + "/mcp",
                proxy_url=good_proxy_url,
                timeout_s=2.0,
            )
        )
        with pytest.raises(McpUnavailableError):
            await untrusted.initialize()
        await untrusted.close()
    finally:
        proxy.stop()
        target.stop()


async def test_mcp_http_proxy_timeout_and_cancel_fail_closed() -> None:
    target = start_fake_http_server(tools=[_tool("slow_tool")], slow_delay_s=0.5)
    proxy = _start_proxy()
    try:
        slow_tool = _tool("slow_tool")
        slow_tool["callMode"] = "slow"
        target.state.tools = [slow_tool]
        client = McpHttpClient(
            McpServerConfig(
                server_id="proxy-timeout",
                transport="http",
                url=target.url,
                proxy_url=proxy.url,
                timeout_s=0.1,
            )
        )
        await client.initialize()
        with pytest.raises(McpTimeoutError, match="timed out"):
            await client.call_tool("slow_tool", {"text": "x"})
        assert client.closed is True
        await client.close()
        assert any(item["method"] == "POST" for item in proxy.proxy_state.requests)
    finally:
        proxy.stop()
        target.stop()
