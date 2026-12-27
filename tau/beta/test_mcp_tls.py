"""tau/beta: MCP HTTP TLS ca_bundle/tls_verify config/client tests."""

from __future__ import annotations

import importlib
import shutil
import ssl
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.mcp import (
    McpHttpClient,
    McpOAuthConfig,
    McpServerConfig,
    McpToolAdapter,
    McpUnavailableError,
)

sys.path.insert(0, str(Path(__file__).parent))
_fake_http = importlib.import_module("mcp_fake_http_server")
FakeMcpHttpServer: Any = _fake_http.FakeMcpHttpServer
FakeMcpHttpState: Any = _fake_http.FakeMcpHttpState

TLS_WARNING = "tls_verify=False"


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


def test_mcp_tls_config_validation_repr_mapping_and_client_properties(
    tmp_path: Path,
) -> None:
    default = McpServerConfig(
        server_id="plain",
        transport="http",
        url="http://127.0.0.1:1/mcp",
    )
    assert default.tls_verify is True
    assert default.ca_bundle is None

    ca = tmp_path / "ca.pem"
    ca.write_text("dummy-ca", encoding="utf-8")
    with pytest.warns(RuntimeWarning, match=TLS_WARNING):
        insecure = McpServerConfig(
            server_id="insecure",
            transport="https",
            url="https://example.com/mcp?token=url-secret",
            bearer_token="bearer-secret",
            oauth=None,
            ca_bundle=str(ca),
            tls_verify=False,
        )
    assert insecure.tls_verify is False
    assert insecure.ca_bundle == ca
    text = repr(insecure)
    assert "tls_verify=False" in text
    assert str(ca) in text
    assert "bearer-secret" not in text
    assert "url-secret" not in text

    mapped = McpServerConfig.from_mapping(
        {
            "name": "mapped-tls",
            "transport": "https",
            "url": "https://example.com/mcp",
            "ca_bundle": str(ca),
            "tls_verify": True,
        }
    )
    assert mapped.ca_bundle == ca
    assert mapped.tls_verify is True

    for kwargs in (
        {"tls_verify": "false"},
        {"tls_verify": 0},
        {"ca_bundle": 123},
        {"ca_bundle": ""},
        {"ca_bundle": "bad\npath"},
    ):
        with pytest.raises(ValueError):
            McpServerConfig(
                server_id="bad-tls",
                transport="https",
                url="https://example.com/mcp",
                **kwargs,
            )

    with pytest.raises(ValueError, match="TLS options require http"):
        McpServerConfig(
            server_id="stdio-tls",
            command=["true"],
            ca_bundle=ca,
        )
    with pytest.raises(ValueError, match="TLS options require http"):
        McpServerConfig(
            server_id="stdio-tls-false",
            command=["true"],
            tls_verify=False,
        )

    with pytest.warns(RuntimeWarning, match=TLS_WARNING):
        client = McpHttpClient(
            "https://example.com/mcp",
            server_id="url-client",
            oauth_provider=None,
            ca_bundle=str(ca),
            tls_verify=False,
        )
    assert client.tls_verify is False
    assert client.ca_bundle == ca


def test_mcp_tls_ssl_context_unit_and_invalid_ca_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ca = tmp_path / "ca.pem"
    ca.write_text("dummy", encoding="utf-8")
    observed: dict[str, Any] = {}

    class FakeContext:
        def __init__(self) -> None:
            self.check_hostname = True
            self.verify_mode = ssl.CERT_REQUIRED

    def fake_create_default_context(*, cafile: str | None = None) -> FakeContext:
        observed["cafile"] = cafile
        return FakeContext()

    monkeypatch.setattr(ssl, "create_default_context", fake_create_default_context)
    client = McpHttpClient(
        McpServerConfig(
            server_id="unit",
            transport="https",
            url="https://example.com/mcp",
            ca_bundle=ca,
        )
    )
    context = client._ssl_context()
    assert observed["cafile"] == str(ca)
    assert context.check_hostname is True
    assert context.verify_mode == ssl.CERT_REQUIRED

    with pytest.warns(RuntimeWarning, match=TLS_WARNING):
        insecure_config = McpServerConfig(
            server_id="unit-insecure",
            transport="https",
            url="https://example.com/mcp",
            tls_verify=False,
        )
    observed.clear()
    with pytest.warns(RuntimeWarning, match=TLS_WARNING):
        insecure_client = McpHttpClient(insecure_config)
    insecure_context = insecure_client.build_ssl_context()
    assert observed["cafile"] is None
    assert insecure_context.check_hostname is False
    assert insecure_context.verify_mode == ssl.CERT_NONE

    # Invalid CA path/content fails closed with McpUnavailableError.
    monkeypatch.undo()
    missing_client = McpHttpClient(
        McpServerConfig(
            server_id="missing-ca",
            transport="https",
            url="https://example.com/mcp",
            ca_bundle=tmp_path / "missing-ca.pem",
            bearer_token="ca-secret",
        )
    )
    with pytest.raises(McpUnavailableError, match="CA bundle"):
        missing_client._build_ssl_context()

    garbage = tmp_path / "garbage-ca.pem"
    garbage.write_text("not a certificate", encoding="utf-8")
    invalid_client = McpHttpClient(
        McpServerConfig(
            server_id="invalid-ca",
            transport="https",
            url="https://example.com/mcp",
            ca_bundle=garbage,
            bearer_token="ca-secret",
        )
    )
    with pytest.raises(McpUnavailableError, match="CA bundle"):
        invalid_client._build_ssl_context()


async def test_mcp_tls_custom_ca_server_and_tls_verify_false(tmp_path: Path) -> None:
    generated = _make_cert(tmp_path)
    if generated is None:
        pytest.skip("openssl unavailable for TLS test")
    cert, key = generated
    server = _start_tls_fake_server(cert, key)
    try:
        url = server.base_url + "/mcp"
        client = McpHttpClient(
            McpServerConfig(
                server_id="tls-ca",
                transport="https",
                url=url,
                ca_bundle=cert,
                timeout_s=5.0,
            )
        )
        info = await client.initialize()
        assert info["serverInfo"]["name"] == "fake-http"
        called = await client.call_tool("echo_tool", {"text": "tls"})
        assert called["content"][0]["text"] == "echo: tls"
        await client.close()

        # Without custom CA, self-signed cert must fail closed.
        untrusted = McpHttpClient(
            McpServerConfig(
                server_id="tls-untrusted",
                transport="https",
                url=url,
                timeout_s=5.0,
            )
        )
        with pytest.raises(McpUnavailableError):
            await untrusted.initialize()
        await untrusted.close()

        # Invalid CA file fails closed even before any request.
        garbage = tmp_path / "garbage-ca.pem"
        garbage.write_text("not-a-ca", encoding="utf-8")
        invalid = McpHttpClient(
            McpServerConfig(
                server_id="tls-invalid-ca",
                transport="https",
                url=url,
                ca_bundle=garbage,
                timeout_s=5.0,
            )
        )
        with pytest.raises(McpUnavailableError, match="CA bundle"):
            await invalid.initialize()
        await invalid.close()

        # Explicit tls_verify=False opt-in bypasses verify and warns.
        with pytest.warns(RuntimeWarning, match=TLS_WARNING):
            insecure_config = McpServerConfig(
                server_id="tls-insecure",
                transport="https",
                url=url,
                tls_verify=False,
                timeout_s=5.0,
            )
        with pytest.warns(RuntimeWarning, match=TLS_WARNING):
            insecure = McpHttpClient(insecure_config)
        assert insecure.tls_verify is False
        info_insecure = await insecure.initialize()
        assert info_insecure["serverInfo"]["name"] == "fake-http"
        await insecure.close()
    finally:
        server.stop()


async def test_mcp_tls_metadata_redaction_and_oauth_https(tmp_path: Path) -> None:
    generated = _make_cert(tmp_path)
    if generated is None:
        pytest.skip("openssl unavailable for TLS test")
    cert, key = generated
    server = _start_tls_fake_server(
        cert,
        key,
        instructions="TLS instructions with tls-secret-value",
        require_oauth=True,
        oauth_clients={"client-id": "client-secret-value"},
    )
    try:
        oauth = McpOAuthConfig(
            client_id="client-id",
            client_secret="client-secret-value",
            token_url=server.base_url + "/token",
            scopes=("read",),
        )
        config = McpServerConfig(
            server_id="tls-oauth",
            transport="https",
            url=server.base_url + "/mcp",
            headers={"X-Custom": "tls-secret-value"},
            oauth=oauth,
            ca_bundle=cert,
            timeout_s=5.0,
        )
        assert config.tls_verify is True
        text = repr(config)
        assert "client-secret-value" not in text
        assert "tls-secret-value" not in text
        assert str(cert) in text

        adapter = McpToolAdapter([config])
        specs = await adapter.discover()
        try:
            assert len(specs) == 1
            metadata = specs[0].metadata
            assert metadata["tls_verify"] is True
            assert metadata["tls_insecure"] is False
            assert metadata["ca_bundle"] == str(cert)
            metadata_text = str(metadata)
            assert "client-secret-value" not in metadata_text
            assert "tls-secret-value" not in metadata_text
            assert "<redacted>" in metadata_text
            assert specs[0].description is not None
            assert "tls-secret-value" not in specs[0].description
        finally:
            await adapter.close()
    finally:
        server.stop()
