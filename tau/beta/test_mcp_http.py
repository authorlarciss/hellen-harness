"""tau/beta: MCP HTTP/Streamable HTTP transport per ADR-0006."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.mcp import (
    MCP_PROTOCOL_VERSION,
    McpHttpClient,
    McpHttpError,
    McpRpcError,
    McpServerConfig,
    McpServerNotAllowedError,
    McpTimeoutError,
    MCPToolAdapter,
    McpToolAdapter,
    normalize_mcp_name,
)
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    ToolCall,
    ToolContext,
    ToolRisk,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

sys.path.insert(0, str(Path(__file__).parent))
_fake_http = importlib.import_module("mcp_fake_http_server")
start_fake_http_server: Any = _fake_http.start_fake_http_server

NOW = datetime(2026, 1, 1, tzinfo=UTC)


class AllowGate:
    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        return True


def _tool(
    name: str,
    *,
    description: str = "http tool",
    call_mode: str = "echo",
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": True,
            "title": "untrusted title",
        },
        "callMode": call_mode,
    }


async def _wait_for(predicate: Any, *, timeout: float = 1.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return bool(predicate())


def test_mcp_http_server_config_validation_and_secret_repr() -> None:
    config = McpServerConfig(
        server_id="remote",
        transport="http",
        url="http://127.0.0.1:9999/mcp?token=query-secret",
        headers={"X-Test": "header-secret", "X-Other": "other"},
        bearer_token="bearer-secret",
        allowed=False,
        timeout_s=2.0,
        max_redirects=3,
    )
    assert config.is_http is True
    assert config.is_stdio is False
    assert config.transport == "http"
    assert config.url == "http://127.0.0.1:9999/mcp?token=query-secret"
    assert config.safe_url is not None
    assert "query-secret" not in config.safe_url
    assert "bearer-secret" not in repr(config)
    assert "header-secret" not in repr(config)
    assert "query-secret" not in repr(config)
    assert "<redacted>" in repr(config)

    mapped = McpServerConfig.from_mapping(
        {
            "name": "mapped",
            "transport": "https",
            "url": "https://example.com/mcp",
            "headers": {"Authorization": "Bearer mapped-secret"},
            "allowed": True,
        }
    )
    assert mapped.transport == "https"
    assert mapped.is_http is True
    assert mapped.allowed is True
    assert "mapped-secret" not in repr(mapped)
    inferred = McpServerConfig.from_mapping({"id": "inferred", "url": "https://example.com/mcp"})
    assert inferred.transport == "https"
    streamable = McpServerConfig.from_mapping(
        {"id": "stream", "transport": "streamable-http", "url": "http://127.0.0.1:1/mcp"}
    )
    assert streamable.transport == "http"

    with pytest.raises(ValueError, match="url"):
        McpServerConfig(server_id="x", transport="http")
    with pytest.raises(ValueError, match="command"):
        McpServerConfig(server_id="x", transport="stdio")
    with pytest.raises(ValueError, match="url requires"):
        McpServerConfig(server_id="x", command=["true"], url="http://example.com")
    with pytest.raises(ValueError, match="http"):
        McpServerConfig(server_id="x", transport="http", url="ftp://example.com/x")
    with pytest.raises(ValueError, match="https"):
        McpServerConfig(server_id="x", transport="https", url="http://example.com/x")
    with pytest.raises(ValueError, match="transport"):
        McpServerConfig(server_id="x", transport="carrier-pigeon", url="http://x")
    with pytest.raises(ValueError, match="header"):
        McpServerConfig(
            server_id="x",
            transport="http",
            url="http://example.com/x",
            headers={"X-Bad": "a\r\nb"},
        )
    with pytest.raises(ValueError, match="bearer"):
        McpServerConfig(
            server_id="x",
            transport="http",
            url="http://example.com/x",
            bearer_token="a\nb",
        )
    with pytest.raises(ValueError, match="redirects"):
        McpServerConfig(
            server_id="x",
            transport="http",
            url="http://example.com/x",
            max_redirects=-1,
        )
    with pytest.raises(ValueError, match="http"):
        McpHttpClient(McpServerConfig(server_id="stdio", command=["true"]))
    assert normalize_mcp_name("HTTP_Server", "Echo_Tool") == "mcp.http-server.echo-tool"


async def test_mcp_http_client_jsonrpc_session_headers_and_close() -> None:
    server = start_fake_http_server(
        tools=[_tool("echo_tool"), _tool("json_tool", call_mode="json")],
        require_session=True,
    )
    try:
        config = McpServerConfig(
            server_id="http-server",
            transport="http",
            url=server.url,
            headers={"X-Custom": "yes"},
            bearer_token="bearer-secret",
            timeout_s=2.0,
        )
        client = McpHttpClient(config)
        info = await client.initialize()
        assert info["protocolVersion"] == MCP_PROTOCOL_VERSION
        assert client.session_id == "sess-http-1"
        assert client.initialized is True
        assert client.server_info["name"] == "fake-http"
        assert client.instructions == "HTTP server instructions"
        assert client.is_running is True
        tools = await client.list_tools()
        assert [item["name"] for item in tools] == ["echo_tool", "json_tool"]
        echo = await client.call_tool("echo_tool", {"text": "hi"})
        assert echo["content"] == [{"type": "text", "text": "echo: hi"}]
        js = await client.call_tool("json_tool", {"text": "x"})
        assert js["structuredContent"] == {"ok": True, "echo": {"text": "x"}}

        initialize_request = next(
            item for item in server.state.requests if item["body"]["method"] == "initialize"
        )
        assert initialize_request["headers"].get("authorization") == "Bearer bearer-secret"
        assert initialize_request["headers"].get("x-custom") == "yes"
        assert "mcp-session-id" not in initialize_request["headers"]
        assert "text/event-stream" in initialize_request["headers"]["accept"]
        initialized_notice = next(
            item
            for item in server.state.requests
            if item["body"]["method"] == "notifications/initialized"
        )
        assert initialized_notice["headers"].get("mcp-session-id") == "sess-http-1"
        assert initialized_notice["headers"].get("mcp-protocol-version") == MCP_PROTOCOL_VERSION
        list_request = next(
            item for item in server.state.requests if item["body"]["method"] == "tools/list"
        )
        assert list_request["headers"].get("mcp-session-id") == "sess-http-1"
        assert list_request["headers"].get("mcp-protocol-version") == MCP_PROTOCOL_VERSION
        call_request = next(
            item for item in server.state.requests if item["body"]["method"] == "tools/call"
        )
        assert call_request["body"]["params"] == {
            "name": "echo_tool",
            "arguments": {"text": "hi"},
        }
        await client.close()
        assert client.closed is True
        assert client.initialized is False
        assert client.session_id is None
        assert server.state.deleted_sessions == ["sess-http-1"]
        delete_request = next(item for item in server.state.requests if item["method"] == "DELETE")
        assert delete_request["headers"].get("mcp-session-id") == "sess-http-1"
        await client.close()
        with pytest.raises(Exception, match="closed"):
            await client.request("tools/list")
    finally:
        server.stop()


async def test_mcp_http_client_sse_rpc_error_http_error_and_redirects() -> None:
    server = start_fake_http_server(
        tools=[
            _tool("echo_tool", call_mode="sse"),
            _tool("rpc_error_tool", call_mode="rpc_error"),
            _tool("is_error_tool", call_mode="is_error"),
        ],
        sse=True,
        require_session=True,
    )
    try:
        config = McpServerConfig(
            server_id="sse-server",
            transport="http",
            url=server.url,
            bearer_token="secret-token",
            timeout_s=2.0,
        )
        client = McpHttpClient(config)
        info = await client.initialize()
        assert info["serverInfo"]["name"] == "fake-http"
        assert client.session_id == "sess-http-1"
        tools = await client.list_tools()
        assert len(tools) == 3
        echo = await client.call_tool("echo_tool", {"text": "sse-hi"})
        assert echo["content"][0]["text"] == "echo: sse-hi"
        assert any(item.get("method") == "notifications/progress" for item in client.notifications)
        with pytest.raises(McpRpcError) as rpc_error:
            await client.call_tool("rpc_error_tool", {"text": "x"})
        assert rpc_error.value.code == -32000
        assert rpc_error.value.data == {"x": 1}
        assert "http rpc boom" in str(rpc_error.value)
        # Client remains usable after JSON-RPC error.
        echo2 = await client.call_tool("echo_tool", {"text": "again"})
        assert echo2["content"][0]["text"] == "echo: again"
        await client.close()
    finally:
        server.stop()

    error_server = start_fake_http_server(tools=[_tool("echo_tool")])
    try:
        error_config = McpServerConfig(
            server_id="error-server",
            transport="http",
            url=error_server.base_url + "/error",
            headers={"X-Secret": "header-secret"},
            bearer_token="bearer-secret",
            timeout_s=2.0,
        )
        error_client = McpHttpClient(error_config)
        with pytest.raises(McpHttpError) as http_error:
            await error_client.initialize()
        assert http_error.value.status_code == 500
        text = str(http_error.value)
        assert "500" in text
        assert "bearer-secret" not in text
        assert "header-secret" not in text
        assert "<redacted>" in text
        await error_client.close()

        redirect_config = McpServerConfig(
            server_id="redirect",
            transport="http",
            url=error_server.base_url + "/redirect",
            timeout_s=2.0,
        )
        redirect_client = McpHttpClient(redirect_config)
        await redirect_client.initialize()
        assert any(item["path"] == "/redirect" for item in error_server.state.requests)
        assert any(item["path"] == "/mcp" for item in error_server.state.requests)
        await redirect_client.close()

        loop_config = McpServerConfig(
            server_id="loop",
            transport="http",
            url=error_server.base_url + "/redirect-loop",
            timeout_s=2.0,
            max_redirects=2,
        )
        loop_client = McpHttpClient(loop_config)
        with pytest.raises(McpHttpError, match="redirect limit") as loop_error:
            await loop_client.initialize()
        assert loop_error.value.status_code == 302
        await loop_client.close()
    finally:
        error_server.stop()


async def test_mcp_http_client_timeout_cancel_and_invalid_response() -> None:
    server = start_fake_http_server(
        tools=[_tool("slow_tool", call_mode="slow")],
        slow_delay_s=0.5,
    )
    try:
        timeout_config = McpServerConfig(
            server_id="timeout-server",
            transport="http",
            url=server.url,
            timeout_s=0.1,
        )
        client = McpHttpClient(timeout_config)
        await client.initialize()
        with pytest.raises(McpTimeoutError, match="timed out") as timeout_error:
            await client.call_tool("slow_tool", {"text": "slow"})
        assert "tools/call" in str(timeout_error.value)
        assert client.closed is True
        assert client.failed is True
        assert await _wait_for(
            lambda: any(item.get("reason") == "timeout" for item in server.state.cancelled)
        )
        await client.close()

        cancel_config = McpServerConfig(
            server_id="cancel-server",
            transport="http",
            url=server.url,
            timeout_s=5.0,
        )
        cancel_client = McpHttpClient(cancel_config)
        await cancel_client.initialize()
        task = asyncio.create_task(cancel_client.call_tool("slow_tool", {"text": "cancel"}))
        assert await _wait_for(
            lambda: (
                sum(
                    1
                    for item in server.state.requests
                    if isinstance(item.get("body"), dict)
                    and item["body"].get("method") == "tools/call"
                )
                >= 2
            )
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancel_client.closed is True
        assert await _wait_for(
            lambda: any(item.get("reason") == "cancelled" for item in server.state.cancelled)
        )
        await cancel_client.close()
    finally:
        server.stop()

    # Invalid non-JSON response should be a protocol error, not hang.
    invalid_server = start_fake_http_server(tools=[_tool("echo_tool")])
    try:
        # /error returns text/plain 500; unknown path 404 covers HTTP errors.
        bad_config = McpServerConfig(
            server_id="bad",
            transport="http",
            url=invalid_server.base_url + "/missing",
            timeout_s=1.0,
        )
        bad_client = McpHttpClient(bad_config)
        with pytest.raises(McpHttpError) as bad_error:
            await bad_client.initialize()
        assert bad_error.value.status_code == 404
        await bad_client.close()
    finally:
        invalid_server.stop()


async def test_mcp_http_adapter_discovery_allowlist_approval_metadata_redaction() -> None:
    secret_token = "bearer-secret"
    header_secret = "header-secret-value"
    server = start_fake_http_server(
        tools=[
            _tool("Echo_Tool", description=f"echo description {secret_token}"),
            _tool("json_tool", call_mode="json"),
        ],
        instructions=f"untrusted instructions with {secret_token}",
        server_info={
            "name": "http-srv",
            "version": "1.0",
            "token": "server-token",
            "nested": {"api_key": "nested-secret"},
        },
        require_session=True,
    )
    try:
        config = McpServerConfig(
            server_id="HTTP_Srv",
            transport="http",
            url=server.url + "?token=query-secret",
            headers={"X-Custom": header_secret},
            bearer_token=secret_token,
            timeout_s=2.0,
            allowed=True,
        )
        adapter = MCPToolAdapter([config], allowed_servers={"HTTP_Srv"})
        specs = await adapter.discover()
        try:
            assert len(specs) == 2
            echo_spec = next(spec for spec in specs if spec.name.endswith("echo-tool"))
            assert echo_spec.name == "mcp.http-srv.echo-tool"
            assert echo_spec.risk is ToolRisk.EXECUTE
            assert echo_spec.requires_approval is True
            assert echo_spec.scopes == ("mcp.http-srv",)
            assert echo_spec.input_schema["required"] == ["text"]
            metadata = echo_spec.metadata
            assert metadata["mcp"] is True
            assert metadata["untrusted"] is True
            assert metadata["trusted"] is False
            assert metadata["transport"] == "http"
            assert metadata["original_server"] == "HTTP_Srv"
            assert metadata["original_tool"] == "Echo_Tool"
            assert "<redacted>" in str(metadata["url"])
            metadata_json = json.dumps(metadata, default=str)
            assert secret_token not in metadata_json
            assert header_secret not in metadata_json
            assert "query-secret" not in metadata_json
            assert metadata["server_info"]["token"] == "<redacted>"
            assert metadata["server_info"]["nested"]["api_key"] == "<redacted>"
            assert metadata["instructions"] is not None
            assert "<redacted>" in metadata["instructions"]
            assert secret_token not in metadata["instructions"]
            assert secret_token not in echo_spec.description
            assert adapter.instructions["HTTP_Srv"] == metadata["instructions"]

            registry = ToolRegistry(mcp_adapters=[adapter])
            dispatcher = ToolDispatcher(registry, approval_gate=AllowGate())
            ctx = ToolContext(scopes=frozenset({"mcp.http-srv"}))
            with pytest.raises(ApprovalRequiredError):
                await ToolDispatcher(registry).execute(
                    ToolCall(
                        id="c1",
                        name=echo_spec.name,
                        arguments={"text": "hi"},
                    ),
                    ctx,
                )
            result = await dispatcher.execute(
                ToolCall(
                    id="c2",
                    name=echo_spec.name,
                    arguments={"text": "hi"},
                ),
                ctx,
            )
            assert result.ok is True
            assert result.output["text"] == "echo: hi"
            call_request = next(
                item for item in server.state.requests if item["body"]["method"] == "tools/call"
            )
            assert call_request["headers"].get("authorization") == f"Bearer {secret_token}"
            assert call_request["headers"].get("x-custom") == header_secret
            assert call_request["headers"].get("mcp-session-id") == "sess-http-1"
        finally:
            await adapter.close()
        assert server.state.deleted_sessions == ["sess-http-1"]

        # Allowlist denies before any HTTP request is made.
        denied_server = start_fake_http_server(tools=[_tool("x")])
        try:
            denied = McpServerConfig(
                server_id="denied",
                transport="http",
                url=denied_server.url,
            )
            denied_adapter = MCPToolAdapter([denied], allowed_servers={"other"})
            with pytest.raises(McpServerNotAllowedError):
                await denied_adapter.discover()
            assert denied_server.state.requests == []
            disabled = McpServerConfig(
                server_id="disabled",
                transport="http",
                url=denied_server.url,
                allowed=False,
            )
            with pytest.raises(McpServerNotAllowedError):
                await MCPToolAdapter([disabled]).discover()
            assert denied_server.state.requests == []
        finally:
            denied_server.stop()
    finally:
        server.stop()


async def test_mcp_adapter_mixed_http_and_stdio_configs(tmp_path: Path) -> None:
    http_server = start_fake_http_server(tools=[_tool("http_tool")])
    stdio_spec = tmp_path / "stdio.json"
    stdio_spec.write_text(
        json.dumps(
            {
                "serverInfo": "stdio",
                "tools": [_tool("stdio_tool")],
            }
        ),
        encoding="utf-8",
    )
    stdio_config = McpServerConfig(
        server_id="stdio_srv",
        command=[
            sys.executable,
            str(Path(__file__).with_name("mcp_fake_server.py")),
            "",
            str(stdio_spec),
        ],
        timeout_s=5.0,
    )
    http_config = McpServerConfig(
        server_id="http_srv",
        transport="http",
        url=http_server.url,
        timeout_s=2.0,
    )
    adapter = McpToolAdapter([stdio_config, http_config])
    try:
        specs = await adapter.discover()
        names = {spec.name for spec in specs}
        assert names == {"mcp.stdio-srv.stdio-tool", "mcp.http-srv.http-tool"}
        by_name = {spec.name: spec for spec in specs}
        assert by_name["mcp.stdio-srv.stdio-tool"].metadata["transport"] == "stdio"
        assert by_name["mcp.http-srv.http-tool"].metadata["transport"] == "http"
        registry = ToolRegistry(mcp_adapters=[adapter])
        dispatcher = ToolDispatcher(registry, approval_gate=AllowGate())
        stdio_ctx = ToolContext(scopes=frozenset({"mcp.stdio-srv"}))
        http_ctx = ToolContext(scopes=frozenset({"mcp.http-srv"}))
        stdio_result = await dispatcher.execute(
            ToolCall(
                id="mixed-1",
                name="mcp.stdio-srv.stdio-tool",
                arguments={"text": "stdio"},
            ),
            stdio_ctx,
        )
        http_result = await dispatcher.execute(
            ToolCall(
                id="mixed-2",
                name="mcp.http-srv.http-tool",
                arguments={"text": "http"},
            ),
            http_ctx,
        )
        assert stdio_result.ok is True
        assert http_result.ok is True
        assert stdio_result.output["text"] == "echo: stdio"
        assert http_result.output["text"] == "echo: http"
    finally:
        await adapter.close()
        http_server.stop()
