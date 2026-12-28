"""tau/beta: MCP HTTP SSE server-initiated JSON-RPC requests."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.mcp import (
    MCP_PROTOCOL_VERSION,
    McpHttpClient,
    McpRpcError,
    McpServerConfig,
    McpTimeoutError,
    MCPToolAdapter,
)

sys.path.insert(0, str(Path(__file__).parent))
_fake_http = importlib.import_module("mcp_fake_http_server")
start_fake_http_server: Any = _fake_http.start_fake_http_server


def _tool(name: str, *, server_requests: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    descriptor: dict[str, Any] = {
        "name": name,
        "description": "server request tool",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    }
    if server_requests is not None:
        descriptor["serverRequests"] = server_requests
    return descriptor


def _response_bodies(server: Any) -> list[dict[str, Any]]:
    return [dict(item["body"]) for item in server.state.server_responses]


async def test_mcp_http_sse_ping_auto_response_headers_and_notifications() -> None:
    server = start_fake_http_server(
        tools=[
            _tool(
                "ping_tool",
                server_requests=[
                    {
                        "jsonrpc": "2.0",
                        "id": "srv-ping-1",
                        "method": "ping",
                    }
                ],
            )
        ],
        require_session=True,
        sse=True,
    )
    try:
        config = McpServerConfig(
            server_id="srv-ping",
            transport="http",
            url=server.url,
            headers={"X-Custom": "yes"},
            bearer_token="bearer-secret",
            timeout_s=2.0,
        )
        client = McpHttpClient(config)
        await client.initialize()
        result = await client.call_tool("ping_tool", {"text": "hello"})
        assert result["content"][0]["text"] == "echo: hello"

        # Server ping is answered automatically with an empty result.
        assert len(client.server_requests) == 1
        record = client.server_requests[0]
        assert record["id"] == "srv-ping-1"
        assert record["method"] == "ping"
        assert record["result"] == {}
        assert record["error"] is None
        assert record["auto"] is True
        assert record["handled"] is True
        assert record["sent"] is True
        assert record["response_sent"] is True
        assert record["response_error"] is None
        assert client.server_request_errors == []

        responses = _response_bodies(server)
        assert responses == [
            {"jsonrpc": "2.0", "id": "srv-ping-1", "result": {}},
        ]
        response_request = server.state.server_responses[0]
        assert response_request["path"] == "/mcp"
        headers = response_request["headers"]
        assert headers.get("authorization") == "Bearer bearer-secret"
        assert headers.get("x-custom") == "yes"
        assert headers.get("mcp-session-id") == "sess-http-1"
        assert headers.get("mcp-protocol-version") == MCP_PROTOCOL_VERSION
        assert "application/json" in headers.get("content-type", "")

        # Regular SSE notifications still get collected.
        assert any(item.get("method") == "notifications/progress" for item in client.notifications)
        await client.close()
        assert client.closed is True
        # History survives close for diagnostics; no send errors occurred.
        assert len(client.server_requests) == 1
        assert client.server_request_errors == []
    finally:
        server.stop()


async def test_mcp_http_sse_server_request_custom_sync_async_and_errors() -> None:
    server = start_fake_http_server(
        tools=[
            _tool(
                "sync_tool",
                server_requests=[
                    {
                        "jsonrpc": "2.0",
                        "id": 101,
                        "method": "custom/sync",
                        "params": {"x": 1, "text": "raw"},
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 102,
                        "method": "custom/error",
                        "params": {"bad": True},
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 103,
                        "method": "custom/raise",
                        "params": {},
                    },
                ],
            ),
            _tool(
                "async_tool",
                server_requests=[
                    {
                        "jsonrpc": "2.0",
                        "id": "async-1",
                        "method": "custom/async",
                        "params": {"n": 2},
                    }
                ],
            ),
        ],
        require_session=True,
    )
    try:
        seen: list[tuple[str, Any]] = []

        def sync_handler(method: str, params: Any) -> Any:
            seen.append((method, params))
            if method == "custom/sync":
                return {"ok": True, "method": method, "params": params}
            if method == "custom/error":
                return {
                    "error": {
                        "code": -32001,
                        "message": "bad params",
                        "data": {"field": "x"},
                    }
                }
            if method == "custom/raise":
                raise McpRpcError(
                    "handler exploded",
                    code=-32002,
                    data={"why": "boom"},
                )
            return None

        config = McpServerConfig(
            server_id="srv-custom",
            transport="http",
            url=server.url,
            timeout_s=2.0,
        )
        client = McpHttpClient(config, server_request_handler=sync_handler)
        await client.initialize()
        result = await client.call_tool("sync_tool", {"text": "ok"})
        # Handler errors do not break the primary request.
        assert result["content"][0]["text"] == "echo: ok"
        assert seen == [
            ("custom/sync", {"x": 1, "text": "raw"}),
            ("custom/error", {"bad": True}),
            ("custom/raise", {}),
        ]
        assert len(client.server_requests) == 3
        by_id = {item["id"]: item for item in client.server_requests}
        assert by_id[101]["result"] == {
            "ok": True,
            "method": "custom/sync",
            "params": {"x": 1, "text": "raw"},
        }
        assert by_id[101]["error"] is None
        assert by_id[102]["error"] == {
            "code": -32001,
            "message": "bad params",
            "data": {"field": "x"},
        }
        assert by_id[103]["error"] == {
            "code": -32002,
            "message": "handler exploded",
            "data": {"why": "boom"},
        }
        assert all(item["sent"] for item in client.server_requests)
        assert any("bad params" in error for error in client.server_request_errors)
        assert any("handler exploded" in error for error in client.server_request_errors)
        responses = {item["id"]: item for item in _response_bodies(server)}
        assert responses[101] == {
            "jsonrpc": "2.0",
            "id": 101,
            "result": {
                "ok": True,
                "method": "custom/sync",
                "params": {"x": 1, "text": "raw"},
            },
        }
        assert responses[102]["error"]["code"] == -32001
        assert responses[102]["error"]["message"] == "bad params"
        assert responses[102]["error"]["data"] == {"field": "x"}
        assert responses[103]["error"]["code"] == -32002
        assert responses[103]["error"]["data"] == {"why": "boom"}

        async_seen: list[tuple[str, Any]] = []

        async def async_handler(method: str, params: Any) -> Any:
            await asyncio.sleep(0)
            async_seen.append((method, params))
            return {"async": True, "method": method, "params": params}

        async_client = McpHttpClient(
            McpServerConfig(
                server_id="srv-async",
                transport="http",
                url=server.url,
                timeout_s=2.0,
            ),
            server_request_handler=async_handler,
        )
        await async_client.initialize()
        async_result = await async_client.call_tool("async_tool", {"text": "a"})
        assert async_result["content"][0]["text"] == "echo: a"
        assert async_seen == [("custom/async", {"n": 2})]
        async_record = async_client.server_requests[-1]
        assert async_record["id"] == "async-1"
        assert async_record["result"] == {
            "async": True,
            "method": "custom/async",
            "params": {"n": 2},
        }
        assert async_record["sent"] is True
        async_responses = {
            item["id"]: item for item in _response_bodies(server) if item.get("id") == "async-1"
        }
        assert async_responses["async-1"]["result"] == async_record["result"]
        await client.close()
        await async_client.close()
    finally:
        server.stop()


async def test_mcp_http_sse_unknown_server_request_returns_method_not_found() -> None:
    server = start_fake_http_server(
        tools=[
            _tool(
                "unknown_tool",
                server_requests=[
                    {
                        "jsonrpc": "2.0",
                        "id": "unknown-1",
                        "method": "unknown/method",
                        "params": {"x": 1},
                    }
                ],
            )
        ],
        require_session=True,
    )
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="srv-unknown",
                transport="http",
                url=server.url,
                timeout_s=2.0,
            )
        )
        await client.initialize()
        result = await client.call_tool("unknown_tool", {"text": "still-works"})
        assert result["content"][0]["text"] == "echo: still-works"
        record = client.server_requests[-1]
        assert record["method"] == "unknown/method"
        assert record["error"] == {"code": -32601, "message": "method not found"}
        assert record["sent"] is True
        assert client.server_request_errors == ["method not found"]
        responses = _response_bodies(server)
        assert responses == [
            {
                "jsonrpc": "2.0",
                "id": "unknown-1",
                "error": {"code": -32601, "message": "method not found"},
            }
        ]
        await client.close()
    finally:
        server.stop()


async def test_mcp_http_sse_server_request_redaction_and_best_effort_failure() -> None:
    bearer_secret = "bearer-secret-value"
    header_secret = "header-secret-value"
    server = start_fake_http_server(
        tools=[
            _tool(
                "secret_tool",
                server_requests=[
                    {
                        "jsonrpc": "2.0",
                        "id": "redact-ping",
                        "method": "ping",
                        "params": {
                            "token": bearer_secret,
                            "nested": {"api_key": header_secret},
                            "text": f"literal {bearer_secret}",
                        },
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": "redact-error",
                        "method": "custom/error",
                        "params": {"secret": bearer_secret},
                    },
                ],
            )
        ],
        require_session=True,
    )
    try:

        def handler(method: str, params: Any) -> Any:
            del params
            raise ValueError(f"boom {bearer_secret} {header_secret}")

        client = McpHttpClient(
            McpServerConfig(
                server_id="srv-redact",
                transport="http",
                url=server.url,
                headers={"X-Secret": header_secret},
                bearer_token=bearer_secret,
                timeout_s=2.0,
            ),
            server_request_handler=handler,
        )
        await client.initialize()
        result = await client.call_tool("secret_tool", {"text": "ok"})
        assert result["content"][0]["text"] == "echo: ok"
        stored = json.dumps(
            {
                "server_requests": client.server_requests,
                "server_request_errors": client.server_request_errors,
                "details": client.server_request_error_details,
            }
        )
        assert bearer_secret not in stored
        assert header_secret not in stored
        assert "<redacted>" in stored
        ping_record = next(item for item in client.server_requests if item["id"] == "redact-ping")
        assert ping_record["params"]["token"] == "<redacted>"
        assert ping_record["params"]["nested"]["api_key"] == "<redacted>"
        assert ping_record["params"]["text"] == "literal <redacted>"
        error_record = next(item for item in client.server_requests if item["id"] == "redact-error")
        assert error_record["error"]["code"] == -32603
        assert "<redacted>" in error_record["error"]["message"]
        response_json = json.dumps(_response_bodies(server))
        assert bearer_secret not in response_json
        assert header_secret not in response_json
        await client.close()

        # Best-effort response POST failure is stored, but primary request succeeds.
        server.state.server_response_status = 500
        failing_client = McpHttpClient(
            McpServerConfig(
                server_id="srv-response-fail",
                transport="http",
                url=server.url,
                timeout_s=2.0,
            )
        )
        await failing_client.initialize()
        failed_result = await failing_client.call_tool("secret_tool", {"text": "ok2"})
        assert failed_result["content"][0]["text"] == "echo: ok2"
        failed_record = failing_client.server_requests[-1]
        assert failed_record["response_sent"] is False
        assert failed_record["response_error"]
        assert "500" in failed_record["response_error"]
        assert any("response failed" in error for error in failing_client.server_request_errors)
        await failing_client.close()
    finally:
        server.stop()


async def test_mcp_http_sse_server_request_timeout_cancel_and_close() -> None:
    server = start_fake_http_server(
        tools=[
            _tool(
                "slow_request_tool",
                server_requests=[
                    {
                        "jsonrpc": "2.0",
                        "id": "slow-srv",
                        "method": "custom/slow",
                        "params": {},
                    }
                ],
            )
        ],
        require_session=True,
    )
    try:
        started = asyncio.Event()

        async def slow_handler(method: str, params: Any) -> Any:
            del method, params
            started.set()
            await asyncio.sleep(10)
            return {"late": True}

        client = McpHttpClient(
            McpServerConfig(
                server_id="srv-slow",
                transport="http",
                url=server.url,
                timeout_s=0.15,
            ),
            server_request_handler=slow_handler,
        )
        await client.initialize()
        with pytest.raises(McpTimeoutError, match="timed out"):
            await client.call_tool("slow_request_tool", {"text": "slow"})
        assert started.is_set()
        assert client.closed is True
        assert client.failed is True
        # Server request was recorded before cancellation; no hanging response was sent.
        assert any(item["id"] == "slow-srv" for item in client.server_requests)
        assert _response_bodies(server) == []
        await client.close()

        # Close while idle after a completed server-request exchange remains clean.
        server.state.server_response_status = 202
        healthy = McpHttpClient(
            McpServerConfig(
                server_id="srv-healthy",
                transport="http",
                url=server.url,
                timeout_s=2.0,
            )
        )
        await healthy.initialize()
        await healthy.call_tool("slow_request_tool", {"text": "ignored"})
        # No handler on healthy -> unknown method error response but main response succeeds.
        assert healthy.server_requests
        await healthy.close()
        assert healthy.closed is True
        assert healthy.session_id is None
    finally:
        server.stop()


async def test_mcp_tool_adapter_propagates_server_request_handler() -> None:
    server = start_fake_http_server(
        tools=[
            _tool(
                "adapter_tool",
                server_requests=[
                    {
                        "jsonrpc": "2.0",
                        "id": "adapter-srv",
                        "method": "custom/adapter",
                        "params": {"v": 7},
                    }
                ],
            )
        ],
        require_session=True,
    )
    try:
        calls: list[tuple[str, Any]] = []

        async def handler(method: str, params: Any) -> Any:
            calls.append((method, params))
            return {"handled": True}

        config = McpServerConfig(
            server_id="adapter_srv",
            transport="http",
            url=server.url,
            timeout_s=2.0,
            allowed=True,
        )
        adapter = MCPToolAdapter([config], server_request_handler=handler)
        try:
            specs = await adapter.discover()
            assert specs
            clients = adapter.clients
            assert len(clients) == 1
            http_client = clients[0]
            assert isinstance(http_client, McpHttpClient)
            assert http_client.server_request_handler is handler
        finally:
            await adapter.close()
    finally:
        server.stop()
