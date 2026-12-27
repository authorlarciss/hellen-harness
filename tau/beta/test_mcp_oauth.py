"""tau/beta: MCP HTTP OAuth config/provider/client integration."""

from __future__ import annotations

import asyncio
import importlib
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from hellen_harness.beta.public.mcp import (
    McpHttpClient,
    McpHttpError,
    McpOAuthConfig,
    McpOAuthError,
    McpServerConfig,
    McpTimeoutError,
    OAuthTokenProvider,
)
from hellen_harness.psi.contracts.beta import (
    McpOAuthConfig as ExportedOAuthConfig,
)
from hellen_harness.psi.contracts.beta import (
    McpOAuthError as ExportedOAuthError,
)
from hellen_harness.psi.contracts.beta import (
    OAuthTokenProvider as ExportedTokenProvider,
)

sys.path.insert(0, str(Path(__file__).parent))
_fake_http = importlib.import_module("mcp_fake_http_server")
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


def _oauth_config(
    token_url: str,
    *,
    refresh_token: str | None = None,
    access_token: str | None = None,
    expiry: Any = None,
    leeway: float = 0.0,
    token_headers: dict[str, str] | None = None,
) -> McpOAuthConfig:
    return McpOAuthConfig(
        client_id="client-id",
        client_secret="client-secret",
        token_url=token_url,
        scopes=("read", "write"),
        refresh_token=refresh_token,
        access_token=access_token,
        expiry=expiry,
        leeway=leeway,
        token_headers=token_headers,
    )


def test_oauth_config_validation_repr_and_server_config_mutual_exclusion() -> None:
    expiry = datetime.now(UTC) + timedelta(minutes=5)
    config = McpOAuthConfig(
        client_id="client-id",
        client_secret="client-secret",
        token_url="http://127.0.0.1:9/token?token=url-secret",
        scopes=("read", "write"),
        refresh_token="refresh-secret",
        access_token="access-secret",
        expiry=expiry,
        leeway=5,
        token_headers={"X-Token-Auth": "token-header-secret"},
        grant_type="refresh_token",
    )
    assert config.client_id == "client-id"
    assert config.token_url == "http://127.0.0.1:9/token?token=url-secret"
    assert config.scopes == ("read", "write")
    assert config.leeway == 5.0
    assert config.expiry == expiry
    assert config.grant_type == "refresh_token"
    assert config.safe_token_url == "http://127.0.0.1:9/token?<redacted>"
    text = repr(config)
    for secret in (
        "client-secret",
        "refresh-secret",
        "access-secret",
        "token-header-secret",
        "url-secret",
    ):
        assert secret not in text
    assert "<redacted>" in text
    assert "client-secret" in config.secrets()
    assert "refresh-secret" in config.secrets()
    assert "access-secret" in config.secrets()
    assert "token-header-secret" in config.secrets()

    mapped = McpOAuthConfig.from_mapping(
        {
            "clientId": "client-id",
            "clientSecret": "mapped-secret",
            "token_endpoint": "https://example.com/token",
            "scope": "read write",
            "refreshToken": "mapped-refresh",
            "expiry": (datetime.now(UTC) + timedelta(minutes=1)).isoformat(),
            "leeway": 2,
            "tokenHeaders": {"X-Extra": "mapped-header"},
            "grantType": "client_credentials",
        }
    )
    assert mapped.token_url == "https://example.com/token"
    assert mapped.scopes == ("read", "write")
    assert mapped.grant_type == "client_credentials"
    assert "mapped-secret" not in repr(mapped)

    for kwargs in (
        {"client_id": ""},
        {"client_id": "id", "token_url": "ftp://example.com/token"},
        {"client_id": "id", "token_url": "http://example.com/token", "scopes": [""]},
        {"client_id": "id", "token_url": "http://example.com/token", "leeway": -1},
        {
            "client_id": "id",
            "token_url": "http://example.com/token",
            "leeway": "bad",
        },
        {
            "client_id": "id",
            "token_url": "http://example.com/token",
            "grant_type": "password",
        },
        {
            "client_id": "id",
            "token_url": "http://example.com/token",
            "expiry": "not-a-date",
        },
        {
            "client_id": "id",
            "token_url": "http://example.com/token",
            "token_headers": {"X-Bad": "a\r\nb"},
        },
        {"client_id": "id", "token_url": "http://example.com/token", "leeway": True},
    ):
        with pytest.raises(ValueError):
            McpOAuthConfig(**kwargs)

    oauth_mapping = {
        "client_id": "client-id",
        "client_secret": "client-secret",
        "token_url": "http://127.0.0.1:9/token",
    }
    server_config = McpServerConfig(
        server_id="oauth-server",
        transport="http",
        url="http://127.0.0.1:9/mcp",
        headers={"X-Custom": "header-secret"},
        oauth=oauth_mapping,
    )
    assert isinstance(server_config.oauth, McpOAuthConfig)
    assert server_config.bearer_token is None
    server_repr = repr(server_config)
    for secret in ("client-secret", "header-secret"):
        assert secret not in server_repr
    assert "oauth=<redacted>" in server_repr

    mapped_server = McpServerConfig.from_mapping(
        {
            "name": "mapped-oauth",
            "transport": "http",
            "url": "http://127.0.0.1:9/mcp",
            "oauth": oauth_mapping,
        }
    )
    assert isinstance(mapped_server.oauth, McpOAuthConfig)

    with pytest.raises(ValueError, match="mutually exclusive"):
        McpServerConfig(
            server_id="conflict",
            transport="http",
            url="http://127.0.0.1:9/mcp",
            bearer_token="static-secret",
            oauth=oauth_mapping,
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        McpServerConfig.from_mapping(
            {
                "name": "conflict-map",
                "transport": "http",
                "url": "http://127.0.0.1:9/mcp",
                "bearer_token": "static-secret",
                "oauth": oauth_mapping,
            }
        )
    with pytest.raises(ValueError, match="http"):
        McpServerConfig(
            server_id="stdio-oauth",
            command=["true"],
            oauth=oauth_mapping,
        )

    assert ExportedOAuthConfig is McpOAuthConfig
    assert ExportedOAuthError is McpOAuthError
    assert ExportedTokenProvider is OAuthTokenProvider


async def test_oauth_provider_client_credentials_cache_custom_header_and_lock() -> None:
    server = start_fake_http_server(
        tools=[_tool()],
        require_oauth=True,
        oauth_clients={"client-id": "client-secret"},
    )
    try:
        config = _oauth_config(
            server.base_url + "/token",
            token_headers={"X-Token-Header": "token-header-secret"},
        )
        provider = OAuthTokenProvider(config)
        assert "client-secret" not in repr(provider)
        assert "token-header-secret" not in repr(provider)
        tokens = await asyncio.gather(*(provider.get_token() for _ in range(5)))
        assert len(set(tokens)) == 1
        token = tokens[0]
        assert token.startswith("access-")
        assert provider.cached_token == token
        assert provider.access_token == token
        assert provider.token == token
        assert provider.expiry is not None and provider.expiry >= time.time()
        assert await provider.authorization_header() == f"Bearer {token}"
        assert len(server.state.oauth_requests) == 1
        request = server.state.oauth_requests[0]
        assert request["form"]["grant_type"] == "client_credentials"
        assert request["form"]["client_id"] == "client-id"
        assert request["form"]["client_secret"] == "client-secret"
        assert request["form"]["scope"] == "read write"
        assert request["headers"].get("x-token-header") == "token-header-secret"
        assert request["headers"].get("authorization", "").startswith("Basic ")
        # Cached token reused, no extra token request.
        assert await provider.get_token() == token
        assert len(server.state.oauth_requests) == 1

        await provider.invalidate(token)
        refreshed = await provider.get_token()
        assert refreshed != token
        assert len(server.state.oauth_requests) == 2
    finally:
        server.stop()


async def test_oauth_provider_refresh_token_expiry_leeway_and_timeout() -> None:
    server = start_fake_http_server(
        tools=[_tool()],
        require_oauth=True,
        oauth_clients={"client-id": "client-secret"},
        oauth_token_ttl_s=0.08,
    )
    try:
        server.state.oauth_refresh_tokens["seed-refresh"] = {"client_id": "client-id"}
        config = _oauth_config(
            server.base_url + "/token",
            refresh_token="seed-refresh",
            leeway=0.0,
        )
        provider = OAuthTokenProvider(config)
        first = await provider.get_token()
        assert server.state.oauth_requests[0]["form"]["grant_type"] == "refresh_token"
        assert server.state.oauth_requests[0]["form"]["refresh_token"] == "seed-refresh"
        assert server.state.oauth_refresh_counter == 1
        second = await provider.get_token()
        assert second == first
        # Refresh token rotation is used for explicit refresh.
        third = await provider.refresh()
        assert third != first
        assert server.state.oauth_refresh_counter == 2
        assert provider.refresh_token is not None
        assert provider.refresh_token != "seed-refresh"
        # Short TTL expiry triggers a refresh without explicit force.
        await asyncio.sleep(0.12)
        expired_refresh = await provider.get_token()
        assert expired_refresh != third
        assert len(server.state.oauth_requests) >= 3

        # Explicit leeway makes a far-future-looking token expire early.
        future_expiry = datetime.now(UTC) + timedelta(seconds=10)
        leeway_provider = OAuthTokenProvider(
            _oauth_config(
                server.base_url + "/token",
                access_token="stale-access",
                expiry=future_expiry,
                leeway=30.0,
            )
        )
        leeway_token = await leeway_provider.get_token()
        assert leeway_token != "stale-access"
    finally:
        server.stop()

    slow_server = start_fake_http_server(
        oauth_clients={"client-id": "client-secret"},
        oauth_slow_delay_s=0.25,
    )
    try:
        slow_provider = OAuthTokenProvider(
            _oauth_config(slow_server.base_url + "/token"),
            timeout_s=0.05,
        )
        with pytest.raises(McpTimeoutError, match="timed out"):
            await slow_provider.get_token()
    finally:
        slow_server.stop()


async def test_oauth_provider_failing_token_endpoint_fail_closed_and_redacted() -> None:
    server = start_fake_http_server(
        tools=[_tool()],
        oauth_clients={"client-id": "client-secret"},
        oauth_fail_status=500,
        oauth_fail_body=("token boom client-secret refresh-secret token-header-secret"),
    )
    try:
        provider = OAuthTokenProvider(
            _oauth_config(
                server.base_url + "/token",
                refresh_token="refresh-secret",
                token_headers={"X-Header": "token-header-secret"},
            )
        )
        with pytest.raises(McpOAuthError) as error:
            await provider.get_token()
        assert error.value.status_code == 500
        message = str(error.value)
        for secret in ("client-secret", "refresh-secret", "token-header-secret"):
            assert secret not in message
        assert "<redacted>" in message
        assert provider.cached_token is None
    finally:
        server.stop()

    # Non-token error endpoint with token headers echoed must still redact.
    error_server = start_fake_http_server(
        tools=[_tool()],
        oauth_clients={"client-id": "client-secret"},
    )
    try:
        provider = OAuthTokenProvider(
            _oauth_config(
                error_server.base_url + "/error",
                token_headers={"X-Secret": "token-header-secret"},
            )
        )
        with pytest.raises(McpOAuthError) as error:
            await provider.get_token()
        assert "token-header-secret" not in str(error.value)
        assert "<redacted>" in str(error.value)
    finally:
        error_server.stop()


async def test_mcp_http_client_oauth_issue_401_refresh_retry_and_redaction() -> None:
    server = start_fake_http_server(
        tools=[_tool()],
        require_session=True,
        require_oauth=True,
        oauth_clients={"client-id": "client-secret"},
    )
    try:
        config = McpServerConfig(
            server_id="oauth-http",
            transport="http",
            url=server.url,
            timeout_s=2.0,
            headers={"X-Custom": "header-secret"},
            oauth=_oauth_config(
                server.base_url + "/token",
                token_headers={"X-Token-Header": "token-header-secret"},
            ),
        )
        client = McpHttpClient(config)
        assert client.oauth_provider is not None
        assert client.oauth is client.oauth_provider
        info = await client.initialize()
        assert info["serverInfo"]["name"] == "fake-http"
        first_token = client.oauth_provider.cached_token
        assert first_token is not None
        initialize_request = next(
            item
            for item in server.state.requests
            if isinstance(item.get("body"), dict) and item["body"].get("method") == "initialize"
        )
        assert initialize_request["headers"]["authorization"] == f"Bearer {first_token}"
        assert "client-secret" not in repr(config)
        assert first_token not in repr(config)

        # Revoke current access token -> first call gets 401, provider refreshes
        # once, and client retries the same request successfully.
        server.state.oauth_tokens.clear()
        echo = await client.call_tool("echo_tool", {"text": "after-401"})
        assert echo["content"][0]["text"] == "echo: after-401"
        second_token = client.oauth_provider.cached_token
        assert second_token is not None and second_token != first_token
        assert len(server.state.oauth_requests) == 2
        call_requests = [
            item
            for item in server.state.requests
            if item["path"] == "/mcp"
            and isinstance(item.get("body"), dict)
            and item["body"].get("method") == "tools/call"
        ]
        assert len(call_requests) == 2
        assert call_requests[0]["headers"]["authorization"] == f"Bearer {first_token}"
        assert call_requests[1]["headers"]["authorization"] == f"Bearer {second_token}"
        await client.close()
        delete_request = next(item for item in server.state.requests if item["method"] == "DELETE")
        assert delete_request["headers"]["authorization"] == f"Bearer {second_token}"
    finally:
        server.stop()

    # 401 on a path with an error body echoing Authorization must redact tokens.
    error_server = start_fake_http_server(
        tools=[_tool()],
        oauth_clients={"client-id": "client-secret"},
        require_oauth=True,
    )
    try:
        error_client = McpHttpClient(
            McpServerConfig(
                server_id="oauth-error",
                transport="http",
                url=error_server.base_url + "/error",
                timeout_s=2.0,
                oauth=_oauth_config(error_server.base_url + "/token"),
            )
        )
        with pytest.raises(McpHttpError) as error:
            await error_client.initialize()
        text = str(error.value)
        token = error_client.oauth_provider.cached_token if error_client.oauth_provider else None
        if token:
            assert token not in text
        for secret in ("client-secret", "token-header-secret"):
            assert secret not in text
        assert "<redacted>" in text
        await error_client.close()
    finally:
        error_server.stop()


async def test_mcp_http_client_oauth_failing_refresh_fail_closed_no_retry_loop() -> None:
    server = start_fake_http_server(
        tools=[_tool()],
        require_oauth=True,
        oauth_clients={"client-id": "client-secret"},
    )
    try:
        client = McpHttpClient(
            McpServerConfig(
                server_id="oauth-fail",
                transport="http",
                url=server.url,
                timeout_s=2.0,
                oauth=_oauth_config(server.base_url + "/token"),
            )
        )
        await client.initialize()
        before_tool_requests = len(
            [
                item
                for item in server.state.requests
                if item["path"] == "/mcp"
                and isinstance(item.get("body"), dict)
                and item["body"].get("method") == "tools/call"
            ]
        )
        server.state.oauth_tokens.clear()
        server.state.oauth_fail_status = 503
        server.state.oauth_fail_body = "refresh failed client-secret refresh-token"
        with pytest.raises(McpOAuthError) as error:
            await client.call_tool("echo_tool", {"text": "fail"})
        assert error.value.status_code == 503
        message = str(error.value)
        assert "client-secret" not in message
        assert "<redacted>" in message
        after_tool_requests = [
            item
            for item in server.state.requests
            if item["path"] == "/mcp"
            and isinstance(item.get("body"), dict)
            and item["body"].get("method") == "tools/call"
        ]
        assert len(after_tool_requests) == before_tool_requests + 1
        await client.close()
    finally:
        server.stop()
