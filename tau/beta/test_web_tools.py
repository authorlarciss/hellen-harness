"""tau/beta: web.fetch SSRF/limits and web.search provider tools."""

from __future__ import annotations

import asyncio
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

from hellen_harness.beta.public.web_tools import WebFetchTool, WebSearchTool
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    ToolCall,
    ToolContext,
    ToolPolicyDecision,
    ToolResult,
    ToolSpec,
    WebSearchItem,
    WebSearchProvider,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class FakeWebHandler(BaseHTTPRequestHandler):
    daemon_threads = True

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str = "text/plain; charset=utf-8",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/html":
            self._send(
                200,
                b"<html><body><h1>Hello</h1><script>bad()</script><p>World</p></body></html>",
                "text/html; charset=utf-8",
            )
            return
        if path == "/plain":
            self._send(200, b"plain text", "text/plain")
            return
        if path == "/json":
            self._send(200, b'{"ok":true}', "application/json")
            return
        if path == "/binary":
            self._send(200, b"\x00\x01binary", "application/octet-stream")
            return
        if path == "/large":
            self._send(200, b"A" * 1000, "text/plain")
            return
        if path == "/status404":
            self._send(404, b"not found", "text/plain")
            return
        if path == "/final":
            self._send(200, b"final", "text/plain")
            return
        if path == "/redirect":
            self._send(302, b"", "text/plain", {"Location": "/final"})
            return
        if path == "/loop-a":
            self._send(302, b"", "text/plain", {"Location": "/loop-b"})
            return
        if path == "/loop-b":
            self._send(302, b"", "text/plain", {"Location": "/loop-a"})
            return
        if path == "/sleep":
            time.sleep(0.3)
            self._send(200, b"late", "text/plain")
            return
        self._send(404, b"missing", "text/plain")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def web_base() -> Any:
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeWebHandler)
    thread = __import__("threading").Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class AllowGate:
    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        return True


class RequireApprovalPolicy:
    def decide(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> ToolPolicyDecision:
        return ToolPolicyDecision(allowed=True, requires_approval=True, reason="needs approval")


def _fetch_dispatcher(tool: Any) -> tuple[ToolDispatcher, ToolContext]:
    return (
        ToolDispatcher(ToolRegistry(builtins=[tool])),
        ToolContext(scopes=frozenset({"web.read"})),
    )


async def _exec(
    dispatcher: ToolDispatcher,
    context: ToolContext,
    name: str,
    arguments: dict[str, Any],
    *,
    call_id: str = "c1",
    approval_gate: Any = None,
) -> ToolResult:
    return await dispatcher.execute(
        ToolCall(id=call_id, name=name, arguments=arguments),
        context,
        approval_gate=approval_gate,
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data",
        "http://224.0.0.1/",
        "http://0.0.0.0/",
        "http://[::1]/",
    ],
)
async def test_web_fetch_ssrf_blocks_private_and_special_addresses(url: str) -> None:
    dispatcher, ctx = _fetch_dispatcher(WebFetchTool())
    result = await _exec(dispatcher, ctx, "web.fetch", {"url": url})
    assert result.ok is False
    assert "SSRF" in (result.error or "") or "not allowed" in (result.error or "")


async def test_web_fetch_ssrf_blocks_dns_private_and_bad_schemes() -> None:
    tool = WebFetchTool(resolver=lambda host, port: ("127.0.0.1",))
    dispatcher, ctx = _fetch_dispatcher(tool)
    result = await _exec(dispatcher, ctx, "web.fetch", {"url": "http://public.example/"})
    assert result.ok is False
    assert "SSRF" in (result.error or "")
    assert "loopback" in (result.error or "")

    for url in ("file:///etc/passwd", "ftp://example.com/x", "://bad"):
        result = await _exec(dispatcher, ctx, "web.fetch", {"url": url})
        assert result.ok is False


async def test_web_fetch_redirect_to_private_is_rechecked(monkeypatch: pytest.MonkeyPatch) -> None:
    tool = WebFetchTool(
        resolver=lambda host, port: (
            ("93.184.216.34",) if host == "public.example" else ("127.0.0.1",)
        )
    )

    def fake_request_once(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return SimpleNamespace(
            status=302,
            headers={"location": "http://127.0.0.1/secret"},
            body=b"",
            truncated=False,
        )

    monkeypatch.setattr(tool, "_request_once", fake_request_once)
    dispatcher, ctx = _fetch_dispatcher(tool)
    result = await _exec(
        dispatcher,
        ctx,
        "web.fetch",
        {"url": "http://public.example/start"},
    )
    assert result.ok is False
    assert "SSRF" in (result.error or "")


async def test_web_fetch_success_content_types_extraction_and_limits(
    web_base: str,
) -> None:
    tool = WebFetchTool(
        allowed_schemes=("http",),
        allow_private=True,
        timeout_s=1.0,
        max_bytes=2000,
    )
    dispatcher, ctx = _fetch_dispatcher(tool)

    html = await _exec(dispatcher, ctx, "web.fetch", {"url": f"{web_base}/html"})
    assert html.ok is True
    assert html.output["status"] == 200
    assert html.output["content_type"] == "text/html"
    assert "Hello" in html.output["text"] and "World" in html.output["text"]
    assert "<h1>" not in html.output["text"]
    assert "bad()" not in html.output["text"]
    assert html.output["untrusted"] is True
    assert html.output["truncated"] is False

    plain = await _exec(dispatcher, ctx, "web.fetch", {"url": f"{web_base}/plain"})
    assert plain.ok is True and plain.output["text"] == "plain text"

    json_result = await _exec(dispatcher, ctx, "web.fetch", {"url": f"{web_base}/json"})
    assert json_result.ok is True
    assert json_result.output["content_type"] == "application/json"

    binary = await _exec(dispatcher, ctx, "web.fetch", {"url": f"{web_base}/binary"})
    assert binary.ok is False
    assert "content-type" in (binary.error or "")

    large = await _exec(
        dispatcher,
        ctx,
        "web.fetch",
        {"url": f"{web_base}/large", "max_bytes": 10},
    )
    assert large.ok is True
    assert large.output["truncated"] is True
    assert len(large.output["text"]) <= 10

    status = await _exec(dispatcher, ctx, "web.fetch", {"url": f"{web_base}/status404"})
    assert status.ok is True
    assert status.output["status"] == 404


async def test_web_fetch_redirects_and_max_redirects(web_base: str) -> None:
    tool = WebFetchTool(
        allowed_schemes=("http",),
        allow_private=True,
        timeout_s=1.0,
        max_redirects=2,
    )
    dispatcher, ctx = _fetch_dispatcher(tool)
    redirected = await _exec(dispatcher, ctx, "web.fetch", {"url": f"{web_base}/redirect"})
    assert redirected.ok is True
    assert redirected.output["final_url"] == f"{web_base}/final"
    assert redirected.output["text"] == "final"

    loop = await _exec(dispatcher, ctx, "web.fetch", {"url": f"{web_base}/loop-a"})
    assert loop.ok is False
    assert "max_redirects" in (loop.error or "")


async def test_web_fetch_timeout_and_content_type_allowlist(web_base: str) -> None:
    tool = WebFetchTool(
        allowed_schemes=("http",),
        allow_private=True,
        timeout_s=0.05,
    )
    dispatcher, ctx = _fetch_dispatcher(tool)
    started = time.monotonic()
    result = await _exec(dispatcher, ctx, "web.fetch", {"url": f"{web_base}/sleep"})
    assert result.ok is False
    assert "timeout" in (result.error or "").lower()
    assert time.monotonic() - started < 0.3

    tool2 = WebFetchTool(
        allowed_schemes=("http",),
        allow_private=True,
        allowed_content_types=("text/html",),
    )
    dispatcher2, ctx2 = _fetch_dispatcher(tool2)
    denied = await _exec(dispatcher2, ctx2, "web.fetch", {"url": f"{web_base}/plain"})
    assert denied.ok is False
    assert "content-type" in (denied.error or "")


async def test_web_fetch_scope_and_policy_approval(web_base: str) -> None:
    tool = WebFetchTool(allowed_schemes=("http",), allow_private=True)
    dispatcher = ToolDispatcher(ToolRegistry(builtins=[tool]))
    with pytest.raises(PolicyDeniedError):
        await dispatcher.execute(
            ToolCall(id="c1", name="web.fetch", arguments={"url": f"{web_base}/plain"}),
            ToolContext(scopes=frozenset()),
        )

    requiring = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        policy=RequireApprovalPolicy(),
    )
    ctx = ToolContext(scopes=frozenset({"web.read"}))
    with pytest.raises(ApprovalRequiredError):
        await requiring.execute(
            ToolCall(id="c2", name="web.fetch", arguments={"url": f"{web_base}/plain"}),
            ctx,
        )
    approved = await requiring.execute(
        ToolCall(id="c3", name="web.fetch", arguments={"url": f"{web_base}/plain"}),
        ctx,
        approval_gate=AllowGate(),
    )
    assert approved.ok is True
    assert approved.output["text"] == "plain text"


class FakeSearchProvider:
    def __init__(self, items: list[WebSearchItem] | None = None) -> None:
        self.items = items or [
            WebSearchItem(
                title="One",
                url="https://example.com/1",
                snippet="first",
                published_at="2024-01-01",
            ),
            WebSearchItem(title="Two", url="https://example.com/2", snippet="second"),
            WebSearchItem(title="Three", url="https://example.com/3", snippet="third"),
        ]
        self.calls: list[tuple[str, int]] = []

    async def search(self, query: str, limit: int) -> list[WebSearchItem]:
        self.calls.append((query, limit))
        return self.items[:limit]


class FailingSearchProvider:
    async def search(self, query: str, limit: int) -> list[WebSearchItem]:
        raise RuntimeError("search boom")


class SlowSearchProvider:
    async def search(self, query: str, limit: int) -> list[WebSearchItem]:
        await asyncio.sleep(0.2)
        return [WebSearchItem(title="Late", url="https://example.com/late")]


async def test_web_search_provider_query_limit_clamp_and_factory() -> None:
    provider = FakeSearchProvider()
    assert isinstance(provider, WebSearchProvider)
    tool = WebSearchTool.from_provider(provider, max_results=2, timeout_s=1.0)
    dispatcher, ctx = _fetch_dispatcher(tool)
    result = await _exec(
        dispatcher,
        ctx,
        "web.search",
        {"query": "hello", "limit": 10},
    )
    assert result.ok is True
    assert provider.calls == [("hello", 2)]
    assert result.output["query"] == "hello"
    assert result.output["count"] == 2
    assert result.output["limit"] == 2
    assert [item["title"] for item in result.output["sources"]] == ["One", "Two"]
    assert result.output["sources"][0]["published_at"] == "2024-01-01"

    # default limit uses max_results
    result2 = await _exec(dispatcher, ctx, "web.search", {"query": "again"})
    assert result2.ok is True
    assert provider.calls[-1] == ("again", 2)


async def test_web_search_missing_provider_errors_and_timeout() -> None:
    missing = WebSearchTool()
    dispatcher, ctx = _fetch_dispatcher(missing)
    result = await _exec(dispatcher, ctx, "web.search", {"query": "x"})
    assert result.ok is False
    assert "provider" in (result.error or "").lower()

    failing = WebSearchTool(FailingSearchProvider())
    dispatcher2, ctx2 = _fetch_dispatcher(failing)
    failed = await _exec(dispatcher2, ctx2, "web.search", {"query": "x"})
    assert failed.ok is False
    assert "search boom" in (failed.error or "")

    slow = WebSearchTool(SlowSearchProvider(), timeout_s=0.01)
    dispatcher3, ctx3 = _fetch_dispatcher(slow)
    timed_out = await _exec(dispatcher3, ctx3, "web.search", {"query": "x"})
    assert timed_out.ok is False
    assert "timeout" in (timed_out.error or "").lower()

    invalid = await _exec(dispatcher3, ctx3, "web.search", {"query": "x", "limit": 0})
    assert invalid.ok is False


async def test_web_tools_manifest_and_scope() -> None:
    for tool in (WebFetchTool(), WebSearchTool()):
        spec = tool.manifest.specs[0]
        assert spec.risk.value == "network"
        assert spec.scopes == ("web.read",)
        assert spec.requires_approval is False
