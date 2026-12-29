"""tau/beta: direct BrowserTool + PlaywrightBrowserBackend with fake driver."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from hellen_alphabet.psi.contracts.alpha import Actor
from hellen_storage.psi.contracts.delta import MemoryBlobStore

from hellen_harness.beta.public import browser as browser_module
from hellen_harness.beta.public.browser import (
    BrowserTool,
    BrowserUnavailableError,
    PlaywrightBrowserBackend,
    browser_host_allowed,
)
from hellen_harness.psi.contracts.alpha import (
    ApprovalRequiredError,
    PolicyDeniedError,
    SessionId,
    ToolCall,
    ToolContext,
    ToolResultStatus,
    ToolRisk,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


def public_resolver(host: str, port: int) -> tuple[str, ...]:
    del host, port
    return ("93.184.216.34",)


class AllowGate:
    def check(self, spec: Any, call: Any, context: Any) -> bool:
        return True


class FakeDriver:
    def __init__(self) -> None:
        self.available = True
        self.start_error: Exception | None = None
        self.navigate_sleep = 0.0
        self.click_sleep = 0.0
        self.final_url: str | None = None
        self.click_url: str | None = None
        self.type_url: str | None = None
        self.calls: list[tuple[Any, ...]] = []
        self.sessions: set[str] = set()
        self.closed_sessions: list[str] = []
        self.closed_all = False
        self.urls: dict[str, str] = {}
        self.refs: dict[str, dict[str, dict[str, str]]] = {}
        self.route_guard: Any = None
        self.extra_requests: list[str] = []

    async def set_route_guard(self, guard: Any) -> None:
        self.route_guard = guard

    def _simulate_route_requests(self) -> None:
        if self.route_guard is None:
            return
        for url in self.extra_requests:
            self.route_guard.check(url)
        self.extra_requests.clear()

    async def start(self) -> None:
        self.calls.append(("start",))
        if self.start_error is not None:
            raise self.start_error

    async def open_session(self, session_id: str) -> None:
        self.calls.append(("open_session", session_id))
        self.sessions.add(session_id)
        self.urls.setdefault(session_id, "")
        self.refs.setdefault(
            session_id,
            {"e1": {"role": "button", "name": "Submit"}},
        )

    async def navigate(self, session_id: str, url: str) -> dict[str, Any]:
        self.calls.append(("navigate", session_id, url))
        if self.navigate_sleep:
            await asyncio.sleep(self.navigate_sleep)
        self._simulate_route_requests()
        final = self.final_url or "https://example.com/landing"
        self.urls[session_id] = final
        return {"url": final, "title": "Example title"}

    async def snapshot(
        self,
        session_id: str,
        *,
        depth: int | None = None,
        boxes: bool = False,
    ) -> dict[str, Any]:
        self.calls.append(("snapshot", session_id, depth, boxes))
        self._simulate_route_requests()
        return {
            "snapshot": "- button 'Submit' [ref=e1]",
            "refs": self.refs.get(
                session_id,
                {"e1": {"role": "button", "name": "Submit"}},
            ),
            "url": self.urls.get(session_id, ""),
            "title": "Example title",
        }

    async def click(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("click", session_id, ref, selector))
        if self.click_sleep:
            await asyncio.sleep(self.click_sleep)
        self._simulate_route_requests()
        return {
            "url": self.click_url or self.final_url or "https://example.com/after-click",
            "title": "After click",
            "clicked": True,
        }

    async def type_text(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
        text: str = "",
    ) -> dict[str, Any]:
        self.calls.append(("type_text", session_id, ref, selector, text))
        self._simulate_route_requests()
        return {
            "url": self.type_url or self.urls.get(session_id, "https://example.com/"),
            "title": "Typed",
            "typed": len(text),
        }

    async def read_text(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
    ) -> str:
        self.calls.append(("read_text", session_id, ref, selector))
        self._simulate_route_requests()
        if selector:
            return f"selector:{selector}"
        if ref:
            return f"ref:{ref}"
        return "page body text"

    async def screenshot(self, session_id: str, *, full_page: bool = False) -> bytes:
        self.calls.append(("screenshot", session_id, full_page))
        self._simulate_route_requests()
        return PNG

    async def close_session(self, session_id: str) -> None:
        self.calls.append(("close_session", session_id))
        self.sessions.discard(session_id)
        self.closed_sessions.append(session_id)

    async def close(self) -> None:
        self.calls.append(("close",))
        self.closed_all = True


def _ctx(
    *,
    actor: Actor = Actor.USER,
    session: str | None = "s1",
    metadata: dict[str, Any] | None = None,
) -> ToolContext:
    return ToolContext(
        actor=actor,
        scopes=frozenset({"browser"}),
        session_id=SessionId(session) if session is not None else None,
        metadata=metadata or {},
    )


def _dispatcher(tool: BrowserTool, *, approval: bool = True) -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate() if approval else None,
    )


async def _call(
    tool: BrowserTool,
    name: str,
    arguments: dict[str, Any],
    *,
    ctx: ToolContext | None = None,
    approval: bool = True,
) -> Any:
    return await _dispatcher(tool, approval=approval).execute(
        ToolCall(id="b1", name=name, arguments=arguments),
        ctx or _ctx(),
    )


def test_browser_manifest_and_domain_helper() -> None:
    specs = {spec.name: spec for spec in BrowserTool.manifest.specs}
    assert set(specs) == {
        "browser.navigate",
        "browser.snapshot",
        "browser.click",
        "browser.type",
        "browser.read_text",
        "browser.screenshot",
        "browser.close",
    }
    for spec in specs.values():
        assert spec.requires_approval is True
        assert spec.scopes == ("browser",)
        assert spec.risk in {ToolRisk.EXECUTE, ToolRisk.NETWORK}
        assert spec.metadata["browser"] is True
        assert spec.metadata["untrusted"] is True

    assert browser_host_allowed("https://example.com/a", ("example.com",))
    assert browser_host_allowed("https://sub.example.com/a", ("*.example.com",))
    assert not browser_host_allowed("https://evil.com/a", ("example.com",))
    assert not browser_host_allowed("file:///etc/passwd", ("*",))
    assert not browser_host_allowed("https://example.com/a", ())
    assert not browser_host_allowed("https://example.com/a", None)
    assert browser_host_allowed("https://anything.test/a", ("*",))


async def test_browser_actions_refs_outputs_and_screenshot_blob(tmp_path: Any) -> None:
    del tmp_path
    driver = FakeDriver()
    store = MemoryBlobStore()
    tool = BrowserTool(
        driver=driver,
        blob_store=store,
        allowed_domains=("example.com",),
        resolver=public_resolver,
    )
    ctx = _ctx()

    nav = await _call(
        tool,
        "browser.navigate",
        {"session_id": "sess1", "url": "https://example.com/start"},
        ctx=ctx,
    )
    assert nav.ok is True
    assert nav.output["session_id"] == "sess1"
    assert nav.output["url"] == "https://example.com/landing"
    assert nav.output["title"] == "Example title"
    assert ("navigate", "sess1", "https://example.com/start") in driver.calls

    snap = await _call(tool, "browser.snapshot", {"session_id": "sess1"}, ctx=ctx)
    assert snap.ok is True
    assert snap.output["snapshot"].startswith("- button")
    assert snap.output["refs"]["e1"]["role"] == "button"

    click = await _call(
        tool,
        "browser.click",
        {"session_id": "sess1", "ref": "e1"},
        ctx=ctx,
    )
    assert click.ok is True
    assert click.output["clicked"] is True
    assert ("click", "sess1", "e1", None) in driver.calls

    typed = await _call(
        tool,
        "browser.type",
        {"session_id": "sess1", "ref": "e1", "text": "hello"},
        ctx=ctx,
    )
    assert typed.ok is True
    assert typed.output["typed"] == 5
    assert ("type_text", "sess1", "e1", None, "hello") in driver.calls

    body = await _call(
        tool,
        "browser.read_text",
        {"session_id": "sess1", "selector": "main"},
        ctx=ctx,
    )
    assert body.ok is True
    assert body.output["text"] == "selector:main"

    shot = await _call(
        tool,
        "browser.screenshot",
        {"session_id": "sess1", "full_page": True},
        ctx=ctx,
    )
    assert shot.ok is True
    assert shot.output["blob_ref"]["media_type"] == "image/png"
    assert shot.output["uri"] == f"blob://{shot.output['sha256']}"
    assert "base64" not in str(shot.output).lower()
    assert await store.get(shot.output["sha256"]) == PNG


async def test_browser_approval_and_scope_required() -> None:
    driver = FakeDriver()
    tool = BrowserTool(driver=driver, allowed_domains=("example.com",), resolver=public_resolver)
    with pytest.raises(ApprovalRequiredError):
        await _call(
            tool,
            "browser.navigate",
            {"session_id": "s", "url": "https://example.com/"},
            approval=False,
        )
    assert not any(call[0] == "navigate" for call in driver.calls)

    no_scope = ToolContext(scopes=frozenset(), session_id=SessionId("s"))
    with pytest.raises(PolicyDeniedError):
        await _call(
            tool,
            "browser.navigate",
            {"session_id": "s", "url": "https://example.com/"},
            ctx=no_scope,
        )


async def test_browser_domain_allowlist_blocks_before_driver() -> None:
    driver = FakeDriver()
    tool = BrowserTool(driver=driver, allowed_domains=("example.com",), resolver=public_resolver)
    blocked = await _call(
        tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://evil.com/phish"},
    )
    assert blocked.ok is False
    assert blocked.status is ToolResultStatus.OK
    assert blocked.error_code == "permission_denied"
    assert not any(call[0] == "navigate" for call in driver.calls)

    driver.final_url = "https://evil.com/redirected"
    redirect = await _call(
        tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/redirect"},
    )
    assert redirect.ok is False
    assert redirect.error_code == "permission_denied"
    assert "allowlist" in (redirect.error or "")
    assert "s" in driver.closed_sessions


async def test_browser_owner_isolation_and_session_cleanup() -> None:
    driver = FakeDriver()
    tool = BrowserTool(driver=driver, allowed_domains=("example.com",), resolver=public_resolver)
    owner_a = _ctx(actor=Actor.USER, session="s1")
    owner_b = _ctx(actor=Actor.AGENT, session="s1")
    owner_other_session = _ctx(actor=Actor.USER, session="s2")

    nav = await _call(
        tool,
        "browser.navigate",
        {"session_id": "shared-id", "url": "https://example.com/"},
        ctx=owner_a,
    )
    assert nav.ok is True
    assert nav.output["session_id"] == "shared-id"
    assert "shared-id" in tool.sessions

    for name, args in [
        ("browser.snapshot", {"session_id": "shared-id"}),
        ("browser.click", {"session_id": "shared-id", "ref": "e1"}),
        ("browser.close", {"session_id": "shared-id"}),
    ]:
        denied = await _call(tool, name, args, ctx=owner_b)
        assert denied.ok is False
        assert denied.error_code == "permission_denied"
    denied_session = await _call(
        tool,
        "browser.snapshot",
        {"session_id": "shared-id"},
        ctx=owner_other_session,
    )
    assert denied_session.ok is False
    assert denied_session.error_code == "permission_denied"

    # Second owner can create their own session with the same id after first closes.
    closed = await _call(
        tool,
        "browser.close",
        {"session_id": "shared-id"},
        ctx=owner_a,
    )
    assert closed.ok is True
    assert closed.output["closed"] is True
    assert "shared-id" not in tool.sessions
    assert "shared-id" in driver.closed_sessions
    # closing again is idempotent
    closed_again = await _call(
        tool,
        "browser.close",
        {"session_id": "shared-id"},
        ctx=owner_a,
    )
    assert closed_again.ok is True
    assert closed_again.output["closed"] is True

    gone = await _call(
        tool,
        "browser.snapshot",
        {"session_id": "shared-id"},
        ctx=owner_a,
    )
    assert gone.ok is False
    assert gone.error_code == "handler_error"

    nav2 = await _call(
        tool,
        "browser.navigate",
        {"session_id": "another", "url": "https://example.com/"},
        ctx=owner_a,
    )
    assert nav2.ok is True
    closed_all = await _call(tool, "browser.close", {}, ctx=owner_a)
    assert closed_all.ok is True
    assert "another" in closed_all.output["closed"]

    await tool.close()
    await tool.close()
    assert driver.closed_all is True
    assert tool.sessions == ()


async def test_browser_unavailable_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = FakeDriver()
    driver.start_error = BrowserUnavailableError("chromium missing")
    tool = BrowserTool(driver=driver, allowed_domains=("example.com",), resolver=public_resolver)
    result = await _call(
        tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
    )
    assert result.ok is False
    assert result.status is ToolResultStatus.OK
    assert result.error_code == "browser_unavailable"
    assert "chromium" in (result.error or "")

    # Lazy optional playwright import is not touched until ensure_available.
    class BrokenImportlib:
        def import_module(self, name: str) -> Any:
            raise ImportError("playwright not installed")

    monkeypatch.setattr(browser_module, "importlib", BrokenImportlib())
    backend = PlaywrightBrowserBackend()
    with pytest.raises(BrowserUnavailableError):
        await backend.ensure_available()

    lazy_tool = BrowserTool(
        backend=backend,
        allowed_domains=("example.com",),
        resolver=public_resolver,
    )
    lazy_result = await _call(
        lazy_tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
    )
    assert lazy_result.ok is False
    assert lazy_result.error_code == "browser_unavailable"


async def test_browser_timeout_maps_unknown_timeout() -> None:
    driver = FakeDriver()
    driver.click_sleep = 1.0
    tool = BrowserTool(
        driver=driver,
        allowed_domains=("example.com",),
        timeout_s=0.05,
        resolver=public_resolver,
    )
    ctx = _ctx()
    nav = await _call(
        tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
        ctx=ctx,
    )
    assert nav.ok is True
    result = await _call(
        tool,
        "browser.click",
        {"session_id": "s", "ref": "e1", "timeout": 0.05},
        ctx=ctx,
    )
    assert result.ok is False
    assert result.status is ToolResultStatus.UNKNOWN
    assert result.error_code == "timeout"
    assert "timeout" in (result.error or "")

    driver.navigate_sleep = 1.0
    nav_timeout = await _call(
        tool,
        "browser.navigate",
        {"session_id": "s2", "url": "https://example.com/", "timeout": 0.05},
        ctx=ctx,
    )
    assert nav_timeout.ok is False
    assert nav_timeout.status is ToolResultStatus.UNKNOWN
    assert nav_timeout.error_code == "timeout"


async def test_browser_screenshot_requires_blob_store() -> None:
    driver = FakeDriver()
    tool = BrowserTool(driver=driver, allowed_domains=("example.com",), resolver=public_resolver)
    ctx = _ctx()
    await _call(
        tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
        ctx=ctx,
    )
    result = await _call(
        tool,
        "browser.screenshot",
        {"session_id": "s"},
        ctx=ctx,
    )
    assert result.ok is False
    assert result.error_code == "handler_error"
    assert "blob_store" in (result.error or "")


async def test_browser_default_allowlist_fail_closed_and_wildcard_opt_in() -> None:
    driver = FakeDriver()
    default_tool = BrowserTool(driver=driver)
    denied = await _call(
        default_tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
    )
    assert denied.ok is False
    assert denied.error_code == "permission_denied"
    assert "allowlist" in (denied.error or "")
    assert not any(call[0] == "navigate" for call in driver.calls)

    empty_tool = BrowserTool(driver=driver, allowed_domains=())
    empty_denied = await _call(
        empty_tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
    )
    assert empty_denied.ok is False
    assert empty_denied.error_code == "permission_denied"

    wildcard_tool = BrowserTool(
        driver=driver,
        allowed_domains=("*",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    allowed = await _call(
        wildcard_tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
    )
    assert allowed.ok is True
    assert any(call[0] == "navigate" and call[2] == "https://example.com/" for call in driver.calls)


async def test_browser_ssrf_private_ips_dns_and_allow_private() -> None:
    private_urls = [
        "http://127.0.0.1/secret",
        "http://10.0.0.5/secret",
        "http://169.254.169.254/latest/meta-data",
        "http://224.0.0.1/multicast",
        "http://240.0.0.1/reserved",
        "http://[::1]/loopback",
    ]
    for url in private_urls:
        driver = FakeDriver()
        tool = BrowserTool(driver=driver, allowed_domains=("*",))
        result = await _call(
            tool,
            "browser.navigate",
            {"session_id": "s", "url": url},
        )
        assert result.ok is False, url
        assert result.error_code == "permission_denied", url
        assert "SSRF" in (result.error or "") or "denied" in (result.error or "")
        assert not any(call[0] == "navigate" for call in driver.calls), url

    # DNS resolving an allowed public name to loopback/private is denied.
    for address in ("127.0.0.1", "10.1.2.3", "fe80::1"):
        driver = FakeDriver()

        def private_resolver(host: str, port: int, addr: str = address) -> tuple[str, ...]:
            return (addr,)

        tool = BrowserTool(
            driver=driver,
            allowed_domains=("public.example",),
            resolver=private_resolver,
        )
        dns_denied = await _call(
            tool,
            "browser.navigate",
            {"session_id": "s", "url": "https://public.example/"},
        )
        assert dns_denied.ok is False
        assert dns_denied.error_code == "permission_denied"
        assert "SSRF" in (dns_denied.error or "")
        assert not any(call[0] == "navigate" for call in driver.calls)

    def broken_resolver(host: str, port: int) -> tuple[str, ...]:
        raise OSError("dns down")

    driver = FakeDriver()
    dns_tool = BrowserTool(
        driver=driver,
        allowed_domains=("public.example",),
        resolver=broken_resolver,
    )
    dns_failed = await _call(
        dns_tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://public.example/"},
    )
    assert dns_failed.ok is False
    assert dns_failed.error_code == "permission_denied"
    assert "DNS" in (dns_failed.error or "")

    # allow_private is explicit test-only opt-in; allowlist still enforced.
    driver = FakeDriver()
    driver.final_url = "http://127.0.0.1:8080/landing"
    allow_private_tool = BrowserTool(
        driver=driver,
        allowed_domains=("127.0.0.1",),
        allow_private=True,
    )
    allowed_private = await _call(
        allow_private_tool,
        "browser.navigate",
        {"session_id": "s", "url": "http://127.0.0.1:8080/start"},
    )
    assert allowed_private.ok is True
    assert any(call[0] == "navigate" for call in driver.calls)

    disallowed_private = await _call(
        allow_private_tool,
        "browser.navigate",
        {"session_id": "s2", "url": "http://127.0.0.2/start"},
    )
    assert disallowed_private.ok is False
    assert disallowed_private.error_code == "permission_denied"


async def test_browser_redirect_and_click_type_final_url_rechecked() -> None:
    # Redirect from allowed public host to private/link-local is rejected.
    driver = FakeDriver()
    driver.final_url = "http://169.254.169.254/latest/meta-data"
    tool = BrowserTool(
        driver=driver,
        allowed_domains=("example.com",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    redirect = await _call(
        tool,
        "browser.navigate",
        {"session_id": "r", "url": "https://example.com/start"},
    )
    assert redirect.ok is False
    assert redirect.error_code == "permission_denied"
    assert "redirect" in (redirect.error or "") or "SSRF" in (redirect.error or "")
    assert "r" in driver.closed_sessions
    assert "r" not in tool.sessions

    # Click/type that land outside allowlist or private network are rejected.
    driver2 = FakeDriver()
    tool2 = BrowserTool(
        driver=driver2,
        allowed_domains=("example.com",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    ctx = _ctx()
    nav = await _call(
        tool2,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
        ctx=ctx,
    )
    assert nav.ok is True
    driver2.click_url = "https://evil.com/after-click"
    click = await _call(
        tool2,
        "browser.click",
        {"session_id": "s", "ref": "e1"},
        ctx=ctx,
    )
    assert click.ok is False
    assert click.error_code == "permission_denied"
    assert "allowlist" in (click.error or "")

    driver3 = FakeDriver()
    tool3 = BrowserTool(
        driver=driver3,
        allowed_domains=("*",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    nav3 = await _call(
        tool3,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
        ctx=ctx,
    )
    assert nav3.ok is True
    driver3.type_url = "http://127.0.0.1/internal"
    typed = await _call(
        tool3,
        "browser.type",
        {"session_id": "s", "ref": "e1", "text": "x"},
        ctx=ctx,
    )
    assert typed.ok is False
    assert typed.error_code == "permission_denied"
    assert "SSRF" in (typed.error or "")


class NoRouteDriver:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def start(self) -> None:
        self.calls.append("start")

    async def navigate(self, session_id: str, url: str) -> dict[str, Any]:
        self.calls.append("navigate")
        return {"url": url, "title": "x"}

    async def snapshot(self, session_id: str) -> dict[str, Any]:
        return {"snapshot": "", "refs": {}}

    async def close(self) -> None:
        return None


async def test_browser_route_guard_blocks_subresources_redirect_and_dns_private() -> None:
    # Subresource disallowed by allowlist during navigate.
    driver = FakeDriver()
    tool = BrowserTool(
        driver=driver,
        allowed_domains=("example.com",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    driver.extra_requests = ["https://cdn.evil.com/script.js"]
    result = await _call(
        tool,
        "browser.navigate",
        {"session_id": "sub1", "url": "https://example.com/"},
    )
    assert result.ok is False
    assert result.error_code == "permission_denied"
    assert "allowlist" in (result.error or "")
    assert "sub1" in driver.closed_sessions
    assert "sub1" not in tool.sessions

    # Subresource private IP denied by SSRF while allowlist wildcard allows host.
    driver2 = FakeDriver()
    tool2 = BrowserTool(
        driver=driver2,
        allowed_domains=("*",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    driver2.extra_requests = ["http://10.0.0.8/internal"]
    private_sub = await _call(
        tool2,
        "browser.navigate",
        {"session_id": "sub2", "url": "https://example.com/"},
    )
    assert private_sub.ok is False
    assert private_sub.error_code == "permission_denied"
    assert "SSRF" in (private_sub.error or "")
    assert "sub2" in driver2.closed_sessions

    # DNS-resolved private subresource denied.
    driver3 = FakeDriver()

    def mixed_resolver(host: str, port: int) -> tuple[str, ...]:
        if host == "cdn.example.com":
            return ("127.0.0.1",)
        return ("93.184.216.34",)

    tool3 = BrowserTool(
        driver=driver3,
        allowed_domains=("*.example.com",),
        resolver=mixed_resolver,
    )
    driver3.extra_requests = ["https://cdn.example.com/image.png"]
    dns_private = await _call(
        tool3,
        "browser.navigate",
        {"session_id": "sub3", "url": "https://example.com/"},
    )
    assert dns_private.ok is False
    assert dns_private.error_code == "permission_denied"
    assert "SSRF" in (dns_private.error or "")
    assert "sub3" in driver3.closed_sessions

    # Redirect request rejected by route guard during navigate.
    driver4 = FakeDriver()
    tool4 = BrowserTool(
        driver=driver4,
        allowed_domains=("*",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    driver4.extra_requests = ["http://169.254.169.254/latest/meta-data"]
    redirect = await _call(
        tool4,
        "browser.navigate",
        {"session_id": "red", "url": "https://example.com/redirect"},
    )
    assert redirect.ok is False
    assert redirect.error_code == "permission_denied"
    assert "SSRF" in (redirect.error or "")
    assert "red" in driver4.closed_sessions


async def test_browser_route_guard_blocks_click_and_type_subresource() -> None:
    ctx = _ctx()
    driver = FakeDriver()
    tool = BrowserTool(
        driver=driver,
        allowed_domains=("*",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    nav = await _call(
        tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
        ctx=ctx,
    )
    assert nav.ok is True
    driver.extra_requests = ["http://127.0.0.1/exfil"]
    click = await _call(
        tool,
        "browser.click",
        {"session_id": "s", "ref": "e1"},
        ctx=ctx,
    )
    assert click.ok is False
    assert click.error_code == "permission_denied"
    assert "SSRF" in (click.error or "")
    assert "s" in driver.closed_sessions
    assert "s" not in tool.sessions

    driver2 = FakeDriver()
    tool2 = BrowserTool(
        driver=driver2,
        allowed_domains=("example.com",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    nav2 = await _call(
        tool2,
        "browser.navigate",
        {"session_id": "s2", "url": "https://example.com/"},
        ctx=ctx,
    )
    assert nav2.ok is True
    driver2.extra_requests = ["https://evil.com/beacon"]
    typed = await _call(
        tool2,
        "browser.type",
        {"session_id": "s2", "ref": "e1", "text": "x"},
        ctx=ctx,
    )
    assert typed.ok is False
    assert typed.error_code == "permission_denied"
    assert "allowlist" in (typed.error or "")
    assert "s2" in driver2.closed_sessions


async def test_browser_driver_without_route_api_fail_closed() -> None:
    driver = NoRouteDriver()
    tool = BrowserTool(
        driver=driver,
        allowed_domains=("example.com",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    result = await _call(
        tool,
        "browser.navigate",
        {"session_id": "s", "url": "https://example.com/"},
    )
    assert result.ok is False
    assert result.status is ToolResultStatus.OK
    assert result.error_code == "browser_unavailable"
    assert "route" in (result.error or "").lower()
    assert "navigate" not in driver.calls


class _FakeRequest:
    def __init__(self, url: str) -> None:
        self.url = url


class _FakeRoute:
    def __init__(self, request: _FakeRequest) -> None:
        self.request = request
        self.aborted = False
        self.continued = False

    async def abort(self, code: str | None = None) -> None:
        self.aborted = True

    async def continue_(self) -> None:
        self.continued = True


class _FakePage:
    subresources: list[str] = []
    last_page: _FakePage | None = None

    def __init__(self) -> None:
        _FakePage.last_page = self
        self.url = ""
        self.handler: Any = None
        self.pattern: str | None = None
        self.routes: list[_FakeRoute] = []
        self.closed = False

    def route(self, pattern: str, handler: Any) -> None:
        self.pattern = pattern
        self.handler = handler

    async def goto(self, url: str, wait_until: str | None = None) -> None:
        self.url = url
        urls = [url, *self.subresources]
        self.subresources = []
        for target in urls:
            route = _FakeRoute(_FakeRequest(target))
            self.routes.append(route)
            assert self.handler is not None
            await self.handler(route, route.request)

    async def title(self) -> str:
        return "Fake"

    async def close(self) -> None:
        self.closed = True


class _FakeContext:
    def __init__(self) -> None:
        self.page = _FakePage()

    async def new_page(self) -> _FakePage:
        return self.page

    async def close(self) -> None:
        await self.page.close()


class _FakeBrowser:
    def __init__(self) -> None:
        self.context = _FakeContext()

    async def new_context(self) -> _FakeContext:
        return self.context

    async def close(self) -> None:
        await self.context.close()


class _FakeChromium:
    async def launch(self, **kwargs: Any) -> _FakeBrowser:
        return _FakeBrowser()


class _FakePlaywright:
    def __init__(self) -> None:
        self.chromium = _FakeChromium()


async def test_default_playwright_driver_installs_route_guard_and_aborts() -> None:
    fake_pw = _FakePlaywright()
    _FakePage.subresources = ["http://10.0.0.9/subresource"]
    tool = BrowserTool(
        driver=fake_pw,
        allowed_domains=("*",),
        resolver=lambda host, port: ("93.184.216.34",),
    )
    result = await _call(
        tool,
        "browser.navigate",
        {"session_id": "pw", "url": "https://example.com/"},
    )
    assert result.ok is False
    assert result.error_code == "permission_denied"
    assert "SSRF" in (result.error or "")
    page = _FakePage.last_page
    assert page is not None
    assert page.pattern == "**/*"
    assert any(
        route.request.url == "http://10.0.0.9/subresource" and route.aborted
        for route in page.routes
    )
    assert any(
        route.request.url == "https://example.com/" and route.continued for route in page.routes
    )
