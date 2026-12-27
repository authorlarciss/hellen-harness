"""tau/beta: async non-blocking DNS validation for browser route guard."""

from __future__ import annotations

import asyncio
import socket
import time
from typing import Any

import pytest

from hellen_harness.beta.public.browser import (
    BrowserPolicyError,
    BrowserRouteGuard,
    make_route_handler,
    validate_browser_url,
    validate_browser_url_async,
)
from hellen_harness.psi.contracts.alpha import (
    ToolCall,
    ToolContext,
    ToolSpec,
)
from hellen_harness.psi.contracts.beta import (
    ToolDispatcher,
    ToolRegistry,
    async_validate_browser_url,
)
from hellen_harness.psi.contracts.beta import (
    validate_browser_url_async as exported_validate_browser_url_async,
)


class AllowGate:
    def check(self, spec: ToolSpec, call: ToolCall, context: ToolContext) -> bool:
        return True


class _Route:
    def __init__(self, url: str, *, sync: bool = False) -> None:
        self.url = url
        self.sync = sync
        self.aborted = False
        self.abort_code: str | None = None
        self.continued = False
        self.abort: Any = self._abort_async
        self.continue_: Any = self._continue_async
        if sync:
            self.abort = self._abort_sync
            self.continue_ = self._continue_sync

    async def _abort_async(self, code: str | None = None) -> None:
        self.aborted = True
        self.abort_code = code

    async def _continue_async(self) -> None:
        self.continued = True

    def _abort_sync(self, code: str | None = None) -> None:
        self.aborted = True
        self.abort_code = code

    def _continue_sync(self) -> None:
        self.continued = True


async def _make_route(url: str, *, sync: bool = False) -> _Route:
    return _Route(url, sync=sync)


async def test_async_resolver_allowlist_private_and_sync_public_api() -> None:
    calls: list[tuple[str, int]] = []

    async def resolver(host: str, port: int) -> tuple[str, ...]:
        calls.append((host, port))
        await asyncio.sleep(0)
        return ("93.184.216.34",)

    host, port, addresses = await validate_browser_url_async(
        "https://public.example/path",
        ("public.example",),
        resolver=resolver,
    )
    assert (host, port, addresses) == ("public.example", 443, ("93.184.216.34",))
    assert calls == [("public.example", 443)]
    assert async_validate_browser_url is validate_browser_url_async
    assert exported_validate_browser_url_async is validate_browser_url_async

    guard = BrowserRouteGuard(("public.example",), resolver=resolver)
    assert await guard.check_async("https://public.example/") is None
    assert await guard.allow_async("https://public.example/a") is True
    await guard.authorize_async("https://public.example/b")
    assert guard.error is None
    assert guard.rejected_urls == []
    assert await guard.acheck("https://public.example/") is None
    assert await guard.aallow("https://public.example/") is True

    async def private_resolver(host: str, port: int) -> tuple[str, ...]:
        del host, port
        return ("127.0.0.1",)

    with pytest.raises(BrowserPolicyError, match="SSRF"):
        await validate_browser_url_async(
            "https://public.example/",
            ("public.example",),
            resolver=private_resolver,
        )
    private_guard = BrowserRouteGuard(("public.example",), resolver=private_resolver)
    error = await private_guard.check_async("https://public.example/secret")
    assert error is not None and "SSRF" in error
    assert private_guard.error == error
    assert private_guard.rejected_urls == ["https://public.example/secret"]
    with pytest.raises(BrowserPolicyError, match="SSRF"):
        await private_guard.authorize_async("https://public.example/secret")

    # Sync public API is preserved and still validates allowlist/SSRF.
    assert validate_browser_url(
        "https://public.example/",
        ("public.example",),
        resolver=lambda h, p: ("93.184.216.34",),
    ) == ("public.example", 443, ("93.184.216.34",))
    sync_guard = BrowserRouteGuard(
        ("public.example",),
        resolver=lambda h, p: ("127.0.0.1",),
    )
    sync_error = sync_guard.check("https://public.example/")
    assert sync_error is not None and "SSRF" in sync_error
    assert sync_guard.allow("https://public.example/") is False
    with pytest.raises(BrowserPolicyError):
        sync_guard.authorize("https://public.example/")
    assert sync_guard("https://public.example/") is False

    # Documentation explicitly calls out DNS pinning/TOCTOU residual risk.
    combined_docs = (
        (validate_browser_url.__doc__ or "")
        + (validate_browser_url_async.__doc__ or "")
        + (BrowserRouteGuard.__doc__ or "")
    ).lower()
    assert "pinning" in combined_docs
    assert "toctou" in combined_docs
    assert "rebinding" in combined_docs


async def test_dns_failure_fail_closed_for_default_async_and_route_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failing_resolver(host: str, port: int) -> tuple[str, ...]:
        del host, port
        raise OSError("async dns down")

    with pytest.raises(BrowserPolicyError, match="DNS"):
        await validate_browser_url_async(
            "https://public.example/",
            ("public.example",),
            resolver=failing_resolver,
        )

    async def empty_resolver(host: str, port: int) -> tuple[str, ...]:
        del host, port
        return ()

    with pytest.raises(BrowserPolicyError, match="no addresses"):
        await validate_browser_url_async(
            "https://public.example/",
            ("public.example",),
            resolver=empty_resolver,
        )

    def broken_getaddrinfo(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise socket.gaierror("gaierror down")

    monkeypatch.setattr(socket, "getaddrinfo", broken_getaddrinfo)
    with pytest.raises(BrowserPolicyError, match="DNS"):
        await validate_browser_url_async(
            "https://public.example/",
            ("public.example",),
        )

    guard = BrowserRouteGuard(("public.example",))
    route = await _make_route("https://public.example/")
    handler = make_route_handler(guard)
    assert await handler(route, route) is False
    assert route.aborted is True
    assert route.abort_code == "blockedbyclient"
    assert route.continued is False
    assert guard.error is not None and "DNS" in guard.error
    assert guard.rejected_urls == ["https://public.example/"]


async def test_route_handler_uses_async_resolver_and_supports_sync_route_methods() -> None:
    resolver_calls: list[str] = []

    async def resolver(host: str, port: int) -> tuple[str, ...]:
        resolver_calls.append(host)
        await asyncio.sleep(0)
        if host == "private.example":
            return ("10.1.2.3",)
        return ("93.184.216.34",)

    guard = BrowserRouteGuard(("*.example",), resolver=resolver)
    handler = make_route_handler(guard)

    allowed_route = await _make_route("https://public.example/")
    assert await handler(allowed_route, allowed_route) is True
    assert allowed_route.continued is True
    assert allowed_route.aborted is False
    assert guard.error is None

    # Async route methods + private DNS rejected.
    private_route = await _make_route("https://private.example/secret")
    assert await handler(private_route, private_route) is False
    assert private_route.aborted is True
    assert "SSRF" in (guard.error or "")
    assert "https://private.example/secret" in guard.rejected_urls

    # Disallowed host rejected before DNS resolution.
    calls_before = len(resolver_calls)
    disallowed_route = await _make_route("https://evil.test/")
    assert await handler(disallowed_route, disallowed_route) is False
    assert disallowed_route.aborted is True
    assert "allowlist" in (guard.error or "")
    assert len(resolver_calls) == calls_before

    # Sync route.abort/continue_ methods are supported by the async handler.
    sync_guard = BrowserRouteGuard(("public.example",), resolver=resolver)
    sync_handler = make_route_handler(sync_guard)
    sync_route = await _make_route("https://public.example/sync", sync=True)
    assert await sync_handler(sync_route, sync_route) is True
    assert sync_route.continued is True
    sync_bad = await _make_route("https://other.example/sync", sync=True)
    assert await sync_handler(sync_bad, sync_bad) is False
    assert sync_bad.aborted is True

    # Sync-only guard object is also handled (async/sync guard compatibility).
    class SyncGuard:
        def __init__(self) -> None:
            self.error: str | None = None

        def check(self, url: str) -> str | None:
            if "bad" in url:
                self.error = "blocked"
                return "blocked"
            return None

    sync_only = SyncGuard()
    sync_only_handler = make_route_handler(sync_only)  # type: ignore[arg-type]
    good = await _make_route("https://good.example/")
    assert await sync_only_handler(good, good) is True
    assert good.continued is True
    bad = await _make_route("https://bad.example/")
    assert await sync_only_handler(bad, bad) is False
    assert bad.aborted is True
    assert sync_only.error == "blocked"


async def test_route_handler_redirect_rechecked_with_async_resolver() -> None:
    async def resolver(host: str, port: int) -> tuple[str, ...]:
        del port
        await asyncio.sleep(0)
        if host == "private.example":
            return ("127.0.0.1",)
        return ("93.184.216.34",)

    guard = BrowserRouteGuard(("*.example",), resolver=resolver)
    handler = make_route_handler(guard)
    initial = await _make_route("https://public.example/start")
    assert await handler(initial, initial) is True
    assert initial.continued is True
    # Redirect to a disallowed host is rejected.
    redirect = await _make_route("http://127.0.0.1/admin")
    assert await handler(redirect, redirect) is False
    assert redirect.aborted is True
    assert "allowlist" in (guard.error or "") or "SSRF" in (guard.error or "")
    # Redirect to an allowlisted host resolving private is rejected.
    redirect_private = await _make_route("https://private.example/admin")
    assert await handler(redirect_private, redirect_private) is False
    assert redirect_private.aborted is True
    assert "SSRF" in (guard.error or "")


async def test_async_dns_does_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default loop.getaddrinfo path must not block loop ticks.
    def slow_getaddrinfo(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        time.sleep(0.2)
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("93.184.216.34", 443),
            )
        ]

    monkeypatch.setattr(socket, "getaddrinfo", slow_getaddrinfo)
    ticks = 0
    done = False

    async def ticker() -> None:
        nonlocal ticks
        while not done:
            ticks += 1
            await asyncio.sleep(0.01)

    task = asyncio.create_task(ticker())
    try:
        host, port, addresses = await validate_browser_url_async(
            "https://public.example/",
            ("public.example",),
        )
    finally:
        done = True
        await task
    assert (host, port, addresses) == ("public.example", 443, ("93.184.216.34",))
    assert ticks >= 5

    # Sync resolver is offloaded via asyncio.to_thread and also doesn't block.
    ticks_sync = 0
    done_sync = False

    def slow_sync_resolver(host: str, port: int) -> tuple[str, ...]:
        del host, port
        time.sleep(0.2)
        return ("93.184.216.34",)

    async def ticker_sync() -> None:
        nonlocal ticks_sync
        while not done_sync:
            ticks_sync += 1
            await asyncio.sleep(0.01)

    task_sync = asyncio.create_task(ticker_sync())
    try:
        await validate_browser_url_async(
            "https://public.example/",
            ("public.example",),
            resolver=slow_sync_resolver,
        )
    finally:
        done_sync = True
        await task_sync
    assert ticks_sync >= 5


class _AsyncDriver:
    def __init__(self) -> None:
        self.guard: BrowserRouteGuard | None = None
        self.calls: list[tuple[str, ...]] = []

    def set_route_guard(self, guard: BrowserRouteGuard) -> None:
        self.guard = guard

    async def start(self) -> None:
        return None

    async def navigate(self, session_id: str, url: str) -> dict[str, Any]:
        self.calls.append((session_id, url))
        return {"url": url, "title": "ok"}

    async def snapshot(self, session_id: str) -> dict[str, Any]:
        return {"snapshot": "", "refs": {}}

    async def close_session(self, session_id: str) -> None:
        del session_id

    async def close(self) -> None:
        return None


async def test_browser_tool_uses_async_resolver_path() -> None:
    from hellen_harness.beta.public.browser import BrowserTool

    resolver_calls: list[str] = []

    async def resolver(host: str, port: int) -> tuple[str, ...]:
        resolver_calls.append(host)
        await asyncio.sleep(0)
        return ("93.184.216.34",)

    driver = _AsyncDriver()
    tool = BrowserTool(
        driver=driver,
        allowed_domains=("example.com",),
        resolver=resolver,
    )
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=AllowGate(),
    )
    result = await dispatcher.execute(
        ToolCall(
            id="nav1",
            name="browser.navigate",
            arguments={"session_id": "s1", "url": "https://example.com/"},
        ),
        ToolContext(scopes=frozenset({"browser"})),
    )
    assert result.ok is True
    assert result.output["url"] == "https://example.com/"
    assert resolver_calls
    assert all(host == "example.com" for host in resolver_calls)
    assert driver.guard is not None
