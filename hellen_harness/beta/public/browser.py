"""Direct Playwright browser adapter (optional lazy dependency, no MCP).

Security note: URL validation resolves DNS at check time but does not pin the
resolved IP to the browser's later socket connection; DNS rebinding/TOCTOU
between validation and connect is a documented residual risk. Async paths use
loop.getaddrinfo / asyncio.to_thread so DNS validation never blocks the event
loop, and every route/redirect is re-validated with fail-closed DNS errors.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import importlib
import inspect
import ipaddress
import re
import socket
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from hellen_storage.psi.contracts.alpha import IBlobStore

from hellen_harness.psi.contracts.alpha import (
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)

DEFAULT_BROWSER_TIMEOUT_S = 30.0
DEFAULT_MAX_TEXT_BYTES = 200_000
_REF_RE = re.compile(r"\[ref=([A-Za-z0-9_-]+)\]")


class BrowserError(RuntimeError):
    """Base browser adapter error."""


class BrowserUnavailableError(BrowserError):
    error_code = "browser_unavailable"


class BrowserPolicyError(BrowserError):
    error_code = "permission_denied"


class BrowserSessionError(BrowserError):
    error_code = "handler_error"


BrowserResolver = Callable[[str, int], Sequence[str] | Awaitable[Sequence[str]]]


def _validate_timeout(value: float | None, *, what: str = "timeout") -> float:
    if value is None:
        return DEFAULT_BROWSER_TIMEOUT_S
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{what} must be positive")
    return float(value)


def _owner_key(context: ToolContext) -> str:
    meta = context.metadata or {}
    raw = meta.get("browser_owner") or meta.get("owner")
    if raw is not None and str(raw).strip():
        return str(raw)
    actor = context.actor.value if hasattr(context.actor, "value") else str(context.actor)
    session = str(context.session_id) if context.session_id is not None else ""
    return f"{actor}:{session}"


def _normalize_domains(raw: Sequence[str] | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    patterns: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("browser allowed_domains must contain non-empty strings")
        value = item.strip().lower().rstrip(".")
        if value.startswith("*.") and len(value) > 2:
            patterns.append("*." + value[2:])
        elif value == "*":
            patterns.append("*")
        else:
            patterns.append(value)
    return tuple(patterns)


def browser_host_allowed(url: str, allowed_domains: Sequence[str] | None) -> bool:
    if not allowed_domains:
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower().rstrip(".")
    for pattern in allowed_domains:
        normalized = pattern.lower().rstrip(".")
        if normalized == "*" or host == normalized:
            return True
        if normalized.startswith("*."):
            base = normalized[2:]
            if host == base or host.endswith("." + base):
                return True
    return False


def _forbidden_ip_reason(address: str) -> str | None:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return "invalid IP address"
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        return "loopback"
    if ip.is_private:
        return "private"
    if ip.is_link_local:
        return "link-local"
    if ip.is_multicast:
        return "multicast"
    if ip.is_unspecified:
        return "unspecified"
    if ip.is_reserved:
        return "reserved"
    if not ip.is_global:
        return "non-global"
    return None


def _resolve_browser_host(
    host: str,
    port: int,
    resolver: BrowserResolver | None,
) -> tuple[str, ...]:
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        return (str(literal),)
    if resolver is not None:
        try:
            raw_resolved = resolver(host, port)
            if inspect.isawaitable(raw_resolved):
                close = getattr(raw_resolved, "close", None)
                if callable(close):
                    close()
                raise BrowserPolicyError("browser async DNS resolver requires async validation")
            resolved = tuple(str(item) for item in raw_resolved)
        except BrowserPolicyError:
            raise
        except Exception as error:  # noqa: BLE001
            raise BrowserPolicyError(
                f"browser DNS resolution failed for {host!r}: {error}"
            ) from error
        if not resolved:
            raise BrowserPolicyError(f"browser host {host!r} resolved to no addresses")
        return resolved
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as error:
        raise BrowserPolicyError(f"browser DNS resolution failed for {host!r}: {error}") from error
    addresses: list[str] = []
    for info in infos:
        address = str(info[4][0])
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise BrowserPolicyError(f"browser host {host!r} resolved to no addresses")
    return tuple(addresses)


def _parse_browser_url_target(
    url: str,
    allowed_domains: Sequence[str] | None,
) -> tuple[str, str, int]:
    try:
        parsed = urlsplit(url)
    except ValueError as error:
        raise BrowserPolicyError(f"browser URL is invalid: {error}") from error
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise BrowserPolicyError(f"browser URL scheme {parsed.scheme!r} is not allowed")
    if parsed.username is not None or parsed.password is not None:
        raise BrowserPolicyError("browser URL must not contain credentials")
    host = parsed.hostname
    if host is None or not host.strip():
        raise BrowserPolicyError("browser URL requires host")
    host = host.lower().rstrip(".")
    if not browser_host_allowed(url, allowed_domains):
        raise BrowserPolicyError(f"browser URL domain is not allowlisted: {url}")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as error:
        raise BrowserPolicyError(f"browser URL has invalid port: {error}") from error
    return scheme, host, port


async def _resolve_browser_host_async(
    host: str,
    port: int,
    resolver: BrowserResolver | None,
) -> tuple[str, ...]:
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        return (str(literal),)
    if resolver is not None:
        try:
            if inspect.iscoroutinefunction(resolver):
                raw_resolved = await resolver(host, port)
            else:
                raw_resolved = await asyncio.to_thread(resolver, host, port)
                if inspect.isawaitable(raw_resolved):
                    raw_resolved = await raw_resolved
            resolved = tuple(str(item) for item in raw_resolved)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - DNS/plugin resolver fail closed
            raise BrowserPolicyError(
                f"browser DNS resolution failed for {host!r}: {error}"
            ) from error
        if not resolved:
            raise BrowserPolicyError(f"browser host {host!r} resolved to no addresses")
        return resolved
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 - DNS failure fail closed
        raise BrowserPolicyError(f"browser DNS resolution failed for {host!r}: {error}") from error
    addresses: list[str] = []
    for info in infos:
        address = str(info[4][0])
        if address not in addresses:
            addresses.append(address)
    if not addresses:
        raise BrowserPolicyError(f"browser host {host!r} resolved to no addresses")
    return tuple(addresses)


def validate_browser_url(
    url: str,
    allowed_domains: Sequence[str] | None,
    *,
    allow_private: bool = False,
    resolver: BrowserResolver | None = None,
) -> tuple[str, int, tuple[str, ...]]:
    """Validate scheme, credentials, allowlist, DNS and SSRF/private networks.

    Sync public API. DNS resolution here is blocking (resolver/socket.getaddrinfo);
    async callers should use validate_browser_url_async. Validation resolves the
    host but does not pin the resolved IP to the later browser connection: DNS
    rebinding/TOCTOU between validation and connection remains a residual risk
    mitigated by route guards re-validating every request/redirect.
    """
    _scheme, host, port = _parse_browser_url_target(url, allowed_domains)
    addresses = _resolve_browser_host(host, port, resolver)
    if not allow_private:
        for address in addresses:
            reason = _forbidden_ip_reason(address)
            if reason is not None:
                raise BrowserPolicyError(f"browser SSRF denied {host!r} -> {address!r}: {reason}")
    return host, port, addresses


async def validate_browser_url_async(
    url: str,
    allowed_domains: Sequence[str] | None,
    *,
    allow_private: bool = False,
    resolver: BrowserResolver | None = None,
) -> tuple[str, int, tuple[str, ...]]:
    """Async URL validation with non-blocking DNS resolution.

    Default DNS uses loop.getaddrinfo; injected sync/async resolvers are called
    without blocking the event loop (async resolver awaited directly, sync
    resolver executed via asyncio.to_thread). Any resolver/DNS error fails closed.

    Residual risk documented explicitly: we validate resolved addresses but do
    not perform DNS pinning for the browser's later connection. A malicious DNS
    zone can rebind between validation and connect (TOCTOU); route guards
    re-check every navigation/subresource/redirect but cannot guarantee the
    browser resolves to the same IP without transport-level IP pinning.
    """
    _scheme, host, port = _parse_browser_url_target(url, allowed_domains)
    addresses = await _resolve_browser_host_async(host, port, resolver)
    if not allow_private:
        for address in addresses:
            reason = _forbidden_ip_reason(address)
            if reason is not None:
                raise BrowserPolicyError(f"browser SSRF denied {host!r} -> {address!r}: {reason}")
    return host, port, addresses


async_validate_browser_url = validate_browser_url_async


class BrowserRouteGuard:
    """Per-session guard for every browser network request (allowlist + SSRF).

    Sync methods are retained for public/sync compatibility. Playwright route
    handlers and async browser paths use check_async/allow_async/authorize_async,
    which resolve DNS via loop.getaddrinfo or asyncio.to_thread without blocking
    the event loop. DNS results are not pinned to the subsequent browser
    connection (DNS rebinding/TOCTOU residual); every route/redirect is still
    re-validated and DNS failures fail closed.
    """

    def __init__(
        self,
        allowed_domains: Sequence[str] | None,
        *,
        allow_private: bool = False,
        resolver: BrowserResolver | None = None,
    ) -> None:
        self.allowed_domains = _normalize_domains(allowed_domains)
        self.allow_private = allow_private
        self.resolver = resolver
        self.error: str | None = None
        self.rejected_urls: list[str] = []

    def _record_rejection(self, url: str, message: str) -> str:
        self.error = message
        self.rejected_urls.append(url)
        return message

    def check(self, url: str) -> str | None:
        try:
            validate_browser_url(
                url,
                self.allowed_domains,
                allow_private=self.allow_private,
                resolver=self.resolver,
            )
        except BrowserPolicyError as error:
            return self._record_rejection(url, str(error))
        return None

    async def check_async(self, url: str) -> str | None:
        try:
            await validate_browser_url_async(
                url,
                self.allowed_domains,
                allow_private=self.allow_private,
                resolver=self.resolver,
            )
        except BrowserPolicyError as error:
            return self._record_rejection(url, str(error))
        return None

    def allow(self, url: str) -> bool:
        return self.check(url) is None

    async def allow_async(self, url: str) -> bool:
        return await self.check_async(url) is None

    def authorize(self, url: str) -> None:
        error = self.check(url)
        if error is not None:
            raise BrowserPolicyError(error)

    async def authorize_async(self, url: str) -> None:
        error = await self.check_async(url)
        if error is not None:
            raise BrowserPolicyError(error)

    def __call__(self, url: str) -> bool:
        return self.allow(url)

    # Async-friendly aliases for callers that prefer short names.
    async_check = check_async
    validate_async = check_async
    acheck = check_async
    aallow = allow_async
    aauthorize = authorize_async


def _request_url_from_route(route: Any, request: Any = None) -> str | None:
    if request is not None:
        raw = getattr(request, "url", None)
        return raw if isinstance(raw, str) else None
    if isinstance(route, str):
        return route
    request_obj = getattr(route, "request", None)
    if request_obj is not None:
        raw = getattr(request_obj, "url", None)
        if isinstance(raw, str):
            return raw
    raw = getattr(route, "url", None)
    return raw if isinstance(raw, str) else None


async def _maybe_call(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def _guard_check_async(guard: Any, url: str) -> str | None:
    check_async = getattr(guard, "check_async", None)
    if callable(check_async):
        raw = await _maybe_call(check_async(url))
    else:
        check = getattr(guard, "check", None)
        if callable(check):
            raw = await _maybe_call(check(url))
        else:
            allow_async = getattr(guard, "allow_async", None)
            if callable(allow_async):
                allowed = bool(await _maybe_call(allow_async(url)))
                raw = (
                    None
                    if allowed
                    else str(getattr(guard, "error", None) or "browser request rejected")
                )
            else:
                allow = getattr(guard, "allow", None)
                if callable(allow):
                    allowed = bool(await _maybe_call(allow(url)))
                    raw = (
                        None
                        if allowed
                        else str(getattr(guard, "error", None) or "browser request rejected")
                    )
                else:
                    raw = await _maybe_call(guard(url))
    if isinstance(raw, bool):
        if raw:
            return None
        return str(getattr(guard, "error", None) or "browser request rejected")
    if raw is None:
        return None
    return str(raw)


def make_route_handler(guard: BrowserRouteGuard) -> Any:
    """Build Playwright-compatible route handler with continue/abort semantics.

    The returned coroutine handler works with Playwright async routes and with
    sync/async route.abort/route.continue_ fakes; guard checks use the async
    DNS path and never block the event loop on getaddrinfo.
    """

    async def handler(route_or_url: Any, request: Any = None) -> bool:
        route: Any | None = None
        if (
            request is not None
            or not isinstance(route_or_url, str)
            and (
                callable(getattr(route_or_url, "abort", None))
                or callable(getattr(route_or_url, "continue_", None))
                or callable(getattr(route_or_url, "continue", None))
            )
        ):
            route = route_or_url
        url = _request_url_from_route(route_or_url, request)
        if not url:
            guard.error = "browser route request is missing URL"
            guard.rejected_urls.append("<missing>")
            if route is not None:
                abort = getattr(route, "abort", None)
                if callable(abort):
                    with contextlib.suppress(Exception):
                        try:
                            await _maybe_call(abort("blockedbyclient"))
                        except TypeError:
                            await _maybe_call(abort())
            return False
        error = await _guard_check_async(guard, url)
        if error is not None:
            if route is not None:
                abort = getattr(route, "abort", None)
                if callable(abort):
                    with contextlib.suppress(Exception):
                        try:
                            await _maybe_call(abort("blockedbyclient"))
                        except TypeError:
                            await _maybe_call(abort())
            return False
        if route is not None:
            cont = getattr(route, "continue_", None)
            if not callable(cont):
                cont = getattr(route, "continue", None)
            if callable(cont):
                with contextlib.suppress(Exception):
                    await _maybe_call(cont())
        return True

    return handler


class BrowserBackend:
    """Abstract high-level browser backend for BrowserTool."""

    allowed_domains: tuple[str, ...] = ()
    timeout_s: float = DEFAULT_BROWSER_TIMEOUT_S
    allow_private: bool = False
    resolver: BrowserResolver | None = None

    async def ensure_available(self) -> None:
        return None

    async def navigate(self, session_id: str, url: str) -> dict[str, Any]:
        raise NotImplementedError

    async def snapshot(
        self,
        session_id: str,
        *,
        depth: int | None = None,
        boxes: bool = False,
    ) -> dict[str, Any]:
        raise NotImplementedError

    async def click(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    async def type_text(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
        text: str,
    ) -> dict[str, Any]:
        raise NotImplementedError

    async def read_text(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
    ) -> str:
        raise NotImplementedError

    async def screenshot(self, session_id: str, *, full_page: bool = False) -> bytes:
        raise NotImplementedError

    async def close_session(self, session_id: str) -> None:
        return None

    async def close(self) -> None:
        return None


class _PlaywrightDriver:
    """Playwright API driver (default lazy import or injected Playwright-like fake)."""

    def __init__(
        self,
        factory: Any | None = None,
        *,
        headless: bool = True,
        launch_args: Sequence[str] | None = None,
    ) -> None:
        self._factory = factory
        self._headless = headless
        self._launch_args = list(launch_args) if launch_args is not None else []
        self._playwright: Any | None = None
        self._browser: Any | None = None
        self._owned_playwright = False
        self._contexts: dict[str, Any] = {}
        self._pages: dict[str, Any] = {}
        self._urls: dict[str, str] = {}
        self._refs: dict[str, dict[str, dict[str, str]]] = {}
        self._route_guards: dict[str, BrowserRouteGuard] = {}
        self._closed = False

    def set_route_guard(self, session_id: str, guard: BrowserRouteGuard) -> None:
        self._route_guards[session_id] = guard

    async def start(self) -> None:
        if self._browser is not None:
            return
        if self._closed:
            raise BrowserUnavailableError("browser backend is closed")
        playwright_obj: Any
        if self._factory is None:
            try:
                module = importlib.import_module("playwright.async_api")
                async_playwright = module.async_playwright
            except (ImportError, AttributeError) as error:
                raise BrowserUnavailableError("playwright package is not installed") from error
            try:
                manager = async_playwright()
                playwright_obj = await manager.start()
                self._owned_playwright = True
            except Exception as error:  # noqa: BLE001
                raise BrowserUnavailableError(f"playwright failed to start: {error}") from error
        else:
            try:
                factory = self._factory
                if hasattr(factory, "chromium"):
                    playwright_obj = factory
                elif hasattr(factory, "start") and callable(factory.start):
                    raw = factory.start()
                    playwright_obj = await raw if inspect.isawaitable(raw) else raw
                elif callable(factory):
                    raw = factory()
                    if inspect.isawaitable(raw):
                        raw = await raw
                    if hasattr(raw, "start") and not hasattr(raw, "chromium"):
                        started = raw.start()
                        raw = await started if inspect.isawaitable(started) else started
                    playwright_obj = raw
                else:
                    playwright_obj = factory
            except Exception as error:  # noqa: BLE001
                raise BrowserUnavailableError(
                    f"playwright driver failed to start: {error}"
                ) from error
        self._playwright = playwright_obj
        if hasattr(playwright_obj, "new_context") and not hasattr(playwright_obj, "chromium"):
            self._browser = playwright_obj
            return
        chromium = getattr(playwright_obj, "chromium", None)
        launch = getattr(chromium, "launch", None)
        if not callable(launch):
            launch = getattr(chromium, "launch_persistent_context", None)
        if not callable(launch):
            await self._stop_playwright()
            raise BrowserUnavailableError("playwright chromium launcher is unavailable")
        try:
            browser = launch(headless=self._headless, args=list(self._launch_args))
            self._browser = await browser if inspect.isawaitable(browser) else browser
        except Exception as error:  # noqa: BLE001
            await self._stop_playwright()
            raise BrowserUnavailableError(f"browser executable is unavailable: {error}") from error
        if self._browser is None:
            await self._stop_playwright()
            raise BrowserUnavailableError("browser launch returned no browser")

    async def _stop_playwright(self) -> None:
        if self._owned_playwright and self._playwright is not None:
            stop = getattr(self._playwright, "stop", None)
            if callable(stop):
                with contextlib.suppress(Exception):
                    result = stop()
                    if inspect.isawaitable(result):
                        await result
        self._playwright = None
        self._owned_playwright = False

    async def open_session(self, session_id: str) -> None:
        if session_id in self._pages:
            return
        await self.start()
        browser = self._browser
        try:
            new_context = getattr(browser, "new_context", None)
            if not callable(new_context):
                raise BrowserError("browser has no new_context")
            context = new_context()
            if inspect.isawaitable(context):
                context = await context
            self._contexts[session_id] = context
            new_page = getattr(context, "new_page", None)
            if not callable(new_page):
                raise BrowserError("browser context has no new_page")
            page = new_page()
            if inspect.isawaitable(page):
                page = await page
            guard = self._route_guards.get(session_id)
            if guard is not None:
                route = getattr(page, "route", None)
                if not callable(route):
                    raise BrowserUnavailableError("playwright page lacks route interception API")
                try:
                    route_result = route("**/*", make_route_handler(guard))
                    if inspect.isawaitable(route_result):
                        await route_result
                except BrowserUnavailableError:
                    raise
                except Exception as error:  # noqa: BLE001
                    raise BrowserUnavailableError(
                        f"playwright page route guard unavailable: {error}"
                    ) from error
            self._pages[session_id] = page
            self._urls[session_id] = ""
            self._refs[session_id] = {}
        except BrowserUnavailableError:
            raise
        except Exception as error:  # noqa: BLE001
            raise BrowserUnavailableError(
                f"browser session could not be created: {error}"
            ) from error

    def _page(self, session_id: str) -> Any:
        page = self._pages.get(session_id)
        if page is None:
            raise BrowserSessionError(f"browser session {session_id!r} not found")
        return page

    async def _maybe(self, value: Any) -> Any:
        return await value if inspect.isawaitable(value) else value

    async def _title(self, page: Any) -> str:
        title = getattr(page, "title", None)
        if callable(title):
            with contextlib.suppress(Exception):
                value = await self._maybe(title())
                return str(value) if value is not None else ""
        return ""

    def _raise_if_guard_error(self, session_id: str, cause: BaseException) -> None:
        guard = self._route_guards.get(session_id)
        if guard is not None and guard.error is not None:
            raise BrowserPolicyError(f"browser request rejected: {guard.error}") from cause

    async def navigate(self, session_id: str, url: str) -> dict[str, Any]:
        await self.open_session(session_id)
        page = self._page(session_id)
        try:
            goto = getattr(page, "goto", None)
            if callable(goto):
                try:
                    response = goto(url, wait_until="domcontentloaded")
                except TypeError:
                    response = goto(url)
                await self._maybe(response)
            else:
                raise BrowserError("browser page has no goto")
        except BrowserPolicyError:
            raise
        except Exception as error:  # noqa: BLE001
            self._raise_if_guard_error(session_id, error)
            raise BrowserSessionError(f"browser navigate failed: {error}") from error
        current = getattr(page, "url", None) or url
        self._urls[session_id] = str(current)
        return {"url": str(current), "title": await self._title(page)}

    def _build_refs_from_tree(
        self,
        tree: Any,
        refs: dict[str, dict[str, str]],
        lines: list[str],
        depth: int,
        max_depth: int | None,
    ) -> None:
        if not isinstance(tree, Mapping):
            if isinstance(tree, list | tuple):
                for item in tree:
                    self._build_refs_from_tree(item, refs, lines, depth, max_depth)
                return
            return
        if max_depth is not None and depth > max_depth:
            return
        role = str(tree.get("role", ""))
        name = str(tree.get("name", ""))
        ref = f"e{len(refs) + 1}"
        refs[ref] = {"role": role, "name": name}
        lines.append(f"{'  ' * depth}- {role} {name!r} [ref={ref}]")
        children = tree.get("children")
        if isinstance(children, list | tuple):
            for child in children:
                self._build_refs_from_tree(child, refs, lines, depth + 1, max_depth)

    async def snapshot(
        self,
        session_id: str,
        *,
        depth: int | None = None,
        boxes: bool = False,
    ) -> dict[str, Any]:
        del boxes
        page = self._page(session_id)
        refs: dict[str, dict[str, str]] = {}
        snapshot_text = ""
        aria = getattr(page, "aria_snapshot", None)
        try:
            if callable(aria):
                raw = await self._maybe(aria())
                snapshot_text = str(raw)
            else:
                locator = getattr(page, "locator", None)
                body_snapshot = None
                if callable(locator):
                    body = locator("body")
                    body_aria = getattr(body, "aria_snapshot", None)
                    if callable(body_aria):
                        body_snapshot = await self._maybe(body_aria())
                if body_snapshot is not None:
                    snapshot_text = str(body_snapshot)
                else:
                    accessibility = getattr(page, "accessibility", None)
                    acc_snapshot = getattr(accessibility, "snapshot", None)
                    if callable(acc_snapshot):
                        tree = await self._maybe(acc_snapshot())
                        lines: list[str] = []
                        self._build_refs_from_tree(tree, refs, lines, 0, depth)
                        snapshot_text = "\n".join(lines)
        except Exception as error:  # noqa: BLE001
            raise BrowserSessionError(f"browser snapshot failed: {error}") from error
        if not refs:
            for match in _REF_RE.finditer(snapshot_text):
                ref = match.group(1)
                refs.setdefault(ref, {"role": "", "name": ""})
        self._refs[session_id] = refs
        url = getattr(page, "url", None) or self._urls.get(session_id, "")
        return {
            "snapshot": snapshot_text,
            "refs": copy.deepcopy(refs),
            "url": str(url),
            "title": await self._title(page),
        }

    async def _resolve_target(
        self,
        session_id: str,
        page: Any,
        *,
        ref: str | None,
        selector: str | None,
    ) -> Any:
        if selector is not None:
            locator = getattr(page, "locator", None)
            if not callable(locator):
                raise BrowserSessionError("browser page has no locator")
            return locator(selector)
        if ref is None:
            raise BrowserSessionError("browser action requires ref or selector")
        info = self._refs.get(session_id, {}).get(ref)
        if info is None:
            raise BrowserSessionError(f"unknown browser snapshot ref {ref!r}")
        get_by_role = getattr(page, "get_by_role", None)
        if callable(get_by_role):
            role = info.get("role") or ""
            name = info.get("name") or None
            try:
                return get_by_role(role, name=name) if role else get_by_role(name=name)
            except Exception:  # noqa: BLE001 - fallback below
                pass
        locator = getattr(page, "locator", None)
        if callable(locator):
            return locator(f"[data-ref='{ref}']")
        raise BrowserSessionError("browser page cannot resolve accessibility ref")

    async def click(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
    ) -> dict[str, Any]:
        page = self._page(session_id)
        target = await self._resolve_target(session_id, page, ref=ref, selector=selector)
        try:
            action = getattr(target, "click", None)
            if not callable(action):
                raise BrowserSessionError("browser target has no click")
            await self._maybe(action())
        except BrowserSessionError:
            raise
        except BrowserPolicyError:
            raise
        except Exception as error:  # noqa: BLE001
            self._raise_if_guard_error(session_id, error)
            raise BrowserSessionError(f"browser click failed: {error}") from error
        current = getattr(page, "url", None) or self._urls.get(session_id, "")
        self._urls[session_id] = str(current)
        return {"url": str(current), "title": await self._title(page)}

    async def type_text(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
        text: str,
    ) -> dict[str, Any]:
        page = self._page(session_id)
        target = await self._resolve_target(session_id, page, ref=ref, selector=selector)
        try:
            fill = getattr(target, "fill", None)
            if callable(fill):
                await self._maybe(fill(text))
            else:
                type_fn = getattr(target, "type", None)
                if not callable(type_fn):
                    raise BrowserSessionError("browser target has no fill/type")
                await self._maybe(type_fn(text))
        except BrowserSessionError:
            raise
        except BrowserPolicyError:
            raise
        except Exception as error:  # noqa: BLE001
            self._raise_if_guard_error(session_id, error)
            raise BrowserSessionError(f"browser type failed: {error}") from error
        current = getattr(page, "url", None) or self._urls.get(session_id, "")
        return {
            "url": str(current),
            "title": await self._title(page),
            "typed": len(text),
        }

    async def read_text(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
    ) -> str:
        page = self._page(session_id)
        try:
            if ref is not None or selector is not None:
                target = await self._resolve_target(session_id, page, ref=ref, selector=selector)
            else:
                locator = getattr(page, "locator", None)
                target = locator("body") if callable(locator) else page
            for method_name in ("inner_text", "text_content"):
                method = getattr(target, method_name, None)
                if callable(method):
                    value = await self._maybe(method())
                    return "" if value is None else str(value)
            content = getattr(page, "content", None)
            if callable(content):
                return str(await self._maybe(content()))
        except BrowserSessionError:
            raise
        except Exception as error:  # noqa: BLE001
            raise BrowserSessionError(f"browser read_text failed: {error}") from error
        raise BrowserSessionError("browser page cannot read text")

    async def screenshot(self, session_id: str, *, full_page: bool = False) -> bytes:
        page = self._page(session_id)
        method = getattr(page, "screenshot", None)
        if not callable(method):
            raise BrowserSessionError("browser page has no screenshot")
        try:
            raw = await self._maybe(method(full_page=full_page))
        except TypeError:
            raw = await self._maybe(method())
        except Exception as error:  # noqa: BLE001
            raise BrowserSessionError(f"browser screenshot failed: {error}") from error
        if isinstance(raw, bytearray):
            return bytes(raw)
        if isinstance(raw, bytes):
            return raw
        if isinstance(raw, str):
            try:
                return base64.b64decode(raw)
            except Exception as error:  # noqa: BLE001
                raise BrowserSessionError("browser screenshot returned invalid string") from error
        raise BrowserSessionError("browser screenshot must return bytes")

    async def close_session(self, session_id: str) -> None:
        page = self._pages.pop(session_id, None)
        context = self._contexts.pop(session_id, None)
        self._urls.pop(session_id, None)
        self._refs.pop(session_id, None)
        self._route_guards.pop(session_id, None)
        if page is not None:
            close_page = getattr(page, "close", None)
            if callable(close_page):
                with contextlib.suppress(Exception):
                    result = close_page()
                    if inspect.isawaitable(result):
                        await result
        if context is not None:
            close_context = getattr(context, "close", None)
            if callable(close_context):
                with contextlib.suppress(Exception):
                    result = close_context()
                    if inspect.isawaitable(result):
                        await result

    async def close(self) -> None:
        for session_id in list(self._pages):
            await self.close_session(session_id)
        self._closed = True
        browser = self._browser
        self._browser = None
        if browser is not None:
            close_browser = getattr(browser, "close", None)
            if callable(close_browser):
                with contextlib.suppress(Exception):
                    result = close_browser()
                    if inspect.isawaitable(result):
                        await result
        await self._stop_playwright()
        factory = self._factory
        if factory is not None:
            close_factory = getattr(factory, "close", None)
            if callable(close_factory):
                with contextlib.suppress(Exception):
                    result = close_factory()
                    if inspect.isawaitable(result):
                        await result
        self._closed = True


class PlaywrightBrowserBackend(BrowserBackend):
    """High-level backend: lazy Playwright or injected high-level/Playwright fake driver."""

    def __init__(
        self,
        *,
        driver: Any | None = None,
        allowed_domains: Sequence[str] | None = None,
        timeout_s: float = DEFAULT_BROWSER_TIMEOUT_S,
        headless: bool = True,
        launch_args: Sequence[str] | None = None,
        allow_private: bool = False,
        resolver: BrowserResolver | None = None,
    ) -> None:
        if not isinstance(allow_private, bool):
            raise ValueError("browser allow_private must be bool")
        self.allowed_domains = _normalize_domains(allowed_domains)
        self.allow_private = allow_private
        self.resolver = resolver
        self.timeout_s = _validate_timeout(timeout_s, what="browser timeout_s")
        self._driver: Any
        if driver is None:
            self._driver = _PlaywrightDriver(
                factory=None,
                headless=headless,
                launch_args=launch_args,
            )
        elif self._is_high_level_driver(driver):
            self._driver = driver
        else:
            self._driver = _PlaywrightDriver(
                factory=driver,
                headless=headless,
                launch_args=launch_args,
            )
        self._driver_sessions: set[str] = set()
        self._route_guards: dict[str, BrowserRouteGuard] = {}
        self._started = False
        self._closed = False
        self._current_urls: dict[str, str] = {}

    @staticmethod
    def _is_high_level_driver(driver: Any) -> bool:
        return any(
            callable(getattr(driver, name, None))
            for name in ("navigate", "snapshot", "click", "type_text", "read_text", "screenshot")
        )

    async def _call_driver(self, name: str, *args: Any, **kwargs: Any) -> Any:
        driver = self._driver
        method = getattr(driver, name, None)
        if not callable(method):
            fallbacks = {
                "navigate": ("goto",),
                "type_text": ("type", "fill"),
                "snapshot": ("aria_snapshot",),
                "read_text": ("text_content",),
            }
            for alias_name in fallbacks.get(name, ()):
                alias = getattr(driver, alias_name, None)
                if callable(alias):
                    method = alias
                    break
        if not callable(method):
            raise BrowserError(f"browser driver has no {name}()")
        call_kwargs = kwargs
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            signature = None
        if signature is not None:
            parameters = signature.parameters
            has_var_kw = any(
                item.kind is inspect.Parameter.VAR_KEYWORD for item in parameters.values()
            )
            if not has_var_kw:
                call_kwargs = {key: value for key, value in kwargs.items() if key in parameters}
        raw = method(*args, **call_kwargs)
        return await raw if inspect.isawaitable(raw) else raw

    async def ensure_available(self) -> None:
        if self._closed:
            raise BrowserUnavailableError("browser backend is closed")
        if self._started:
            return
        driver = self._driver
        try:
            if driver is not None:
                probe = getattr(driver, "available", None)
                if callable(probe):
                    value = probe()
                    if inspect.isawaitable(value):
                        value = await value
                    if value is False:
                        raise BrowserUnavailableError("browser driver is unavailable")
                start = getattr(driver, "start", None)
                if callable(start):
                    value = start()
                    if inspect.isawaitable(value):
                        await value
            self._started = True
        except BrowserUnavailableError:
            raise
        except Exception as error:  # noqa: BLE001
            raise BrowserUnavailableError(f"browser unavailable: {error}") from error

    async def _configure_route_guard(
        self,
        session_id: str,
        guard: BrowserRouteGuard,
    ) -> None:
        driver = self._driver
        if isinstance(driver, _PlaywrightDriver):
            driver.set_route_guard(session_id, guard)
            return
        for method_name in (
            "set_route_guard",
            "install_route_guard",
            "set_request_guard",
            "set_url_guard",
        ):
            method = getattr(driver, method_name, None)
            if not callable(method):
                continue
            try:
                signature = inspect.signature(method)
                positional = [
                    parameter
                    for parameter in signature.parameters.values()
                    if parameter.kind
                    in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
                ]
            except (TypeError, ValueError):
                positional = []
            try:
                value = method(session_id, guard) if len(positional) >= 2 else method(guard)
                if inspect.isawaitable(value):
                    await value
            except BrowserError:
                raise
            except Exception as error:  # noqa: BLE001
                raise BrowserUnavailableError(
                    f"browser route guard setup failed: {error}"
                ) from error
            return
        route_method = getattr(driver, "route", None)
        if callable(route_method):
            try:
                value = route_method("**/*", make_route_handler(guard))
                if inspect.isawaitable(value):
                    await value
            except BrowserError:
                raise
            except Exception as error:  # noqa: BLE001
                raise BrowserUnavailableError(
                    f"browser route interception unavailable: {error}"
                ) from error
            return
        raise BrowserUnavailableError(
            "browser driver lacks route interception API; refusing fail-open"
        )

    async def _ensure_driver_session(self, session_id: str) -> None:
        await self.ensure_available()
        if session_id in self._driver_sessions:
            return
        guard = BrowserRouteGuard(
            self.allowed_domains,
            allow_private=self.allow_private,
            resolver=self.resolver,
        )
        await self._configure_route_guard(session_id, guard)
        self._route_guards[session_id] = guard
        open_session = getattr(self._driver, "open_session", None)
        if callable(open_session):
            try:
                value = open_session(session_id)
                if inspect.isawaitable(value):
                    await value
            except BrowserUnavailableError:
                self._route_guards.pop(session_id, None)
                raise
            except Exception as error:  # noqa: BLE001
                self._route_guards.pop(session_id, None)
                raise BrowserUnavailableError(f"browser session unavailable: {error}") from error
        self._driver_sessions.add(session_id)

    async def _check_route_guard(self, session_id: str) -> None:
        guard = self._route_guards.get(session_id)
        if guard is None or guard.error is None:
            return
        error = guard.error
        await self.close_session(session_id)
        raise BrowserPolicyError(f"browser request rejected: {error}")

    async def navigate(
        self,
        session_id: str,
        url: str,
        *,
        validate: bool = True,
    ) -> dict[str, Any]:
        if validate:
            await validate_browser_url_async(
                url,
                self.allowed_domains,
                allow_private=self.allow_private,
                resolver=self.resolver,
            )
        await self._ensure_driver_session(session_id)
        try:
            raw = await self._call_driver("navigate", session_id, url)
        except BrowserError:
            raise
        except Exception as error:  # noqa: BLE001
            raise BrowserSessionError(f"browser navigate failed: {error}") from error
        await self._check_route_guard(session_id)
        result = dict(raw) if isinstance(raw, Mapping) else {}
        final_url = str(result.get("url") or url)
        if validate:
            try:
                await validate_browser_url_async(
                    final_url,
                    self.allowed_domains,
                    allow_private=self.allow_private,
                    resolver=self.resolver,
                )
            except BrowserPolicyError as error:
                with contextlib.suppress(Exception):
                    await self.close_session(session_id)
                raise BrowserPolicyError(f"browser.navigate redirect rejected: {error}") from error
        result.setdefault("session_id", session_id)
        result["url"] = final_url
        result.setdefault("title", "")
        self._current_urls[session_id] = final_url
        return result

    async def snapshot(
        self,
        session_id: str,
        *,
        depth: int | None = None,
        boxes: bool = False,
    ) -> dict[str, Any]:
        await self._ensure_driver_session(session_id)
        try:
            raw = await self._call_driver(
                "snapshot",
                session_id,
                depth=depth,
                boxes=boxes,
            )
        except BrowserError:
            raise
        except Exception as error:  # noqa: BLE001
            raise BrowserSessionError(f"browser snapshot failed: {error}") from error
        await self._check_route_guard(session_id)
        if isinstance(raw, str):
            result: dict[str, Any] = {"snapshot": raw, "refs": {}}
        elif isinstance(raw, Mapping):
            result = dict(raw)
        else:
            result = {"snapshot": str(raw), "refs": {}}
        result.setdefault("session_id", session_id)
        result.setdefault("snapshot", "")
        result.setdefault("refs", {})
        result.setdefault("url", self._current_urls.get(session_id, ""))
        result.setdefault("title", "")
        return result

    async def click(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
    ) -> dict[str, Any]:
        await self._ensure_driver_session(session_id)
        try:
            raw = await self._call_driver(
                "click",
                session_id,
                ref=ref,
                selector=selector,
            )
        except BrowserError:
            raise
        except Exception as error:  # noqa: BLE001
            raise BrowserSessionError(f"browser click failed: {error}") from error
        await self._check_route_guard(session_id)
        result = dict(raw) if isinstance(raw, Mapping) else {}
        result.setdefault("session_id", session_id)
        result.setdefault("url", self._current_urls.get(session_id, ""))
        result.setdefault("title", "")
        final_url = str(result.get("url") or "")
        if final_url:
            try:
                await validate_browser_url_async(
                    final_url,
                    self.allowed_domains,
                    allow_private=self.allow_private,
                    resolver=self.resolver,
                )
            except BrowserPolicyError as error:
                with contextlib.suppress(Exception):
                    await self.close_session(session_id)
                raise BrowserPolicyError(f"browser.click final URL rejected: {error}") from error
            self._current_urls[session_id] = final_url
        return result

    async def type_text(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
        text: str,
    ) -> dict[str, Any]:
        await self._ensure_driver_session(session_id)
        try:
            raw = await self._call_driver(
                "type_text",
                session_id,
                ref=ref,
                selector=selector,
                text=text,
            )
        except BrowserError:
            raise
        except Exception as error:  # noqa: BLE001
            raise BrowserSessionError(f"browser type failed: {error}") from error
        await self._check_route_guard(session_id)
        result = dict(raw) if isinstance(raw, Mapping) else {}
        result.setdefault("session_id", session_id)
        result.setdefault("url", self._current_urls.get(session_id, ""))
        result.setdefault("title", "")
        final_url = str(result.get("url") or "")
        if final_url:
            try:
                await validate_browser_url_async(
                    final_url,
                    self.allowed_domains,
                    allow_private=self.allow_private,
                    resolver=self.resolver,
                )
            except BrowserPolicyError as error:
                with contextlib.suppress(Exception):
                    await self.close_session(session_id)
                raise BrowserPolicyError(f"browser.type final URL rejected: {error}") from error
            self._current_urls[session_id] = final_url
        return result

    async def read_text(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        selector: str | None = None,
    ) -> str:
        await self._ensure_driver_session(session_id)
        try:
            raw = await self._call_driver(
                "read_text",
                session_id,
                ref=ref,
                selector=selector,
            )
        except BrowserError:
            raise
        except Exception as error:  # noqa: BLE001
            raise BrowserSessionError(f"browser read_text failed: {error}") from error
        await self._check_route_guard(session_id)
        return str(raw) if raw is not None else ""

    async def screenshot(self, session_id: str, *, full_page: bool = False) -> bytes:
        await self._ensure_driver_session(session_id)
        try:
            raw = await self._call_driver(
                "screenshot",
                session_id,
                full_page=full_page,
            )
        except BrowserError:
            raise
        except Exception as error:  # noqa: BLE001
            raise BrowserSessionError(f"browser screenshot failed: {error}") from error
        if isinstance(raw, bytearray):
            return bytes(raw)
        if isinstance(raw, bytes):
            return raw
        raise BrowserSessionError("browser driver screenshot must return bytes")

    async def close_session(self, session_id: str) -> None:
        if session_id in self._driver_sessions:
            close = getattr(self._driver, "close_session", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    value = close(session_id)
                    if inspect.isawaitable(value):
                        await value
            self._driver_sessions.discard(session_id)
        self._current_urls.pop(session_id, None)
        self._route_guards.pop(session_id, None)

    @property
    def sessions(self) -> tuple[str, ...]:
        return tuple(sorted(self._driver_sessions))

    async def close(self) -> None:
        if self._closed:
            return
        for session_id in list(self._driver_sessions):
            await self.close_session(session_id)
        driver = self._driver
        if driver is not None:
            close = getattr(driver, "close", None)
            if callable(close):
                with contextlib.suppress(Exception):
                    value = close()
                    if inspect.isawaitable(value):
                        await value
        self._closed = True
        self._started = False

    aclose = close


@dataclass
class _BrowserSessionState:
    session_id: str
    owner: str
    created_at: float
    last_used_at: float
    url: str = ""


class BrowserTool:
    """Direct browser tool family (navigate/snapshot/click/type/read_text/screenshot/close)."""

    _SPECS = (
        ToolSpec(
            name="browser.navigate",
            description="Navigate an owner-scoped browser session to an allowlisted URL",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "url": {"type": "string", "minLength": 1},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "required": ["url"],
                "additionalProperties": False,
            },
            risk=ToolRisk.NETWORK,
            requires_approval=True,
            scopes=("browser",),
            metadata={"browser": True, "untrusted": True},
        ),
        ToolSpec(
            name="browser.snapshot",
            description="Return accessibility snapshot with stable refs for a browser session",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "depth": {"type": "integer", "minimum": 1},
                    "boxes": {"type": "boolean"},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "additionalProperties": False,
            },
            risk=ToolRisk.NETWORK,
            requires_approval=True,
            scopes=("browser",),
            metadata={"browser": True, "untrusted": True},
        ),
        ToolSpec(
            name="browser.click",
            description="Click an element by snapshot ref or CSS selector",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "ref": {"type": "string"},
                    "selector": {"type": "string"},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "additionalProperties": False,
            },
            risk=ToolRisk.EXECUTE,
            requires_approval=True,
            scopes=("browser",),
            metadata={"browser": True, "untrusted": True},
        ),
        ToolSpec(
            name="browser.type",
            description="Fill/type text into an element by snapshot ref or CSS selector",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "ref": {"type": "string"},
                    "selector": {"type": "string"},
                    "text": {"type": "string"},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
            risk=ToolRisk.EXECUTE,
            requires_approval=True,
            scopes=("browser",),
            metadata={"browser": True, "untrusted": True},
        ),
        ToolSpec(
            name="browser.read_text",
            description="Read text from a browser page element or body",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "ref": {"type": "string"},
                    "selector": {"type": "string"},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "additionalProperties": False,
            },
            risk=ToolRisk.NETWORK,
            requires_approval=True,
            scopes=("browser",),
            metadata={"browser": True, "untrusted": True},
        ),
        ToolSpec(
            name="browser.screenshot",
            description="Capture a page screenshot as BlobRef (no base64 in output)",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "full_page": {"type": "boolean"},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "additionalProperties": False,
            },
            risk=ToolRisk.NETWORK,
            requires_approval=True,
            scopes=("browser",),
            metadata={"browser": True, "untrusted": True},
        ),
        ToolSpec(
            name="browser.close",
            description="Close one browser session or all sessions owned by the caller",
            input_schema={
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "timeout": {"type": "number", "minimum": 0.01},
                    "timeout_s": {"type": "number", "minimum": 0.01},
                },
                "additionalProperties": False,
            },
            risk=ToolRisk.EXECUTE,
            requires_approval=True,
            scopes=("browser",),
            metadata={"browser": True, "untrusted": True},
        ),
    )

    manifest = ToolManifest(
        name="browser",
        description="Direct Playwright-compatible browser sessions (untrusted web content)",
        tools=_SPECS,
    )

    def __init__(
        self,
        backend: BrowserBackend | PlaywrightBrowserBackend | None = None,
        *,
        driver: Any | None = None,
        blob_store: IBlobStore | None = None,
        allowed_domains: Sequence[str] | None = None,
        timeout_s: float = DEFAULT_BROWSER_TIMEOUT_S,
        session_ttl_s: float | None = None,
        max_sessions: int = 8,
        allow_private: bool | None = None,
        resolver: BrowserResolver | None = None,
    ) -> None:
        if backend is not None and driver is not None:
            raise ValueError("pass backend or driver, not both")
        if allow_private is not None and not isinstance(allow_private, bool):
            raise ValueError("browser allow_private must be bool or None")
        if backend is None:
            backend = PlaywrightBrowserBackend(
                driver=driver,
                allowed_domains=allowed_domains,
                timeout_s=timeout_s,
                allow_private=bool(allow_private) if allow_private is not None else False,
                resolver=resolver,
            )
        self._backend: BrowserBackend = backend
        if allowed_domains is None:
            backend_domains = getattr(backend, "allowed_domains", None)
            if isinstance(backend_domains, Sequence) and not isinstance(backend_domains, str):
                allowed_domains = backend_domains
        self._allowed_domains = _normalize_domains(allowed_domains)
        backend_allow_private = getattr(backend, "allow_private", False)
        if allow_private is None:
            allow_private_value = bool(backend_allow_private)
        else:
            allow_private_value = allow_private
        self._allow_private = allow_private_value
        if resolver is None:
            resolver = getattr(backend, "resolver", None)
        self._resolver = resolver
        if isinstance(backend, PlaywrightBrowserBackend):
            if allowed_domains is not None:
                backend.allowed_domains = self._allowed_domains
            if allow_private is not None:
                backend.allow_private = self._allow_private
            if self._resolver is not None:
                backend.resolver = self._resolver
        self._blob_store = blob_store
        self._timeout_s = _validate_timeout(timeout_s, what="browser timeout_s")
        if session_ttl_s is not None and (
            isinstance(session_ttl_s, bool)
            or not isinstance(session_ttl_s, (int, float))
            or session_ttl_s <= 0
        ):
            raise ValueError("browser session_ttl_s must be positive or None")
        self._session_ttl_s = None if session_ttl_s is None else float(session_ttl_s)
        if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or max_sessions < 1:
            raise ValueError("browser max_sessions must be positive")
        self._max_sessions = max_sessions
        self._sessions: dict[str, _BrowserSessionState] = {}
        self._last_session_by_owner: dict[str, str] = {}
        self._closed = False

    @property
    def backend(self) -> BrowserBackend:
        return self._backend

    @property
    def sessions(self) -> tuple[str, ...]:
        return tuple(sorted(self._sessions))

    async def call(self, call: ToolCall, context: ToolContext) -> ToolResult:
        action = call.name
        if action not in {spec.name for spec in self._SPECS}:
            raise BrowserError(f"unknown browser tool {action!r}")
        arguments = dict(call.arguments)
        owner = _owner_key(context)
        if action == "browser.close":
            return await self._close_action(call, arguments, context, owner)
        try:
            timeout_s = self._effective_timeout(arguments)
        except ValueError:
            raise
        if action == "browser.navigate":
            return await self._navigate(call, arguments, context, owner, timeout_s)
        session_id = self._resolve_existing_session(arguments, owner)
        if session_id is None:
            return self._error(
                call,
                "handler_error",
                "browser session not found",
                status=ToolResultStatus.OK,
            )
        state = self._sessions.get(session_id)
        if state is None:
            return self._error(
                call,
                "handler_error",
                "browser session not found",
                status=ToolResultStatus.OK,
            )
        if state.owner != owner:
            return self._error(
                call,
                "permission_denied",
                f"browser session {session_id!r} owner mismatch",
                status=ToolResultStatus.OK,
            )
        state.last_used_at = time.monotonic()
        try:
            await self._ensure_available(timeout_s)
            if action == "browser.snapshot":
                depth = arguments.get("depth")
                if depth is not None and (
                    isinstance(depth, bool) or not isinstance(depth, int) or depth < 1
                ):
                    raise ValueError("browser.snapshot depth must be a positive integer")
                boxes = arguments.get("boxes", False)
                if not isinstance(boxes, bool):
                    raise ValueError("browser.snapshot boxes must be bool")
                raw = await asyncio.wait_for(
                    self._backend.snapshot(session_id, depth=depth, boxes=boxes),
                    timeout=timeout_s,
                )
                output = self._normalize_action_output(session_id, raw)
                url_error = await self._output_url_error_async(output, state)
                if url_error is not None:
                    return self._error(
                        call,
                        "permission_denied",
                        url_error,
                        status=ToolResultStatus.OK,
                    )
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    status=ToolResultStatus.OK,
                    output=output,
                )
            if action == "browser.click":
                ref, selector = self._ref_or_selector(arguments)
                raw = await asyncio.wait_for(
                    self._backend.click(session_id, ref=ref, selector=selector),
                    timeout=timeout_s,
                )
                output = self._normalize_action_output(session_id, raw)
                if "url" in output:
                    state.url = str(output["url"])
                url_error = await self._output_url_error_async(output, state)
                if url_error is not None:
                    return self._error(
                        call,
                        "permission_denied",
                        url_error,
                        status=ToolResultStatus.OK,
                    )
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    status=ToolResultStatus.OK,
                    output=output,
                )
            if action == "browser.type":
                ref, selector = self._ref_or_selector(arguments)
                text = arguments.get("text")
                if not isinstance(text, str):
                    raise ValueError("browser.type requires string text")
                raw = await asyncio.wait_for(
                    self._backend.type_text(
                        session_id,
                        ref=ref,
                        selector=selector,
                        text=text,
                    ),
                    timeout=timeout_s,
                )
                output = self._normalize_action_output(session_id, raw)
                if "url" in output:
                    state.url = str(output["url"])
                url_error = await self._output_url_error_async(output, state)
                if url_error is not None:
                    return self._error(
                        call,
                        "permission_denied",
                        url_error,
                        status=ToolResultStatus.OK,
                    )
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    status=ToolResultStatus.OK,
                    output=output,
                )
            if action == "browser.read_text":
                ref, selector = self._ref_or_selector(arguments)
                raw_text = await asyncio.wait_for(
                    self._backend.read_text(session_id, ref=ref, selector=selector),
                    timeout=timeout_s,
                )
                text = str(raw_text) if raw_text is not None else ""
                encoded = text.encode("utf-8", "replace")
                truncated = len(encoded) > DEFAULT_MAX_TEXT_BYTES
                if truncated:
                    text = encoded[:DEFAULT_MAX_TEXT_BYTES].decode("utf-8", "replace")
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    status=ToolResultStatus.OK,
                    output={
                        "session_id": session_id,
                        "url": state.url,
                        "text": text,
                        "truncated": truncated,
                    },
                )
            if action == "browser.screenshot":
                full_page = arguments.get("full_page", False)
                if not isinstance(full_page, bool):
                    raise ValueError("browser.screenshot full_page must be bool")
                if self._blob_store is None:
                    return self._error(
                        call,
                        "handler_error",
                        "browser.screenshot requires blob_store",
                        status=ToolResultStatus.OK,
                    )
                data = await asyncio.wait_for(
                    self._backend.screenshot(session_id, full_page=full_page),
                    timeout=timeout_s,
                )
                if not isinstance(data, bytes):
                    raise BrowserSessionError("browser screenshot must return bytes")
                blob_ref = await self._blob_store.put(data, "image/png")
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    status=ToolResultStatus.OK,
                    output={
                        "session_id": session_id,
                        "blob_ref": {
                            "sha256": blob_ref.sha256,
                            "media_type": blob_ref.media_type,
                            "size": blob_ref.size,
                        },
                        "sha256": blob_ref.sha256,
                        "media_type": blob_ref.media_type,
                        "size": blob_ref.size,
                        "uri": f"blob://{blob_ref.sha256}",
                        "bytes": blob_ref.size,
                        "full_page": full_page,
                    },
                )
        except BrowserUnavailableError as error:
            return self._error(
                call,
                "browser_unavailable",
                str(error),
                status=ToolResultStatus.OK,
            )
        except BrowserPolicyError as error:
            with contextlib.suppress(Exception):
                await self._backend.close_session(session_id)
            self._sessions.pop(session_id, None)
            return self._error(
                call,
                "permission_denied",
                str(error),
                status=ToolResultStatus.OK,
            )
        except TimeoutError:
            return self._error(
                call,
                "timeout",
                f"{action} timeout after {timeout_s:g}s",
                status=ToolResultStatus.UNKNOWN,
            )
        except BrowserSessionError as error:
            return self._error(
                call,
                "handler_error",
                str(error),
                status=ToolResultStatus.UNKNOWN,
            )
        except BrowserError as error:
            return self._error(
                call,
                "handler_error",
                str(error),
                status=ToolResultStatus.UNKNOWN,
            )
        raise AssertionError("unreachable browser action")  # pragma: no cover

    async def _navigate(
        self,
        call: ToolCall,
        arguments: Mapping[str, Any],
        context: ToolContext,
        owner: str,
        timeout_s: float,
    ) -> ToolResult:
        del context
        url = arguments.get("url")
        if not isinstance(url, str) or not url.strip():
            raise ValueError("browser.navigate requires non-empty url")
        url = url.strip()
        try:
            await validate_browser_url_async(
                url,
                self._allowed_domains,
                allow_private=self._allow_private,
                resolver=self._resolver,
            )
        except BrowserPolicyError as error:
            return self._error(
                call,
                "permission_denied",
                str(error),
                status=ToolResultStatus.OK,
            )
        raw_session = arguments.get("session_id")
        if raw_session is not None:
            if not isinstance(raw_session, str) or not raw_session.strip():
                raise ValueError("browser session_id must be non-empty string")
            session_id = raw_session.strip()
            existing = self._sessions.get(session_id)
            if existing is not None and existing.owner != owner:
                return self._error(
                    call,
                    "permission_denied",
                    f"browser session {session_id!r} owner mismatch",
                    status=ToolResultStatus.OK,
                )
        else:
            session_id = f"browser_{uuid4().hex[:12]}"
        self._cleanup_expired()
        if session_id not in self._sessions and len(self._sessions) >= self._max_sessions:
            return self._error(
                call,
                "handler_error",
                "browser session limit exceeded",
                status=ToolResultStatus.OK,
            )
        try:
            await self._ensure_available(timeout_s)
            navigate_coro: Any
            if isinstance(self._backend, PlaywrightBrowserBackend):
                try:
                    navigate_params = inspect.signature(self._backend.navigate).parameters
                    accepts_validate = "validate" in navigate_params or any(
                        item.kind is inspect.Parameter.VAR_KEYWORD
                        for item in navigate_params.values()
                    )
                except (TypeError, ValueError):
                    accepts_validate = False
                if accepts_validate:
                    navigate_coro = self._backend.navigate(
                        session_id,
                        url,
                        validate=False,
                    )
                else:
                    navigate_coro = self._backend.navigate(session_id, url)
            else:
                navigate_coro = self._backend.navigate(session_id, url)
            raw = await asyncio.wait_for(
                navigate_coro,
                timeout=timeout_s,
            )
        except BrowserUnavailableError as error:
            return self._error(
                call,
                "browser_unavailable",
                str(error),
                status=ToolResultStatus.OK,
            )
        except BrowserPolicyError as error:
            return self._error(
                call,
                "permission_denied",
                f"browser.navigate URL rejected: {error}",
                status=ToolResultStatus.OK,
            )
        except TimeoutError:
            return self._error(
                call,
                "timeout",
                f"browser.navigate timeout after {timeout_s:g}s",
                status=ToolResultStatus.UNKNOWN,
            )
        except BrowserError as error:
            return self._error(
                call,
                "handler_error",
                str(error),
                status=ToolResultStatus.UNKNOWN,
            )
        output = dict(raw) if isinstance(raw, Mapping) else {}
        output.setdefault("session_id", session_id)
        output["session_id"] = session_id
        final_url = str(output.get("url") or url)
        output["url"] = final_url
        output.setdefault("title", "")
        try:
            await validate_browser_url_async(
                final_url,
                self._allowed_domains,
                allow_private=self._allow_private,
                resolver=self._resolver,
            )
        except BrowserPolicyError as error:
            with contextlib.suppress(Exception):
                await self._backend.close_session(session_id)
            return self._error(
                call,
                "permission_denied",
                f"browser.navigate redirect rejected: {error}",
                status=ToolResultStatus.OK,
            )
        now = time.monotonic()
        state = self._sessions.get(session_id)
        if state is None:
            state = _BrowserSessionState(
                session_id=session_id,
                owner=owner,
                created_at=now,
                last_used_at=now,
                url=final_url,
            )
            self._sessions[session_id] = state
        else:
            state.owner = owner
            state.last_used_at = now
            state.url = final_url
        self._last_session_by_owner[owner] = session_id
        return ToolResult(
            call_id=call.id,
            name=call.name,
            ok=True,
            status=ToolResultStatus.OK,
            output=output,
        )

    async def _close_action(
        self,
        call: ToolCall,
        arguments: Mapping[str, Any],
        context: ToolContext,
        owner: str,
    ) -> ToolResult:
        del context
        raw_session = arguments.get("session_id")
        if raw_session is not None:
            if not isinstance(raw_session, str) or not raw_session.strip():
                raise ValueError("browser.close session_id must be non-empty string")
            session_id = raw_session.strip()
            state = self._sessions.get(session_id)
            if state is not None and state.owner != owner:
                return self._error(
                    call,
                    "permission_denied",
                    f"browser session {session_id!r} owner mismatch",
                    status=ToolResultStatus.OK,
                )
            with contextlib.suppress(Exception):
                await self._backend.close_session(session_id)
            self._sessions.pop(session_id, None)
            if self._last_session_by_owner.get(owner) == session_id:
                self._last_session_by_owner.pop(owner, None)
            return ToolResult(
                call_id=call.id,
                name=call.name,
                ok=True,
                status=ToolResultStatus.OK,
                output={"session_id": session_id, "closed": True},
            )
        closed: list[str] = []
        for sid in list(self._sessions):
            state = self._sessions[sid]
            if state.owner != owner:
                continue
            with contextlib.suppress(Exception):
                await self._backend.close_session(sid)
            self._sessions.pop(sid, None)
            closed.append(sid)
        self._last_session_by_owner.pop(owner, None)
        return ToolResult(
            call_id=call.id,
            name=call.name,
            ok=True,
            status=ToolResultStatus.OK,
            output={"closed": closed, "session_ids": list(closed)},
        )

    async def _ensure_available(self, timeout_s: float) -> None:
        if self._closed:
            raise BrowserUnavailableError("browser tool is closed")
        ensure = getattr(self._backend, "ensure_available", None)
        if callable(ensure):
            try:
                result = ensure()
                if inspect.isawaitable(result):
                    await asyncio.wait_for(result, timeout=timeout_s)
            except BrowserUnavailableError:
                raise
            except TimeoutError:
                raise
            except Exception as error:  # noqa: BLE001
                raise BrowserUnavailableError(f"browser unavailable: {error}") from error
            return
        probe = getattr(self._backend, "available", None)
        if probe is not None:
            value = probe() if callable(probe) else probe
            if inspect.isawaitable(value):
                value = await asyncio.wait_for(value, timeout=timeout_s)
            if value is False:
                raise BrowserUnavailableError("browser backend is unavailable")

    def _effective_timeout(self, arguments: Mapping[str, Any]) -> float:
        values: list[float] = []
        for key in ("timeout", "timeout_s"):
            if key in arguments and arguments[key] is not None:
                raw = arguments[key]
                if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    raise ValueError(f"browser {key} must be a positive number")
                value = float(raw)
                if value <= 0:
                    raise ValueError(f"browser {key} must be a positive number")
                values.append(value)
        if len(values) == 2 and values[0] != values[1]:
            raise ValueError("browser timeout and timeout_s conflict")
        return values[0] if values else self._timeout_s

    def _resolve_existing_session(
        self,
        arguments: Mapping[str, Any],
        owner: str,
    ) -> str | None:
        raw = arguments.get("session_id")
        if raw is not None:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("browser session_id must be non-empty string")
            return raw.strip()
        return self._last_session_by_owner.get(owner)

    @staticmethod
    def _ref_or_selector(arguments: Mapping[str, Any]) -> tuple[str | None, str | None]:
        raw_ref = arguments.get("ref")
        raw_selector = arguments.get("selector")
        if raw_ref is None and raw_selector is None:
            raise ValueError("browser action requires ref or selector")
        ref = raw_ref if isinstance(raw_ref, str) and raw_ref.strip() else None
        selector = raw_selector if isinstance(raw_selector, str) and raw_selector.strip() else None
        if raw_ref is not None and ref is None:
            raise ValueError("browser ref must be a non-empty string")
        if raw_selector is not None and selector is None:
            raise ValueError("browser selector must be a non-empty string")
        return ref, selector

    def _url_allowed(self, url: str) -> bool:
        return browser_host_allowed(url, self._allowed_domains)

    async def _output_url_error_async(
        self,
        output: Mapping[str, Any],
        state: _BrowserSessionState,
    ) -> str | None:
        raw_url = output.get("url")
        candidate = raw_url if isinstance(raw_url, str) and raw_url else state.url
        if not candidate:
            return None
        try:
            await validate_browser_url_async(
                candidate,
                self._allowed_domains,
                allow_private=self._allow_private,
                resolver=self._resolver,
            )
        except BrowserPolicyError as error:
            return str(error)
        return None

    def _output_url_error(
        self,
        output: Mapping[str, Any],
        state: _BrowserSessionState,
    ) -> str | None:
        raw_url = output.get("url")
        candidate = raw_url if isinstance(raw_url, str) and raw_url else state.url
        if not candidate:
            return None
        try:
            validate_browser_url(
                candidate,
                self._allowed_domains,
                allow_private=self._allow_private,
                resolver=self._resolver,
            )
        except BrowserPolicyError as error:
            return str(error)
        return None

    @staticmethod
    def _normalize_action_output(
        session_id: str,
        raw: Any,
    ) -> dict[str, Any]:
        output = dict(raw) if isinstance(raw, Mapping) else {}
        output.setdefault("session_id", session_id)
        return output

    @staticmethod
    def _error(
        call: ToolCall,
        error_code: str,
        message: str,
        *,
        status: ToolResultStatus,
    ) -> ToolResult:
        return ToolResult(
            call_id=call.id,
            name=call.name,
            ok=False,
            error=message,
            status=status,
            error_code=error_code,
        )

    def _cleanup_expired(self) -> None:
        if self._session_ttl_s is None:
            return
        now = time.monotonic()
        expired = [
            sid
            for sid, state in self._sessions.items()
            if now - state.last_used_at > self._session_ttl_s
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
            for owner, value in list(self._last_session_by_owner.items()):
                if value == sid:
                    self._last_session_by_owner.pop(owner, None)

    async def close(self) -> None:
        if self._closed:
            return
        for sid in list(self._sessions):
            with contextlib.suppress(Exception):
                await self._backend.close_session(sid)
        self._sessions.clear()
        self._last_session_by_owner.clear()
        close_backend = getattr(self._backend, "close", None)
        if callable(close_backend):
            with contextlib.suppress(Exception):
                result = close_backend()
                if inspect.isawaitable(result):
                    await result
        self._closed = True

    aclose = close
    shutdown = close


PlaywrightBackend = PlaywrightBrowserBackend


__all__ = [
    "BrowserBackend",
    "BrowserError",
    "BrowserResolver",
    "BrowserRouteGuard",
    "async_validate_browser_url",
    "BrowserPolicyError",
    "BrowserSessionError",
    "BrowserTool",
    "BrowserUnavailableError",
    "DEFAULT_BROWSER_TIMEOUT_S",
    "PlaywrightBackend",
    "PlaywrightBrowserBackend",
    "browser_host_allowed",
    "make_route_handler",
    "validate_browser_url",
    "validate_browser_url_async",
]
