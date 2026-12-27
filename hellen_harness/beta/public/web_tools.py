"""web.fetch (SSRF-safe) и web.search (injectable provider) tools."""

from __future__ import annotations

import asyncio
import codecs
import html
import http.client
import inspect
import ipaddress
import re
import socket
import ssl
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any
from urllib.parse import SplitResult, urljoin, urlsplit

from hellen_harness.psi.contracts.alpha import (
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolPolicyDecision,
    ToolResult,
    ToolRisk,
    ToolSpec,
    WebSearchItem,
    WebSearchProvider,
)

DEFAULT_ALLOWED_CONTENT_TYPES: tuple[str, ...] = (
    "text/*",
    "application/json",
    "application/xml",
    "application/xhtml+xml",
)
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_SKIP_HTML_TAGS = frozenset({"script", "style", "noscript", "template", "title"})
_BLOCK_HTML_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "div",
        "dl",
        "dt",
        "dd",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
)


class WebFetchError(ValueError):
    """web.fetch failed safely (SSRF, scheme, content-type, timeout...)."""


class WebSearchError(ValueError):
    """web.search failed or provider unavailable."""


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        lowered = tag.lower()
        if lowered in _SKIP_HTML_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0 and lowered in _BLOCK_HTML_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.lower()
        if lowered in _SKIP_HTML_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth == 0 and lowered in _BLOCK_HTML_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        raw = html.unescape("".join(self._parts))
        return " ".join(raw.split())


@dataclass(frozen=True, slots=True)
class _FetchResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes
    truncated: bool


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(
        self,
        connect_host: str,
        port: int,
        *,
        server_hostname: str,
        timeout: float,
    ) -> None:
        self._ssl_context = ssl.create_default_context()
        super().__init__(connect_host, port, timeout=timeout, context=self._ssl_context)
        self._server_hostname = server_hostname

    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), self.timeout)
        self.sock = self._ssl_context.wrap_socket(
            sock,
            server_hostname=self._server_hostname,
        )


def _parse_content_type(header: str) -> tuple[str, str | None]:
    media_type = header.split(";", 1)[0].strip().lower()
    charset = None
    match = re.search(r"charset\s*=\s*[\"']?([A-Za-z0-9._-]+)", header, re.I)
    if match:
        charset = match.group(1)
    return media_type, charset


def _decode_text(body: bytes, charset: str | None) -> str:
    encoding = "utf-8"
    if charset:
        try:
            codecs.lookup(charset)
            encoding = charset
        except LookupError:
            encoding = "utf-8"
    return body.decode(encoding, errors="replace")


def _extract_text(body: bytes, media_type: str, charset: str | None) -> str:
    decoded = _decode_text(body, charset)
    if media_type in {"text/html", "application/xhtml+xml"}:
        parser = _HTMLTextExtractor()
        parser.feed(decoded)
        parser.close()
        return parser.text()
    return decoded


class WebFetchTool:
    """HTTP(S) fetch с SSRF-защитой и лимитами."""

    manifest = ToolManifest(
        name="web.fetch",
        description=(
            "Fetch http/https text content with SSRF checks, redirect validation, "
            "max bytes, timeout and content-type allowlist"
        ),
        input_schema={
            "type": "object",
            "properties": {
                "url": {"type": "string", "minLength": 1},
                "max_bytes": {"type": "integer", "minimum": 1},
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        risk=ToolRisk.NETWORK,
        requires_approval=False,
        scopes=("web.read",),
        idempotent=True,
    )

    def __init__(
        self,
        *,
        timeout_s: float = 30.0,
        max_bytes: int = 200_000,
        max_redirects: int = 5,
        allowed_schemes: tuple[str, ...] = ("http", "https"),
        deny_private_networks: bool = True,
        allow_private: bool = False,
        allowed_hosts: tuple[str, ...] | None = None,
        blocked_hosts: tuple[str, ...] | None = None,
        allowed_content_types: tuple[str, ...] = DEFAULT_ALLOWED_CONTENT_TYPES,
        user_agent: str = "hellen-harness/1",
        resolver: Callable[[str, int], Sequence[str]] | None = None,
    ) -> None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("web.fetch timeout_s must be positive")
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise ValueError("web.fetch max_bytes must be a positive integer")
        if (
            isinstance(max_redirects, bool)
            or not isinstance(max_redirects, int)
            or max_redirects < 0
        ):
            raise ValueError("web.fetch max_redirects must be a non-negative integer")
        schemes = tuple(item.lower() for item in allowed_schemes)
        if not schemes or any(item not in {"http", "https"} for item in schemes):
            raise ValueError("web.fetch allowed_schemes must be subset of http/https")
        content_types = tuple(item.lower() for item in allowed_content_types)
        if not content_types:
            raise ValueError("web.fetch allowed_content_types must be non-empty")
        self._timeout_s = float(timeout_s)
        self._max_bytes = max_bytes
        self._max_redirects = max_redirects
        self._allowed_schemes = schemes
        self._deny_private_networks = bool(deny_private_networks and not allow_private)
        self._allowed_hosts = tuple(allowed_hosts) if allowed_hosts else None
        self._blocked_hosts = tuple(blocked_hosts) if blocked_hosts else None
        self._allowed_content_types = content_types
        self._user_agent = user_agent
        self._resolver = resolver

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def max_redirects(self) -> int:
        return self._max_redirects

    @property
    def allowed_hosts(self) -> tuple[str, ...] | None:
        return self._allowed_hosts

    @property
    def blocked_hosts(self) -> tuple[str, ...] | None:
        return self._blocked_hosts

    @property
    def allowed_schemes(self) -> tuple[str, ...]:
        return self._allowed_schemes

    @property
    def deny_private_networks(self) -> bool:
        return self._deny_private_networks

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del context
        url = arguments.get("url")
        if not isinstance(url, str) or not url.strip():
            raise WebFetchError("web.fetch requires non-empty string url")
        max_bytes = self._effective_max_bytes(arguments)
        result = await asyncio.to_thread(self._fetch, url.strip(), max_bytes)
        return ToolResult(ok=True, output=result)

    async def fetch(self, url: str, *, max_bytes: int | None = None) -> dict[str, Any]:
        if not isinstance(url, str) or not url.strip():
            raise WebFetchError("web.fetch requires non-empty string url")
        effective = self._max_bytes if max_bytes is None else self._check_max_bytes(max_bytes)
        return await asyncio.to_thread(self._fetch, url.strip(), effective)

    def _effective_max_bytes(self, arguments: Mapping[str, Any]) -> int:
        raw = arguments.get("max_bytes")
        if raw is None:
            return self._max_bytes
        return min(self._check_max_bytes(raw), self._max_bytes)

    @staticmethod
    def _check_max_bytes(raw: object) -> int:
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
            raise WebFetchError("web.fetch max_bytes must be a positive integer")
        return raw

    def _fetch(self, url: str, max_bytes: int) -> dict[str, Any]:
        current_url = url
        redirects = 0
        while True:
            host, port, parsed, addresses = self._validate_url(current_url)
            response = self._request_once(
                current_url,
                parsed,
                host,
                port,
                addresses[0],
                max_bytes=max_bytes,
            )
            location = _header(response.headers, "location")
            if response.status in _REDIRECT_STATUSES and location:
                redirects += 1
                if redirects > self._max_redirects:
                    raise WebFetchError(f"web.fetch exceeded max_redirects={self._max_redirects}")
                current_url = urljoin(current_url, location)
                continue
            content_type_header = _header(response.headers, "content-type") or ""
            media_type, charset = _parse_content_type(content_type_header)
            if not self._content_type_allowed(media_type):
                raise WebFetchError(
                    f"web.fetch content-type {media_type or '<missing>'!r} is not allowed"
                )
            text = _extract_text(response.body, media_type, charset)
            return {
                "final_url": current_url,
                "status": response.status,
                "content_type": media_type,
                "text": text,
                "truncated": response.truncated,
                "untrusted": True,
            }

    def _validate_url(
        self,
        url: str,
    ) -> tuple[str, int, SplitResult, tuple[str, ...]]:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        if scheme not in self._allowed_schemes:
            raise WebFetchError(f"web.fetch scheme {parsed.scheme!r} is not allowed")
        if parsed.username is not None or parsed.password is not None:
            raise WebFetchError("web.fetch URL must not contain credentials")
        host = parsed.hostname
        if host is None or not host.strip():
            raise WebFetchError("web.fetch URL requires host")
        host = host.lower().rstrip(".")
        try:
            port = parsed.port or (443 if scheme == "https" else 80)
        except ValueError as error:
            raise WebFetchError(f"web.fetch URL has invalid port: {error}") from error
        if self._blocked_hosts and _host_matches(self._blocked_hosts, host):
            raise WebFetchError(f"web.fetch host {host!r} is blocked")
        if self._allowed_hosts is not None and not _host_matches(self._allowed_hosts, host):
            raise WebFetchError(f"web.fetch host {host!r} is not in allowed_hosts")
        addresses = self._resolve_host(host, port)
        if not addresses:
            raise WebFetchError(f"web.fetch host {host!r} resolved to no addresses")
        if self._deny_private_networks:
            for address in addresses:
                reason = _forbidden_ip_reason(address)
                if reason is not None:
                    raise WebFetchError(f"web.fetch SSRF denied {host!r} -> {address!r}: {reason}")
        return host, port, parsed, addresses

    def _resolve_host(self, host: str, port: int) -> tuple[str, ...]:
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            literal = None
        if literal is not None:
            return (str(literal),)
        if self._resolver is not None:
            try:
                resolved = tuple(str(item) for item in self._resolver(host, port))
            except Exception as error:  # noqa: BLE001
                raise WebFetchError(
                    f"web.fetch DNS resolution failed for {host!r}: {error}"
                ) from error
            return resolved
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as error:
            raise WebFetchError(f"web.fetch DNS resolution failed for {host!r}: {error}") from error
        addresses: list[str] = []
        for info in infos:
            address = str(info[4][0])
            if address not in addresses:
                addresses.append(address)
        return tuple(addresses)

    def _request_once(
        self,
        url: str,
        parsed: SplitResult,
        host: str,
        port: int,
        address: str,
        *,
        timeout_s: float | None = None,
        max_bytes: int = 200_000,
    ) -> _FetchResponse:
        timeout = self._timeout_s if timeout_s is None else timeout_s
        connect_host = f"[{address}]" if ":" in address else address
        connection: http.client.HTTPConnection
        try:
            if parsed.scheme.lower() == "https":
                connection = _PinnedHTTPSConnection(
                    connect_host,
                    port,
                    server_hostname=host,
                    timeout=timeout,
                )
            else:
                connection = http.client.HTTPConnection(
                    connect_host,
                    port,
                    timeout=timeout,
                )
        except OSError as error:
            raise WebFetchError(f"web.fetch connection failed: {error}") from error
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        host_header = host if port in {80, 443} else f"{host}:{port}"
        headers = {
            "Host": host_header,
            "User-Agent": self._user_agent,
            "Accept": "*/*",
            "Accept-Encoding": "identity",
            "Connection": "close",
        }
        started = time.monotonic()
        try:
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            status = response.status
            response_headers = {key.lower(): value for key, value in response.getheaders()}
            if status in _REDIRECT_STATUSES:
                return _FetchResponse(status, response_headers, b"", False)
            body = bytearray()
            truncated = False
            while len(body) <= max_bytes:
                remaining = max_bytes + 1 - len(body)
                chunk = response.read(min(8192, remaining))
                if not chunk:
                    break
                body.extend(chunk)
                if time.monotonic() - started > timeout:
                    raise WebFetchError(f"web.fetch timeout after {self._timeout_s}s")
            if len(body) > max_bytes:
                truncated = True
                body = body[:max_bytes]
            return _FetchResponse(status, response_headers, bytes(body), truncated)
        except WebFetchError:
            raise
        except TimeoutError as error:
            raise WebFetchError(f"web.fetch timeout after {self._timeout_s}s") from error
        except (OSError, http.client.HTTPException, ssl.SSLError) as error:
            raise WebFetchError(f"web.fetch network error: {error}") from error
        finally:
            connection.close()

    def _content_type_allowed(self, media_type: str) -> bool:
        if not media_type:
            return False
        for allowed in self._allowed_content_types:
            if allowed == media_type:
                return True
            if allowed.endswith("/*") and media_type.startswith(allowed[:-1]):
                return True
        return False


def _header(headers: Mapping[str, str], name: str) -> str | None:
    lowered = name.lower()
    for key, value in headers.items():
        if key.lower() == lowered:
            return value
    return None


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


def _host_matches(allowed: Sequence[str], host: str) -> bool:
    normalized_host = host.lower().rstrip(".")
    for raw in allowed:
        item = raw.lower().rstrip(".")
        if normalized_host == item or normalized_host.endswith("." + item):
            return True
    return False


def _normalize_policy_hosts(
    raw: Sequence[str] | None,
    *,
    what: str,
) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = (raw,)
    normalized: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"web.fetch policy {what} must contain non-empty strings")
        value = item.strip().lower().rstrip(".")
        if value not in normalized:
            normalized.append(value)
    return tuple(normalized)


class WebFetchPolicy:
    """Allowlist-first approval policy для web.fetch URL host.

    - host в allowed_hosts -> allowed, requires_approval=False;
    - host вне/без allowlist -> allowed, requires_approval=True (не deny);
    - blocked host / invalid scheme / malformed URL -> deny;
    - SSRF checks, redirects, content-type и лимиты остаются в WebFetchTool.
    """

    def __init__(
        self,
        allowed_hosts: Sequence[str] | None = None,
        *,
        blocked_hosts: Sequence[str] | None = None,
        allowed_schemes: Sequence[str] | None = None,
        tool: WebFetchTool | None = None,
        base_policy: Any | None = None,
        fallback_policy: Any | None = None,
    ) -> None:
        if base_policy is not None and fallback_policy is not None:
            raise ValueError("pass base_policy or fallback_policy, not both")
        self._base_policy = base_policy if base_policy is not None else fallback_policy
        if allowed_hosts is None and tool is not None:
            allowed_hosts = tool.allowed_hosts
        if blocked_hosts is None and tool is not None:
            blocked_hosts = tool.blocked_hosts
        if allowed_schemes is None:
            allowed_schemes = tool.allowed_schemes if tool is not None else ("http", "https")
        schemes = tuple(str(item).lower() for item in allowed_schemes)
        if not schemes or any(item not in {"http", "https"} for item in schemes):
            raise ValueError("web.fetch policy allowed_schemes must be subset of http/https")
        self._allowed_hosts = _normalize_policy_hosts(
            allowed_hosts,
            what="allowed_hosts",
        )
        self._blocked_hosts = _normalize_policy_hosts(
            blocked_hosts,
            what="blocked_hosts",
        )
        self._allowed_schemes = schemes

    @property
    def allowed_hosts(self) -> tuple[str, ...] | None:
        return self._allowed_hosts

    @property
    def blocked_hosts(self) -> tuple[str, ...] | None:
        return self._blocked_hosts

    @property
    def allowed_schemes(self) -> tuple[str, ...]:
        return self._allowed_schemes

    def _fetch_decision(self, call: ToolCall) -> ToolPolicyDecision:
        raw_url = call.arguments.get("url") if isinstance(call.arguments, Mapping) else None
        if not isinstance(raw_url, str) or not raw_url.strip():
            return ToolPolicyDecision(
                allowed=False,
                reason="web.fetch URL requires non-empty string url",
            )
        url = raw_url.strip()
        try:
            parsed = urlsplit(url)
        except ValueError as error:
            return ToolPolicyDecision(
                allowed=False,
                reason=f"web.fetch URL is invalid: {error}",
            )
        scheme = parsed.scheme.lower()
        if scheme not in self._allowed_schemes:
            return ToolPolicyDecision(
                allowed=False,
                reason=f"web.fetch scheme {parsed.scheme!r} is not allowed",
            )
        if parsed.username is not None or parsed.password is not None:
            return ToolPolicyDecision(
                allowed=False,
                reason="web.fetch URL must not contain credentials",
            )
        host = parsed.hostname
        if host is None or not host.strip():
            return ToolPolicyDecision(
                allowed=False,
                reason="web.fetch URL requires host",
            )
        host = host.lower().rstrip(".")
        try:
            _port = parsed.port
        except ValueError as error:
            return ToolPolicyDecision(
                allowed=False,
                reason=f"web.fetch URL has invalid port: {error}",
            )
        if self._blocked_hosts and _host_matches(self._blocked_hosts, host):
            return ToolPolicyDecision(
                allowed=False,
                reason=f"web.fetch host {host!r} is blocked",
            )
        if self._allowed_hosts and _host_matches(self._allowed_hosts, host):
            return ToolPolicyDecision(
                allowed=True,
                requires_approval=False,
                reason=f"web.fetch host {host!r} is allowlisted",
            )
        return ToolPolicyDecision(
            allowed=True,
            requires_approval=True,
            reason="web.fetch host requires approval (not in allowed_hosts)",
        )

    @staticmethod
    def _call_base(
        policy: Any,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> Any:
        method = getattr(policy, "decide", None)
        fn = method if callable(method) else policy
        if not callable(fn):
            raise TypeError("base policy must be callable or implement decide()")
        try:
            signature = inspect.signature(fn)
        except (TypeError, ValueError):
            return fn(spec, call, context)
        positional = [
            item
            for item in signature.parameters.values()
            if item.kind in (item.POSITIONAL_ONLY, item.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            item.kind is item.VAR_POSITIONAL for item in signature.parameters.values()
        )
        if has_varargs or len(positional) >= 3:
            return fn(spec, call, context)
        if len(positional) == 2:
            return fn(call, context)
        if len(positional) == 1:
            return fn(call)
        return fn()

    @staticmethod
    def _normalize_base_decision(raw: Any) -> ToolPolicyDecision:
        if isinstance(raw, ToolPolicyDecision):
            return raw
        if isinstance(raw, bool):
            return ToolPolicyDecision(
                allowed=raw,
                reason="allowed" if raw else "denied by base policy",
            )
        raise TypeError("base policy must return ToolPolicyDecision or bool")

    def _combine(
        self,
        base: ToolPolicyDecision,
        fetch: ToolPolicyDecision,
    ) -> ToolPolicyDecision:
        if not base.allowed:
            return base
        if not fetch.allowed:
            return fetch
        requires: bool | None
        if fetch.requires_approval is True:
            requires = True
        elif fetch.requires_approval is False:
            requires = base.requires_approval is True
        else:
            requires = base.requires_approval
        reason = base.reason
        if fetch.reason and fetch.reason not in reason:
            reason = f"{base.reason}; {fetch.reason}" if reason else fetch.reason
        return ToolPolicyDecision(
            allowed=True,
            reason=reason,
            requires_approval=requires,
        )

    def decide(
        self,
        spec: ToolSpec,
        call: ToolCall,
        context: ToolContext,
    ) -> ToolPolicyDecision | Any:
        fetch: ToolPolicyDecision | None = None
        if spec.name == "web.fetch":
            fetch = self._fetch_decision(call)
        base = self._base_policy
        if base is None:
            if fetch is not None:
                return fetch
            return ToolPolicyDecision(
                allowed=True,
                requires_approval=None,
                reason="web.fetch policy does not apply",
            )
        raw = self._call_base(base, spec, call, context)
        if inspect.isawaitable(raw):

            async def combine_async() -> ToolPolicyDecision:
                base_decision = self._normalize_base_decision(await raw)
                if fetch is None:
                    return base_decision
                return self._combine(base_decision, fetch)

            return combine_async()
        base_decision = self._normalize_base_decision(raw)
        if fetch is None:
            return base_decision
        return self._combine(base_decision, fetch)


class WebSearchTool:
    """web.search поверх injectable WebSearchProvider."""

    manifest = ToolManifest(
        name="web.search",
        description="Search the web through configured WebSearchProvider",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "limit": {"type": "integer", "minimum": 1},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        risk=ToolRisk.NETWORK,
        requires_approval=False,
        scopes=("web.read",),
        idempotent=True,
    )

    def __init__(
        self,
        provider: WebSearchProvider | None = None,
        *,
        max_results: int = 10,
        timeout_s: float = 10.0,
    ) -> None:
        if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 1:
            raise ValueError("web.search max_results must be a positive integer")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("web.search timeout_s must be positive")
        self._provider = provider
        self._max_results = max_results
        self._timeout_s = float(timeout_s)

    @classmethod
    def from_provider(
        cls,
        provider: WebSearchProvider | None = None,
        *,
        max_results: int = 10,
        timeout_s: float = 10.0,
    ) -> WebSearchTool:
        return cls(provider, max_results=max_results, timeout_s=timeout_s)

    @classmethod
    def from_config(
        cls,
        provider: WebSearchProvider | None = None,
        *,
        max_results: int = 10,
        timeout_s: float = 10.0,
    ) -> WebSearchTool:
        return cls(provider, max_results=max_results, timeout_s=timeout_s)

    @property
    def provider(self) -> WebSearchProvider | None:
        return self._provider

    async def call(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        del context
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise WebSearchError("web.search requires non-empty string query")
        raw_limit = arguments.get("limit")
        if raw_limit is None:
            limit = self._max_results
        elif isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 1:
            raise WebSearchError("web.search limit must be a positive integer")
        else:
            limit = min(raw_limit, self._max_results)
        output = await self.search(query.strip(), limit)
        return ToolResult(ok=True, output=output)

    async def search(self, query: str, limit: int | None = None) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise WebSearchError("web.search requires non-empty string query")
        effective_limit = self._max_results if limit is None else min(limit, self._max_results)
        if effective_limit < 1:
            raise WebSearchError("web.search limit must be positive")
        if self._provider is None:
            raise WebSearchError("web.search provider is not configured")
        try:
            raw = await asyncio.wait_for(
                self._call_provider(query.strip(), effective_limit),
                timeout=self._timeout_s,
            )
        except TimeoutError as error:
            raise WebSearchError(f"web.search timeout after {self._timeout_s}s") from error
        except WebSearchError:
            raise
        except Exception as error:  # noqa: BLE001 - provider errors -> explicit tool error
            raise WebSearchError(f"web.search provider error: {error}") from error
        if not isinstance(raw, Sequence) or isinstance(raw, str | bytes):
            raise WebSearchError("web.search provider must return a sequence")
        sources: list[dict[str, Any]] = []
        for item in list(raw)[:effective_limit]:
            normalized = _normalize_search_item(item)
            sources.append(
                {
                    "title": normalized.title,
                    "url": normalized.url,
                    "snippet": normalized.snippet,
                    "published_at": normalized.published_at,
                }
            )
        return {
            "query": query.strip(),
            "sources": sources,
            "count": len(sources),
            "limit": effective_limit,
        }

    async def _call_provider(self, query: str, limit: int) -> Any:
        assert self._provider is not None
        method = getattr(self._provider, "search", None)
        if not callable(method):
            raise WebSearchError("web.search provider must implement search()")
        raw = method(query, limit)
        if asyncio.iscoroutine(raw) or hasattr(raw, "__await__"):
            return await raw
        return raw


def _normalize_search_item(item: Any) -> WebSearchItem:
    if isinstance(item, WebSearchItem):
        return item
    if isinstance(item, Mapping):
        title = item.get("title")
        url = item.get("url")
        snippet = item.get("snippet", "")
        published_at = item.get("published_at")
        if not isinstance(title, str) or not isinstance(url, str):
            raise WebSearchError("web.search source requires title/url strings")
        if not isinstance(snippet, str):
            snippet = str(snippet)
        if published_at is not None and not isinstance(published_at, str):
            published_at = str(published_at)
        return WebSearchItem(
            title=title,
            url=url,
            snippet=snippet,
            published_at=published_at,
        )
    raise WebSearchError(f"web.search unsupported source item {item!r}")


__all__ = [
    "DEFAULT_ALLOWED_CONTENT_TYPES",
    "WebFetchError",
    "WebFetchPolicy",
    "WebFetchTool",
    "WebSearchError",
    "WebSearchTool",
]
