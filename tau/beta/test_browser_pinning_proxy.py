"""tau/beta: local DNS-pinning proxy for Playwright browser sessions."""

from __future__ import annotations

import asyncio
import contextlib
import json
from typing import Any, cast

from hellen_alphabet.psi.contracts.alpha import Actor

from hellen_harness.beta.public.browser import (
    PINNING_PROXY_DISABLED_FEATURES,
    PINNING_PROXY_HARDENING_ARGS,
    BrowserPinningProxy,
    BrowserTool,
    PlaywrightBrowserBackend,
)
from hellen_harness.psi.contracts.alpha import (
    SessionId,
    ToolCall,
    ToolContext,
)
from hellen_harness.psi.contracts.beta import ToolDispatcher, ToolRegistry


class FakeOriginReader:
    def __init__(self, data: bytes = b"", *, eof: bool = False) -> None:
        self._buffer = bytearray(data)
        self._eof = eof or bool(data)
        self._event = asyncio.Event()
        if self._buffer or self._eof:
            self._event.set()

    def feed(self, data: bytes) -> None:
        if data:
            self._buffer.extend(data)
            self._eof = False
            self._event.set()

    def feed_eof(self) -> None:
        self._eof = True
        self._event.set()

    async def read(self, size: int = 65536) -> bytes:
        while not self._buffer and not self._eof:
            self._event.clear()
            await self._event.wait()
        if not self._buffer:
            return b""
        limit = len(self._buffer) if size is None or size < 0 else min(size, len(self._buffer))
        chunk = bytes(self._buffer[:limit])
        del self._buffer[:limit]
        if not self._buffer and not self._eof:
            self._event.clear()
        return chunk


class FakeOriginWriter:
    def __init__(self) -> None:
        self.data = bytearray()
        self.closed = False
        self.drained = 0
        self._event = asyncio.Event()

    def write(self, data: bytes) -> None:
        self.data.extend(data)
        self._event.set()

    async def drain(self) -> None:
        self.drained += 1
        await asyncio.sleep(0)

    def close(self) -> None:
        self.closed = True
        self._event.set()

    async def wait_closed(self) -> None:
        return None

    async def wait_for_bytes(self, expected: bytes, timeout: float = 1.0) -> None:
        deadline = asyncio.get_running_loop().time() + timeout
        while expected not in self.data:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise AssertionError(f"origin did not receive {expected!r}: {self.data!r}")
            self._event.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._event.wait(), timeout=remaining)


class FakeTransport:
    def __init__(
        self,
        *,
        reader: FakeOriginReader | None = None,
        writer: FakeOriginWriter | None = None,
        factory: Any | None = None,
        error: Exception | None = None,
    ) -> None:
        self.calls: list[tuple[str, int]] = []
        self._reader = reader
        self._writer = writer
        self._factory = factory
        self._error = error

    async def connect(self, ip: str, port: int) -> tuple[Any, Any]:
        self.calls.append((ip, port))
        if self._error is not None:
            raise self._error
        if self._factory is not None:
            return cast(tuple[Any, Any], self._factory(ip, port))
        return self._reader or FakeOriginReader(), self._writer or FakeOriginWriter()


def _which_public(host: str, port: int) -> tuple[str, ...]:
    del host, port
    return ("93.184.216.34",)


async def _start_proxy(
    transport: Any,
    *,
    allowed_domains: tuple[str, ...] = ("public.example",),
    resolver: Any = _which_public,
    allow_private: bool = False,
    timeout_s: float = 2.0,
    owner: str | None = None,
    session_id: str | None = None,
    log_sink: Any = None,
) -> BrowserPinningProxy:
    proxy = BrowserPinningProxy(
        allowed_domains,
        allow_private=allow_private,
        resolver=resolver,
        timeout_s=timeout_s,
        connector=transport,
        owner=owner,
        session_id=session_id,
        log_sink=log_sink,
    )
    await proxy.start()
    return proxy


async def _request_via_proxy(
    proxy: BrowserPinningProxy,
    request: bytes,
    *,
    close_after: bool = True,
) -> bytes:
    reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
    try:
        writer.write(request)
        await writer.drain()
        return await asyncio.wait_for(reader.read(), timeout=2.0)
    finally:
        if close_after:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()


async def test_proxy_http_absolute_form_pins_ip_forwards_redirect_and_safe_logs() -> None:
    reader = FakeOriginReader(
        b"HTTP/1.1 302 Found\r\n"
        b"Location: http://public.example/next\r\n"
        b"Content-Length: 0\r\n"
        b"Connection: close\r\n\r\n"
    )
    writer = FakeOriginWriter()
    transport = FakeTransport(reader=reader, writer=writer)
    logs: list[dict[str, Any]] = []
    proxy = await _start_proxy(
        transport,
        owner="participant:alice",
        session_id="browser-s1",
        log_sink=logs.append,
    )
    try:
        raw = await _request_via_proxy(
            proxy,
            (
                b"GET http://public.example/start?token=query-secret HTTP/1.1\r\n"
                b"Host: public.example\r\n"
                b"Proxy-Authorization: Basic c2VjcmV0\r\n"
                b"User-Agent: test\r\n\r\n"
            ),
        )
        assert raw.startswith(b"HTTP/1.1 302 Found")
        assert b"Location: http://public.example/next" in raw
        assert transport.calls == [("93.184.216.34", 80)]  # pinned IP, no second DNS
        forwarded = bytes(writer.data)
        assert forwarded.startswith(b"GET /start?token=query-secret HTTP/1.1\r\n")
        assert b"Host: public.example\r\n" in forwarded
        assert b"Connection: close\r\n" in forwarded
        assert b"Proxy-Authorization" not in forwarded
        assert b"User-Agent: test\r\n" in forwarded

        assert len(proxy.requests) == 1
        record = proxy.requests[0]
        assert record["kind"] == "http"
        assert record["method"] == "GET"
        assert record["host"] == "public.example"
        assert record["port"] == 80
        assert record["pinned_ip"] == "93.184.216.34"
        assert record["status"] == 302
        assert record["allowed"] is True
        assert record["owner"] == "participant:alice"
        assert record["session_id"] == "browser-s1"
        assert record["error"] is None
        assert proxy.denied_requests == []
        assert proxy.errors == []
        # Safe logs/metadata never contain path/query or proxy credentials.
        combined = json.dumps(
            {
                "requests": proxy.requests,
                "logs": logs,
                "metadata": proxy.metadata,
                "errors": proxy.errors,
            }
        )
        for secret in ("query-secret", "token=", "/start", "c2VjcmV0", "Authorization"):
            assert secret not in combined
    finally:
        await proxy.close()


async def test_proxy_https_connect_tunnel_is_raw_byte_pinned() -> None:
    origin_reader = FakeOriginReader()
    origin_writer = FakeOriginWriter()
    transport = FakeTransport(reader=origin_reader, writer=origin_writer)
    logs: list[dict[str, Any]] = []
    proxy = await _start_proxy(
        transport,
        allowed_domains=("secure.example",),
        log_sink=logs.append,
    )
    client_reader, client_writer = await asyncio.open_connection("127.0.0.1", proxy.port)
    try:
        client_writer.write(
            b"CONNECT secure.example:443 HTTP/1.1\r\nHost: secure.example:443\r\n\r\n"
        )
        await client_writer.drain()
        head = await asyncio.wait_for(client_reader.readuntil(b"\r\n\r\n"), timeout=2.0)
        assert head.startswith(b"HTTP/1.1 200 Connection Established")
        assert transport.calls == [("93.184.216.34", 443)]

        client_hello = b"CLIENT-TLS-HELLO-RAW"
        await origin_writer.wait_for_bytes(b"")
        client_writer.write(client_hello)
        await client_writer.drain()
        await origin_writer.wait_for_bytes(client_hello)

        server_hello = b"SERVER-TLS-HELLO-RAW"
        origin_reader.feed(server_hello)
        received = await asyncio.wait_for(client_reader.readexactly(len(server_hello)), timeout=2.0)
        assert received == server_hello
        # TLS is not terminated: raw bytes are preserved both ways (SNI stays browser-side).
        assert origin_writer.data == client_hello

        assert len(proxy.requests) == 1
        record = proxy.requests[0]
        assert record["kind"] == "connect"
        assert record["method"] == "CONNECT"
        assert record["host"] == "secure.example"
        assert record["port"] == 443
        assert record["pinned_ip"] == "93.184.216.34"
        assert record["status"] == 200
        assert record["allowed"] is True
        # No raw target bytes/authority secrets in safe logs.
        combined = json.dumps({"requests": proxy.requests, "logs": logs})
        assert "CLIENT-TLS-HELLO" not in combined
        assert "SERVER-TLS-HELLO" not in combined
    finally:
        client_writer.close()
        with contextlib.suppress(Exception):
            await client_writer.wait_closed()
        await proxy.close()


async def test_proxy_denies_allowlist_private_credentials_dns_and_connect_errors() -> None:
    transport = FakeTransport()
    resolver_calls: list[tuple[str, int]] = []

    def resolver(host: str, port: int) -> tuple[str, ...]:
        resolver_calls.append((host, port))
        if host == "private.example":
            return ("127.0.0.1",)
        if host == "v6private.example":
            return ("::1",)
        if host == "dnsfail.example":
            raise OSError("dns down")
        return ("93.184.216.34",)

    proxy = await _start_proxy(
        transport,
        allowed_domains=("public.example",),
        resolver=resolver,
    )
    try:
        # Allowlist denied with secret-looking path/query; response 403, no logs leak.
        denied = await _request_via_proxy(
            proxy,
            b"GET http://evil.example/secret-path?token=top-secret HTTP/1.1\r\n"
            b"Host: evil.example\r\n\r\n",
        )
        assert denied.startswith(b"HTTP/1.1 403")
        assert transport.calls == []
        assert proxy.requests[-1]["allowed"] is False
        assert proxy.requests[-1]["status"] == 403
        assert proxy.requests[-1]["host"] == "evil.example"
        combined = json.dumps(
            {"requests": proxy.requests, "metadata": proxy.metadata, "errors": proxy.errors}
        )
        assert "top-secret" not in combined
        assert "secret-path" not in combined
        assert "token=" not in combined

        # Credentials in absolute-form URL denied and never logged.
        cred = await _request_via_proxy(
            proxy,
            b"GET http://user:pass@public.example/x?token=cred-secret HTTP/1.1\r\n\r\n",
        )
        assert cred.startswith(b"HTTP/1.1 403")
        assert "user" not in json.dumps(
            {"requests": proxy.requests, "errors": proxy.errors}
        ) or "user:pass" not in json.dumps(proxy.requests)
        assert "cred-secret" not in json.dumps(proxy.requests)
        assert "user:pass" not in json.dumps(proxy.requests)
        assert transport.calls == []

        # Credentials in CONNECT target denied.
        connect_cred = await _request_via_proxy(
            proxy,
            b"CONNECT user:pass@public.example:443 HTTP/1.1\r\n\r\n",
        )
        assert connect_cred.startswith(b"HTTP/1.1 403")
        assert transport.calls == []

        # Private IPv4/IPv6 denied by SSRF even with wildcard allowlist.
        private_proxy = await _start_proxy(
            FakeTransport(),
            allowed_domains=("*",),
            resolver=resolver,
        )
        try:
            v4 = await _request_via_proxy(
                private_proxy,
                b"GET http://private.example/ HTTP/1.1\r\n\r\n",
            )
            assert v4.startswith(b"HTTP/1.1 403")
            v6_connect = await _request_via_proxy(
                private_proxy,
                b"CONNECT v6private.example:443 HTTP/1.1\r\n\r\n",
            )
            assert v6_connect.startswith(b"HTTP/1.1 403")
            assert private_proxy.requests[-1]["allowed"] is False
            assert private_proxy.requests[-1]["status"] == 403
        finally:
            await private_proxy.close()

        # DNS resolution failure -> 502 Bad Gateway, fail-closed.
        dns_proxy = await _start_proxy(
            FakeTransport(),
            allowed_domains=("*",),
            resolver=resolver,
        )
        try:
            dns_response = await _request_via_proxy(
                dns_proxy,
                b"GET http://dnsfail.example/secret?token=hidden HTTP/1.1\r\n\r\n",
            )
            assert dns_response.startswith(b"HTTP/1.1 502")
            assert dns_proxy.requests[-1]["allowed"] is False
            assert dns_proxy.requests[-1]["status"] == 502
            assert "hidden" not in json.dumps(dns_proxy.requests)
        finally:
            await dns_proxy.close()

        # Upstream connection failure -> 502 with pinned IP in metadata, no URL leak.
        failing_proxy = await _start_proxy(
            FakeTransport(error=OSError("connection refused")),
            allowed_domains=("public.example",),
        )
        try:
            upstream = await _request_via_proxy(
                failing_proxy,
                b"GET http://public.example/path?token=up-secret HTTP/1.1\r\n\r\n",
            )
            assert upstream.startswith(b"HTTP/1.1 502")
            record = failing_proxy.requests[-1]
            assert record["status"] == 502
            assert record["allowed"] is False
            assert record["pinned_ip"] == "93.184.216.34"
            assert "up-secret" not in json.dumps(failing_proxy.requests)
        finally:
            await failing_proxy.close()
    finally:
        await proxy.close()


async def test_proxy_dns_rebind_pins_first_resolution_and_blocks_later_private() -> None:
    addresses = iter((("93.184.216.34",), ("127.0.0.1",)))
    calls: list[tuple[str, int]] = []

    def rebinding_resolver(host: str, port: int) -> tuple[str, ...]:
        calls.append((host, port))
        return next(addresses)

    transport = FakeTransport(
        factory=lambda ip, port: (
            FakeOriginReader(
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
            ),
            FakeOriginWriter(),
        )
    )
    proxy = await _start_proxy(
        transport,
        allowed_domains=("rebind.example",),
        resolver=rebinding_resolver,
    )
    try:
        first = await _request_via_proxy(
            proxy,
            b"GET http://rebind.example/first HTTP/1.1\r\nHost: rebind.example\r\n\r\n",
        )
        assert first.startswith(b"HTTP/1.1 200 OK")
        assert transport.calls == [("93.184.216.34", 80)]
        assert calls == [("rebind.example", 80)]

        # Rebinding DNS now points to loopback; second request must be denied,
        # never connecting to the private IP and resolving exactly once.
        second = await _request_via_proxy(
            proxy,
            b"GET http://rebind.example/second HTTP/1.1\r\nHost: rebind.example\r\n\r\n",
        )
        assert second.startswith(b"HTTP/1.1 403")
        assert transport.calls == [("93.184.216.34", 80)]
        assert calls == [("rebind.example", 80), ("rebind.example", 80)]
        assert proxy.requests[-1]["allowed"] is False
        assert proxy.requests[-1]["status"] == 403
    finally:
        await proxy.close()


async def test_proxy_timeout_close_scope_metadata_and_log_sink() -> None:
    slow_reader = FakeOriginReader()  # never feeds response or EOF
    transport = FakeTransport(reader=slow_reader, writer=FakeOriginWriter())
    logs: list[dict[str, Any]] = []
    proxy = await _start_proxy(
        transport,
        timeout_s=0.05,
        owner="participant:alice",
        session_id="browser-slow",
        log_sink=logs.append,
    )
    try:
        response = await _request_via_proxy(
            proxy,
            b"GET http://public.example/slow?token=slow-secret HTTP/1.1\r\n\r\n",
        )
        assert response.startswith(b"HTTP/1.1 502")
        assert proxy.metadata["owner"] == "participant:alice"
        assert proxy.metadata["session_id"] == "browser-slow"
        assert proxy.metadata["host"] == "127.0.0.1"
        assert proxy.metadata["port"] == proxy.port
        assert proxy.metadata["requests"] == len(proxy.requests)
        assert any("timed out" in error for error in proxy.errors)
        combined = json.dumps(
            {"requests": proxy.requests, "logs": logs, "metadata": proxy.metadata}
        )
        assert "slow-secret" not in combined
        assert "token=" not in combined
        proxy.set_scope("participant:bob", "browser-bob")
        assert proxy.owner == "participant:bob"
        assert proxy.session_id == "browser-bob"
    finally:
        await proxy.close()
    assert proxy.closed is True
    assert proxy.started is False
    assert proxy.metadata["closed"] is True
    assert not proxy._tasks  # noqa: SLF001


async def test_backend_launches_with_pinning_proxy_route_guard_and_owner_scope() -> None:
    launch_args_seen: list[list[str]] = []

    class FakePage:
        def __init__(self) -> None:
            self.url = ""
            self.pattern: str | None = None
            self.handler: Any = None
            self.closed = False

        def route(self, pattern: str, handler: Any) -> None:
            self.pattern = pattern
            self.handler = handler

        async def goto(self, url: str, wait_until: str | None = None) -> None:
            del wait_until
            self.url = url

        async def aria_snapshot(self) -> str:
            return "- heading 'Pinned'"

        async def title(self) -> str:
            return "Pinned"

        async def close(self) -> None:
            self.closed = True

    class FakeContext:
        def __init__(self) -> None:
            self.page = FakePage()

        async def new_page(self) -> FakePage:
            return self.page

        async def close(self) -> None:
            await self.page.close()

    class FakeBrowser:
        def __init__(self) -> None:
            self.context = FakeContext()

        async def new_context(self) -> FakeContext:
            return self.context

        async def close(self) -> None:
            await self.context.close()

    class FakeChromium:
        async def launch(self, **kwargs: Any) -> FakeBrowser:
            launch_args_seen.append(list(kwargs.get("args") or []))
            return FakeBrowser()

    class FakePlaywright:
        def __init__(self) -> None:
            self.chromium = FakeChromium()

    fake_pw = FakePlaywright()
    backend = PlaywrightBrowserBackend(
        driver=fake_pw,
        allowed_domains=("example.com",),
        resolver=_which_public,
        launch_args=("--no-sandbox",),
        pinning_proxy=True,
    )
    proxy = backend.pinning_proxy
    assert proxy is not None
    await backend.ensure_available()
    assert proxy.started is True
    assert proxy.port > 0
    assert launch_args_seen
    args = launch_args_seen[0]
    assert "--no-sandbox" in args
    assert f"--proxy-server=http://127.0.0.1:{proxy.port}" in args
    assert "--proxy-bypass-list=<-loopback>" in args
    assert "--disable-quic" in args
    assert "--force-webrtc-ip-handling-policy=disable_non_proxied_udp" in args
    assert "--disable-features=WebRtcHideLocalIpsWithMdns" in args
    assert args.count("--disable-quic") == 1
    assert args.count("--force-webrtc-ip-handling-policy=disable_non_proxied_udp") == 1
    assert sum(arg.startswith("--disable-features=") for arg in args) == 1
    # No implicit localhost bypass remains.
    assert not any(
        arg.startswith("--proxy-bypass-list=") and arg != "--proxy-bypass-list=<-loopback>"
        for arg in args
    )
    navigated = await backend.navigate("session-1", "https://example.com/")
    assert navigated["url"] == "https://example.com/"
    # Route guard remains active in addition to proxy pinning.
    driver_page = backend._driver  # noqa: SLF001
    page = driver_page._pages["session-1"]  # noqa: SLF001
    assert page.pattern == "**/*"
    assert callable(page.handler)
    await backend.close()
    assert proxy.closed is True

    # Default behavior remains unchanged: no proxy launch args without opt-in.
    launch_args_seen.clear()
    plain_backend = PlaywrightBrowserBackend(
        driver=FakePlaywright(),
        allowed_domains=("example.com",),
        resolver=_which_public,
    )
    assert plain_backend.pinning_proxy is None
    await plain_backend.ensure_available()
    assert launch_args_seen
    assert not any("--proxy-server=" in arg for arg in launch_args_seen[0])
    assert not any("--proxy-bypass-list=" in arg for arg in launch_args_seen[0])
    assert not any(arg == "--disable-quic" for arg in launch_args_seen[0])
    assert not any(
        arg.startswith("--force-webrtc-ip-handling-policy=") for arg in launch_args_seen[0]
    )
    assert not any(arg.startswith("--disable-features=") for arg in launch_args_seen[0])
    await plain_backend.close()

    # External proxy ownership: backend starts it, close leaves it for caller.
    external = BrowserPinningProxy(
        ("example.com",),
        resolver=_which_public,
    )
    external_backend = PlaywrightBrowserBackend(
        driver=FakePlaywright(),
        allowed_domains=("example.com",),
        resolver=_which_public,
        pinning_proxy=external,
    )
    await external_backend.ensure_available()
    assert external.started is True
    await external_backend.close()
    assert external.closed is False
    await external.close()

    # BrowserTool owner/session isolation is preserved with pinning proxy.
    tool = BrowserTool(
        driver=FakePlaywright(),
        allowed_domains=("example.com",),
        resolver=_which_public,
        pinning_proxy=True,
    )
    dispatcher = ToolDispatcher(
        ToolRegistry(builtins=[tool]),
        approval_gate=type(
            "Gate",
            (),
            {"check": lambda self, spec, call, context: True},
        )(),
    )
    alice_ctx = ToolContext(
        actor=Actor.USER,
        scopes=frozenset({"browser"}),
        session_id=SessionId("owner-a"),
        metadata={"owner": "alice"},
    )
    bob_ctx = ToolContext(
        actor=Actor.USER,
        scopes=frozenset({"browser"}),
        session_id=SessionId("owner-b"),
        metadata={"owner": "bob"},
    )
    nav = await dispatcher.execute(
        ToolCall(
            id="nav-1",
            name="browser.navigate",
            arguments={"session_id": "shared", "url": "https://example.com/"},
        ),
        alice_ctx,
    )
    assert nav.ok is True
    denied = await dispatcher.execute(
        ToolCall(
            id="snap-1",
            name="browser.snapshot",
            arguments={"session_id": "shared"},
        ),
        bob_ctx,
    )
    assert denied.ok is False
    assert denied.error_code == "permission_denied"
    backend_proxy = tool.backend.pinning_proxy  # type: ignore[attr-defined]
    assert backend_proxy is not None
    await tool.close()
    assert backend_proxy.closed is True


async def test_pinning_proxy_launch_args_preserve_user_args_and_dedupe_hardening() -> None:
    launch_args_seen: list[list[str]] = []

    class LaunchBrowser:
        async def close(self) -> None:
            return None

    class LaunchChromium:
        async def launch(self, **kwargs: Any) -> LaunchBrowser:
            launch_args_seen.append(list(kwargs.get("args") or []))
            return LaunchBrowser()

    class LaunchPlaywright:
        def __init__(self) -> None:
            self.chromium = LaunchChromium()

    user_args = (
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--disable-features=Translate,BackForwardCache",
        "--disable-features=Translate,Extra",
        "--disable-quic",
        "--disable-quic",
        "--force-webrtc-ip-handling-policy=default",
        "--proxy-server=http://evil.invalid:9999",
        "--proxy-bypass-list=*",
        "--enable-features=SomeFeature,WebRtcHideLocalIpsWithMdns,OtherFeature",
    )
    backend = PlaywrightBrowserBackend(
        driver=LaunchPlaywright(),
        allowed_domains=("example.com",),
        resolver=_which_public,
        launch_args=user_args,
        pinning_proxy=True,
    )
    proxy = backend.pinning_proxy
    assert proxy is not None
    await backend.ensure_available()
    try:
        assert launch_args_seen
        args = launch_args_seen[0]
        assert args.count("--no-sandbox") == 1
        assert args.count("--disable-dev-shm-usage") == 1
        assert args.count("--disable-quic") == 1
        assert args.count("--force-webrtc-ip-handling-policy=disable_non_proxied_udp") == 1
        assert not any("=default" in arg for arg in args if arg.startswith("--force-webrtc"))
        proxy_args = [arg for arg in args if arg.startswith("--proxy-server=")]
        assert proxy_args == [f"--proxy-server=http://127.0.0.1:{proxy.port}"]
        bypass_args = [arg for arg in args if arg.startswith("--proxy-bypass-list=")]
        assert bypass_args == ["--proxy-bypass-list=<-loopback>"]
        disable_args = [arg for arg in args if arg.startswith("--disable-features=")]
        assert len(disable_args) == 1
        disabled = disable_args[0].split("=", 1)[1].split(",")
        assert disabled == [
            "Translate",
            "BackForwardCache",
            "Extra",
            "WebRtcHideLocalIpsWithMdns",
        ]
        assert len(disabled) == len(set(disabled))
        enable_args = [arg for arg in args if arg.startswith("--enable-features=")]
        assert len(enable_args) == 1
        enabled = enable_args[0].split("=", 1)[1].split(",")
        assert enabled == ["SomeFeature", "OtherFeature"]
        # No duplicate exact flags anywhere.
        assert len(args) == len(set(args))
    finally:
        await backend.close()

    # Already-hardened user args are not duplicated and user disabled features stay.
    launch_args_seen.clear()
    prehardened = PlaywrightBrowserBackend(
        driver=LaunchPlaywright(),
        allowed_domains=("example.com",),
        resolver=_which_public,
        launch_args=(
            "--disable-quic",
            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
            "--disable-features=WebRtcHideLocalIpsWithMdns,CustomFeature",
        ),
        pinning_proxy=True,
    )
    await prehardened.ensure_available()
    try:
        assert launch_args_seen
        args = launch_args_seen[0]
        assert args.count("--disable-quic") == 1
        assert args.count("--force-webrtc-ip-handling-policy=disable_non_proxied_udp") == 1
        disable_args = [arg for arg in args if arg.startswith("--disable-features=")]
        assert disable_args == ["--disable-features=WebRtcHideLocalIpsWithMdns,CustomFeature"]
        assert len(args) == len(set(args))
    finally:
        await prehardened.close()

    assert "--disable-quic" in PINNING_PROXY_HARDENING_ARGS
    assert "--force-webrtc-ip-handling-policy=disable_non_proxied_udp" in (
        PINNING_PROXY_HARDENING_ARGS
    )
    assert "--disable-features=WebRtcHideLocalIpsWithMdns" in PINNING_PROXY_HARDENING_ARGS
    assert PINNING_PROXY_DISABLED_FEATURES == ("WebRtcHideLocalIpsWithMdns",)


async def test_pinning_proxy_hardening_constants_exported_through_contracts() -> None:
    from hellen_harness.psi.contracts.beta import (
        PINNING_PROXY_DISABLED_FEATURES as CONTRACT_DISABLED,
    )
    from hellen_harness.psi.contracts.beta import (
        PINNING_PROXY_HARDENING_ARGS as CONTRACT_HARDENING,
    )

    assert CONTRACT_HARDENING == PINNING_PROXY_HARDENING_ARGS
    assert CONTRACT_DISABLED == PINNING_PROXY_DISABLED_FEATURES
