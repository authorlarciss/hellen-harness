"""HTTP-сервер рантайма: JSON API для AgentPanel."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from hellen_harness.gamma.public.http_api import (
    API_HEADER,
    API_VERSION,
    AgentApi,
    accepts_api,
)
from hellen_harness.psi.contracts.delta import IAgentRuntime

logger = logging.getLogger(__name__)

#: Максимальный размер тела сообщения.
MAX_BODY = 1 << 20


def _loopback(host: str) -> bool:
    if host in {"localhost", "::1"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def make_handler(
    runtime: IAgentRuntime,
    *,
    token: str | None = None,
    rate_limit: int | None = 60,
) -> type[BaseHTTPRequestHandler]:
    api = AgentApi(runtime)
    hits: dict[str, list[float]] = {}
    hits_lock = threading.Lock()
    window = 60.0

    class Handler(BaseHTTPRequestHandler):
        def _authorized(self, path: str) -> bool:
            if path == "/api/v1/agent/health":
                return True
            if token is None:
                return True
            header = self.headers.get("Authorization", "")
            scheme, _, value = header.partition(" ")
            return scheme.lower() == "bearer" and hmac.compare_digest(value, token)

        def _rate_ok(self) -> bool:
            if rate_limit is None or rate_limit < 1:
                return True
            key = self.client_address[0]
            now = time.monotonic()
            with hits_lock:
                recent = [stamp for stamp in hits.get(key, []) if now - stamp < window]
                if len(recent) >= rate_limit:
                    hits[key] = recent
                    return False
                recent.append(now)
                hits[key] = recent
            return True

        def do_GET(self) -> None:  # noqa: N802 - имя диктует http.server
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

        def do_PUT(self) -> None:  # noqa: N802
            self._method_not_allowed()

        def do_PATCH(self) -> None:  # noqa: N802
            self._method_not_allowed()

        def do_DELETE(self) -> None:  # noqa: N802
            self._method_not_allowed()

        def _method_not_allowed(self) -> None:
            self._send(405, {"error": {"code": "method_not_allowed", "message": "read/send only"}})

        def _dispatch(self, method: str) -> None:
            parsed = urlsplit(self.path)
            if not accepts_api(self.headers.get(API_HEADER)):
                self._send(
                    400,
                    {
                        "error": {
                            "code": "api_version",
                            "message": f"required header {API_HEADER}: {API_VERSION}",
                        }
                    },
                )
                return
            if not self._authorized(parsed.path):
                self._send(
                    401,
                    {"error": {"code": "unauthorized", "message": "bearer token required"}},
                )
                return
            if not self._rate_ok():
                self._send(
                    429,
                    {"error": {"code": "rate_limited", "message": "too many requests"}},
                )
                return
            body = self._body() if method == "POST" else None
            if body is None and method == "POST":
                self._send(400, {"error": {"code": "bad_request", "message": "json body required"}})
                return
            if method == "POST" and parsed.path.endswith("/messages/stream"):
                self._stream(parsed.path, body)
                return
            response = asyncio.run(api.handle(method, parsed.path, parsed.query, body))
            self._send(response.status, response.body)

        def _stream(self, path: str, body: dict[str, Any] | None) -> None:
            prefix = "/api/v1/agent/sessions/"
            rest = path[len(prefix) :] if path.startswith(prefix) else ""
            session_id, _, tail = rest.partition("/")
            if not session_id or tail != "messages/stream":
                self._send(404, {"error": {"code": "not_found", "message": "bad stream path"}})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header(API_HEADER, API_VERSION)
            self.end_headers()

            async def run() -> None:
                async for event in api.stream(session_id, body):
                    payload = json.dumps(event, ensure_ascii=False)
                    self.wfile.write(f"data: {payload}\n\n".encode())
                    self.wfile.flush()

            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                asyncio.run(run())
            self.close_connection = True

        def _body(self) -> dict[str, Any] | None:
            length = self.headers.get("Content-Length")
            if length is None:
                return None
            try:
                size = int(length)
            except ValueError:
                return None
            if size < 0 or size > MAX_BODY:
                return None
            payload = self.rfile.read(size)
            try:
                value = json.loads(payload)
            except json.JSONDecodeError:
                return None
            return value if isinstance(value, dict) else None

        def _send(self, status: int, body: dict[str, Any]) -> None:
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header(API_HEADER, API_VERSION)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            logger.info("%s - %s", self.address_string(), format % args)

    return Handler


def serve(
    runtime: IAgentRuntime,
    host: str = "127.0.0.1",
    port: int = 8767,
    *,
    token: str | None = None,
    rate_limit: int | None = 60,
) -> ThreadingHTTPServer:
    """Создать HTTP-сервер; запуск — на вызывающем.

    Без токена сервер можно слушать только на loopback: иначе это открытый
    API рантайма с чатом и approvals.
    """
    if token is None and not _loopback(host):
        raise ValueError("non-loopback host requires a bearer token")
    server = ThreadingHTTPServer(
        (host, port), make_handler(runtime, token=token, rate_limit=rate_limit)
    )
    server.daemon_threads = True
    return server


__all__ = ["MAX_BODY", "make_handler", "serve"]
