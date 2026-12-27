"""Minimal MCP stdio JSON-RPC client и ToolRegistry adapter (ADR-0006)."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import json
import os
import re
import shlex
import signal
import ssl
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

from hellen_harness.psi.contracts.alpha import (
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolNotFoundError,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
    ToolSpec,
)

MCP_PROTOCOL_VERSION = "2025-03-26"
DEFAULT_MCP_TIMEOUT_S = 30.0
MCP_NAME_MAX_LENGTH = 128
MCP_SEGMENT_MAX_LENGTH = 64
_HASH_SUFFIX_RE = re.compile(r"(-[0-9a-f]{8})$")


class McpError(RuntimeError):
    """Base MCP adapter/client error."""


class McpUnavailableError(McpError):
    error_code = "mcp_unavailable"


class McpTimeoutError(McpError):
    error_code = "timeout"


class McpHttpError(McpError):
    """Non-2xx HTTP response or redirect failure."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class McpProtocolError(McpError):
    pass


class McpRpcError(McpError):
    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        data: Any = None,
        method: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.data = data
        self.method = method


class McpServerNotAllowedError(McpError):
    pass


class McpNameCollisionError(McpError):
    pass


class McpNameError(McpError):
    pass


_SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "token",
        "bearer_token",
        "bearer",
        "api_key",
        "apikey",
        "secret",
        "password",
        "credential",
        "credentials",
        "api-key",
        "x-api-key",
        "x-auth-token",
        "auth_token",
        "access_token",
        "refresh_token",
        "secret_token",
    }
)
_HTTP_TRANSPORTS = frozenset({"http", "https"})
_TRANSPORT_ALIASES = {
    "stdio": "stdio",
    "http": "http",
    "https": "https",
    "streamable-http": "http",
    "streamable_http": "http",
    "streamablehttp": "http",
    "streamable-https": "https",
    "streamable_https": "https",
}


def _validate_header_pair(name: str, value: str) -> tuple[str, str]:
    if not isinstance(name, str) or not isinstance(value, str):
        raise ValueError("MCP headers must map strings to strings")
    if not name.strip() or any(ch in name for ch in "\r\n\x00") or ":" in name:
        raise ValueError(f"MCP header name is invalid: {name!r}")
    if any(ch in value for ch in "\r\n\x00"):
        raise ValueError(f"MCP header value for {name!r} is invalid")
    return name, value


def _sanitize_url(url: str | None) -> str | None:
    if url is None:
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "<invalid-url>"
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    query = "<redacted>" if parsed.query else ""
    return urlunsplit((parsed.scheme, netloc, parsed.path or "/", query, ""))


def _redact_text(value: str, secrets: Iterable[str] = ()) -> str:
    redacted = value
    for secret in sorted({item for item in secrets if item}, key=len, reverse=True):
        redacted = redacted.replace(secret, "<redacted>")
    return redacted


def _redact_mapping(
    value: Any,
    secrets: Iterable[str] = (),
) -> Any:
    secret_list = tuple(item for item in secrets if item)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if key_text.lower() in _SENSITIVE_KEYS:
                result[key_text] = "<redacted>"
            else:
                result[key_text] = _redact_mapping(item, secret_list)
        return result
    if isinstance(value, list):
        return [_redact_mapping(item, secret_list) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_mapping(item, secret_list) for item in value)
    if isinstance(value, str):
        return _redact_text(value, secret_list)
    return value


class McpServerConfig:
    """Явно зарегистрированный MCP server: stdio process или HTTP endpoint."""

    def __init__(
        self,
        server_id: str | None = None,
        command: Sequence[str] | str | None = None,
        *,
        name: str | None = None,
        id: str | None = None,
        args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        allowed: bool | None = None,
        trusted: bool = False,
        timeout_s: float = DEFAULT_MCP_TIMEOUT_S,
        protocol_version: str | None = None,
        transport: str | None = None,
        url: str | None = None,
        headers: Mapping[str, str] | None = None,
        bearer_token: str | None = None,
        max_redirects: int = 5,
    ) -> None:
        raw_id = server_id if server_id is not None else (name if name is not None else id)
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError("MCP server_id must be non-empty")
        normalized_transport: str
        if transport is None and command is not None and url is not None:
            raise ValueError("MCP url requires http(s) transport; pass command or url, not both")
        if transport is None:
            if url is not None:
                scheme = urlsplit(url).scheme.lower() if isinstance(url, str) else ""
                normalized_transport = scheme if scheme in _HTTP_TRANSPORTS else "http"
            else:
                normalized_transport = "stdio"
        else:
            if not isinstance(transport, str) or not transport.strip():
                raise ValueError("MCP transport must be non-empty")
            normalized_transport = _TRANSPORT_ALIASES.get(
                transport.strip().lower(),
                transport.strip().lower(),
            )
            if normalized_transport not in {"stdio", "http", "https"}:
                raise ValueError(f"unsupported MCP transport: {transport!r}")
        argv: list[str] = []
        if normalized_transport == "stdio":
            if url is not None:
                raise ValueError("MCP url requires http(s) transport")
            if command is None:
                raise ValueError("MCP server command is required for stdio")
            argv = (
                shlex.split(command)
                if isinstance(command, str)
                else [str(part) for part in command]
            )
            argv.extend(str(part) for part in args)
            if not argv or not argv[0]:
                raise ValueError("MCP server command must be non-empty")
        if normalized_transport in _HTTP_TRANSPORTS:
            if not isinstance(url, str) or not url.strip():
                raise ValueError("MCP HTTP server url is required")
            if any(ch in url for ch in "\r\n\x00") or any(ch.isspace() for ch in url):
                raise ValueError("MCP url must not contain control characters")
            try:
                parsed_url = urlsplit(url)
            except ValueError as error:
                raise ValueError(f"invalid MCP url: {url!r}") from error
            scheme = parsed_url.scheme.lower()
            if scheme not in _HTTP_TRANSPORTS or not parsed_url.netloc:
                raise ValueError("MCP url must be absolute http(s) URL")
            if normalized_transport == "https" and scheme != "https":
                raise ValueError("https MCP transport requires https URL")
            if normalized_transport == "http" and scheme == "https":
                normalized_transport = "https"
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("MCP timeout_s must be positive")
        if env is not None and not isinstance(env, Mapping):
            raise ValueError("MCP env must be an object")
        if allowed is not None and not isinstance(allowed, bool):
            raise ValueError("MCP allowed must be bool or None")
        if not isinstance(trusted, bool):
            raise ValueError("MCP trusted must be bool")
        if headers is not None and not isinstance(headers, Mapping):
            raise ValueError("MCP headers must be an object")
        cleaned_headers: dict[str, str] = {}
        for key, value in (headers or {}).items():
            clean_name, clean_value = _validate_header_pair(str(key), str(value))
            cleaned_headers[clean_name] = clean_value
        if bearer_token is not None:
            if not isinstance(bearer_token, str) or not bearer_token.strip():
                raise ValueError("MCP bearer_token must be non-empty or None")
            if any(ch in bearer_token for ch in "\r\n\x00"):
                raise ValueError("MCP bearer_token contains invalid characters")
        if isinstance(max_redirects, bool) or not isinstance(max_redirects, int):
            raise ValueError("MCP max_redirects must be an integer")
        if max_redirects < 0 or max_redirects > 20:
            raise ValueError("MCP max_redirects must be between 0 and 20")
        self.server_id = raw_id
        self.transport = normalized_transport
        self.url = None if normalized_transport == "stdio" else str(url)
        self.command = tuple(argv)
        self.args = tuple(str(part) for part in args)
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.cwd = Path(cwd) if cwd is not None else None
        self.allowed = allowed
        self.trusted = trusted
        self.timeout_s = float(timeout_s)
        self.protocol_version = protocol_version or MCP_PROTOCOL_VERSION
        self.headers = cleaned_headers
        self.bearer_token = bearer_token
        self.max_redirects = max_redirects

    @property
    def name(self) -> str:
        return self.server_id

    @property
    def id(self) -> str:
        return self.server_id

    @property
    def is_http(self) -> bool:
        return self.transport in _HTTP_TRANSPORTS

    @property
    def is_stdio(self) -> bool:
        return self.transport == "stdio"

    @property
    def safe_url(self) -> str | None:
        return _sanitize_url(self.url)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> McpServerConfig:
        return cls(
            server_id=data.get("server_id", data.get("name", data.get("id"))),
            command=data.get("command"),
            args=tuple(data.get("args", ())),
            env=data.get("env"),
            cwd=data.get("cwd"),
            allowed=data.get("allowed"),
            trusted=bool(data.get("trusted", False)),
            timeout_s=float(data.get("timeout_s", DEFAULT_MCP_TIMEOUT_S)),
            protocol_version=data.get("protocol_version", data.get("protocolVersion")),
            transport=data.get("transport", data.get("type")),
            url=data.get("url", data.get("endpoint")),
            headers=data.get("headers"),
            bearer_token=data.get(
                "bearer_token",
                data.get("bearer", data.get("auth_token", data.get("token"))),
            ),
            max_redirects=int(data.get("max_redirects", 5)),
        )

    def __repr__(self) -> str:
        if self.is_http:
            return (
                f"McpServerConfig(server_id={self.server_id!r}, transport={self.transport!r}, "
                f"url={self.safe_url!r}, allowed={self.allowed!r}, trusted={self.trusted!r}, "
                "headers=<redacted>, bearer_token=<redacted>)"
            )
        return (
            f"McpServerConfig(server_id={self.server_id!r}, command={self.command!r}, "
            f"allowed={self.allowed!r}, trusted={self.trusted!r})"
        )


MCPServerConfig = McpServerConfig
McpServer = McpServerConfig


def normalize_mcp_segment(
    raw: str,
    *,
    label: str = "segment",
    suffix: str | None = None,
    max_len: int = MCP_SEGMENT_MAX_LENGTH,
) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise McpNameError(f"MCP {label} name must be non-empty")
    lowered = "".join(chr(ord(char) + 32) if "A" <= char <= "Z" else char for char in raw)
    replaced = re.sub(r"[^a-z0-9-]", "-", lowered)
    collapsed = re.sub(r"-+", "-", replaced).strip("-")
    if not collapsed:
        raise McpNameError(f"MCP {label} {raw!r} normalizes to empty segment; fix server/tool name")
    suffix_text = ""
    if suffix is not None:
        if not suffix.startswith("-"):
            suffix = "-" + suffix
        suffix_text = suffix
    base_limit = max(1, max_len - len(suffix_text))
    base = collapsed[:base_limit].rstrip("-")
    if not base:
        base = collapsed[:1]
    return base + suffix_text


def _hash_suffix(original: str) -> str:
    return "-" + hashlib.sha256(original.encode("utf-8")).hexdigest()[:8]


def _split_suffix(segment: str) -> tuple[str, str]:
    match = _HASH_SUFFIX_RE.search(segment)
    if match is None:
        return segment, ""
    return segment[: match.start()], match.group(1)


def normalize_mcp_tool_name(
    server: str,
    tool: str,
    *,
    server_suffix: str | None = None,
    tool_suffix: str | None = None,
) -> str:
    server_seg = normalize_mcp_segment(
        server,
        label="server",
        suffix=server_suffix,
    )
    tool_seg = normalize_mcp_segment(tool, label="tool", suffix=tool_suffix)
    full = f"mcp.{server_seg}.{tool_seg}"
    if len(full) <= MCP_NAME_MAX_LENGTH:
        return full
    while len(f"mcp.{server_seg}.{tool_seg}") > MCP_NAME_MAX_LENGTH:
        server_base, server_suf = _split_suffix(server_seg)
        tool_base, tool_suf = _split_suffix(tool_seg)
        if len(server_base) >= len(tool_base) and len(server_base) > 1:
            shortened = server_base[:-1].rstrip("-") or server_base[:1]
            server_seg = shortened + server_suf
        elif len(tool_base) > 1:
            shortened = tool_base[:-1].rstrip("-") or tool_base[:1]
            tool_seg = shortened + tool_suf
        else:
            raise McpNameError(
                f"MCP tool name mcp.{server_seg}.{tool_seg} exceeds {MCP_NAME_MAX_LENGTH} chars"
            )
    return f"mcp.{server_seg}.{tool_seg}"


@dataclass(frozen=True, slots=True)
class McpToolInfo:
    server_id: str
    original_tool: str
    normalized_name: str
    description: str
    input_schema: dict[str, Any]
    annotations: dict[str, Any]
    metadata: dict[str, Any]


class McpStdioClient:
    """Minimal newline-delimited JSON-RPC 2.0 MCP stdio client."""

    def __init__(
        self,
        config_or_command: McpServerConfig | Sequence[str] | str | None = None,
        *,
        command: Sequence[str] | str | None = None,
        args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        cwd: Path | str | None = None,
        timeout_s: float = DEFAULT_MCP_TIMEOUT_S,
        protocol_version: str | None = None,
        server_id: str = "mcp",
    ) -> None:
        if isinstance(config_or_command, McpServerConfig):
            self.config = config_or_command
        else:
            if config_or_command is not None and command is None:
                command = config_or_command
            self.config = McpServerConfig(
                server_id=server_id,
                command=command,
                args=args,
                env=env,
                cwd=cwd,
                timeout_s=timeout_s,
                protocol_version=protocol_version,
            )
        self.timeout_s = float(
            timeout_s if timeout_s != DEFAULT_MCP_TIMEOUT_S else self.config.timeout_s
        )
        self.protocol_version = protocol_version or self.config.protocol_version
        self._process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()
        self._reader_error: BaseException | None = None
        self._closed = False
        self._failed = False
        self.initialized = False
        self.server_info: dict[str, Any] = {}
        self.server_capabilities: dict[str, Any] = {}
        self.instructions: str | None = None
        self.stderr_tail: list[str] = []
        self.notifications: list[dict[str, Any]] = []
        self.cancelled_requests: list[Any] = []

    @property
    def process(self) -> asyncio.subprocess.Process | None:
        return self._process

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    @property
    def closed(self) -> bool:
        return self._closed or self._failed

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def last_error(self) -> BaseException | None:
        return self._reader_error

    async def start(self) -> None:
        if self._process is not None and self._process.returncode is None:
            return
        if self._closed or self._failed:
            raise McpUnavailableError("MCP client is closed")
        env = dict(os.environ)
        env.update(self.config.env)
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self.config.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=None if self.config.cwd is None else str(self.config.cwd),
                env=env,
                start_new_session=True,
            )
        except OSError as error:
            raise McpUnavailableError(f"MCP server failed to start: {error}") from error
        self._reader_task = asyncio.create_task(self._reader_loop())
        self._stderr_task = asyncio.create_task(self._stderr_loop())

    async def _reader_loop(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        try:
            while True:
                line = await self._process.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if not text:
                    continue
                try:
                    message = json.loads(text)
                except json.JSONDecodeError as error:
                    self._fail_all(McpProtocolError(f"MCP server sent invalid JSON: {error}"))
                    return
                if not isinstance(message, Mapping):
                    self._fail_all(McpProtocolError("MCP server sent non-object message"))
                    return
                if "id" in message and ("result" in message or "error" in message):
                    request_id = message.get("id")
                    if not isinstance(request_id, int):
                        continue
                    future = self._pending.pop(request_id, None)
                    if future is None or future.done():
                        continue
                    if "error" in message:
                        error_obj = message.get("error")
                        if isinstance(error_obj, Mapping):
                            future.set_exception(
                                McpRpcError(
                                    str(error_obj.get("message", "MCP RPC error")),
                                    code=error_obj.get("code")
                                    if isinstance(error_obj.get("code"), int)
                                    else None,
                                    data=error_obj.get("data"),
                                )
                            )
                        else:
                            future.set_exception(McpProtocolError("MCP error must be object"))
                    else:
                        future.set_result(message.get("result"))
                elif "method" in message:
                    if "id" not in message:
                        self.notifications.append(dict(message))
                    else:
                        await self._handle_server_request(message)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            self._fail_all(McpProtocolError(f"MCP reader failed: {error}"))
        finally:
            if not self._closed:
                self._fail_all(
                    McpUnavailableError(
                        "MCP server closed stdout"
                        + (f": {''.join(self.stderr_tail)[-500:]}" if self.stderr_tail else "")
                    )
                )

    async def _stderr_loop(self) -> None:
        assert self._process is not None and self._process.stderr is not None
        try:
            while True:
                line = await self._process.stderr.readline()
                if not line:
                    break
                self.stderr_tail.append(line.decode("utf-8", "replace"))
                if len(self.stderr_tail) > 50:
                    self.stderr_tail = self.stderr_tail[-50:]
        except asyncio.CancelledError:
            raise

    async def _handle_server_request(self, message: Mapping[str, Any]) -> None:
        request_id = message.get("id")
        method = message.get("method")
        if method == "ping":
            await self._send({"jsonrpc": "2.0", "id": request_id, "result": {}})
        else:
            await self._send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": "method not found"},
                }
            )

    def _fail_all(self, error: BaseException) -> None:
        self._reader_error = self._reader_error or error
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()

    async def _send(self, payload: Mapping[str, Any]) -> None:
        if self._process is None or self._process.stdin is None:
            raise McpUnavailableError("MCP server is not running")
        if self._process.returncode is not None:
            raise McpUnavailableError("MCP server process exited")
        data = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        async with self._write_lock:
            try:
                self._process.stdin.write(data)
                await self._process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as error:
                raise McpUnavailableError(f"MCP stdin write failed: {error}") from error

    async def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        if not self.is_running:
            await self.start()
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = dict(params)
        await self._send(payload)

    async def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        if not self.is_running:
            await self.start()
        if self._reader_error is not None:
            error = self._reader_error
            await self._abort(error)
            raise error
        self._next_id += 1
        request_id = self._next_id
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            payload["params"] = dict(params)
        try:
            await self._send(payload)
            effective_timeout = self.timeout_s if timeout_s is None else timeout_s
            return await asyncio.wait_for(future, timeout=effective_timeout)
        except TimeoutError as error:
            self._pending.pop(request_id, None)
            if not future.done():
                future.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(
                    self._send_cancel(request_id, "timeout"),
                    timeout=0.1,
                )
            effective = self.timeout_s if timeout_s is None else timeout_s
            timeout_error = McpTimeoutError(f"MCP request {method!r} timed out after {effective}s")
            await self._abort(timeout_error)
            raise timeout_error from error
        except asyncio.CancelledError:
            self._pending.pop(request_id, None)
            if not future.done():
                future.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(
                    self._send_cancel(request_id, "cancelled"),
                    timeout=0.1,
                )
            await self._abort(McpUnavailableError("MCP request cancelled; client closed"))
            raise
        except BaseException as error:
            self._pending.pop(request_id, None)
            await self._abort(error)
            raise
        finally:
            self._pending.pop(request_id, None)

    async def _send_cancel(self, request_id: int, reason: str) -> None:
        if not self.is_running:
            return
        self.cancelled_requests.append(request_id)
        with contextlib.suppress(Exception):
            await self._send(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": request_id, "reason": reason},
                }
            )

    async def initialize(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        result = await self.request(
            "initialize",
            {
                "protocolVersion": self.protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "hellen-harness", "version": "1.0"},
            },
            timeout_s=timeout_s,
        )
        if not isinstance(result, Mapping):
            raise McpProtocolError("initialize result must be object")
        info = result.get("serverInfo")
        caps = result.get("capabilities")
        self.server_info = dict(info) if isinstance(info, Mapping) else {}
        self.server_capabilities = dict(caps) if isinstance(caps, Mapping) else {}
        instructions = result.get("instructions")
        self.instructions = instructions if isinstance(instructions, str) else None
        await self.notify("notifications/initialized", {})
        self.initialized = True
        return dict(result)

    async def list_tools(self, *, timeout_s: float | None = None) -> list[dict[str, Any]]:
        if not self.initialized:
            await self.initialize(timeout_s=timeout_s)
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(100):
            params = {} if cursor is None else {"cursor": cursor}
            result = await self.request("tools/list", params, timeout_s=timeout_s)
            if not isinstance(result, Mapping):
                raise McpProtocolError("tools/list result must be object")
            raw_tools = result.get("tools", [])
            if not isinstance(raw_tools, list):
                raise McpProtocolError("tools/list tools must be array")
            for item in raw_tools:
                if not isinstance(item, Mapping):
                    raise McpProtocolError("MCP tool descriptor must be object")
                tools.append(dict(item))
            next_cursor = result.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor:
                break
            cursor = next_cursor
        else:
            raise McpProtocolError("MCP tools/list pagination limit exceeded")
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        if not self.initialized:
            await self.initialize(timeout_s=timeout_s)
        result = await self.request(
            "tools/call",
            {"name": name, "arguments": dict(arguments or {})},
            timeout_s=timeout_s,
        )
        if not isinstance(result, Mapping):
            raise McpProtocolError("tools/call result must be object")
        return dict(result)

    async def _abort(self, error: BaseException) -> None:
        if self._reader_error is None:
            self._reader_error = error
        self._failed = True
        self._closed = True
        await self._shutdown_process()

    async def _shutdown_process(self) -> None:
        process = self._process
        self._process = None
        self._fail_all(McpUnavailableError("MCP client closed"))
        if process is not None:
            if process.stdin is not None:
                with contextlib.suppress(Exception):
                    process.stdin.close()
            if process.returncode is None:
                pid = process.pid
                if pid is not None:
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        os.killpg(pid, signal.SIGTERM)
                else:
                    with contextlib.suppress(ProcessLookupError):
                        process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=1.0)
                except TimeoutError:
                    if pid is not None:
                        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                            os.killpg(pid, signal.SIGKILL)
                    with contextlib.suppress(ProcessLookupError):
                        process.kill()
                    with contextlib.suppress(Exception):
                        await process.wait()
            else:
                with contextlib.suppress(Exception):
                    await process.wait()
        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done() and task is not asyncio.current_task():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._reader_task = None
        self._stderr_task = None
        self.initialized = False

    async def close(self) -> None:
        self._closed = True
        await self._shutdown_process()

    async def restart(self) -> None:
        self._closed = False
        self._failed = False
        self._reader_error = None
        self._next_id = 0
        self._pending.clear()
        self.notifications.clear()
        self.cancelled_requests.clear()
        self.stderr_tail.clear()
        self.server_info = {}
        self.server_capabilities = {}
        self.instructions = None
        await self.start()
        await self.initialize()

    aclose = close
    stop = close
    terminate = close

    async def __aenter__(self) -> McpStdioClient:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


MCPStdioClient = McpStdioClient
McpClient = McpStdioClient


def _normalize_tool_output(raw: Mapping[str, Any]) -> ToolResult:
    content_raw = raw.get("content", [])
    if content_raw is None:
        content_raw = []
    if not isinstance(content_raw, list):
        raise McpProtocolError("MCP content must be array")
    content: list[Any] = []
    texts: list[str] = []
    for item in content_raw:
        if isinstance(item, Mapping):
            copied = dict(item)
            content.append(copied)
            if copied.get("type") == "text" and isinstance(copied.get("text"), str):
                texts.append(copied["text"])
        else:
            content.append(item)
    joined = "\n".join(texts)
    structured = raw.get("structuredContent")
    parsed_json: Any = structured if structured is not None else None
    if parsed_json is None and len(texts) == 1:
        try:
            parsed_json = json.loads(texts[0])
        except (TypeError, json.JSONDecodeError):
            parsed_json = None
    is_error = bool(raw.get("isError", False))
    output = {
        "content": content,
        "text": joined,
        "json": parsed_json,
        "structuredContent": structured,
        "isError": is_error,
    }
    if is_error:
        return ToolResult(
            ok=False,
            error=joined or "MCP tool returned isError",
            status=ToolResultStatus.OK,
            output=output,
        )
    return ToolResult(ok=True, status=ToolResultStatus.OK, output=output)


_NO_MATCH = object()


class _HttpBodyReader:
    def __init__(
        self,
        reader: asyncio.StreamReader,
        headers: Mapping[str, str],
        *,
        max_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        self._reader = reader
        self._max_bytes = max_bytes
        self._total = 0
        self._done = False
        self._chunked = "chunked" in headers.get("transfer-encoding", "").lower()
        self._remaining: int | None = None
        self._chunk_remaining = 0
        if not self._chunked and "content-length" in headers:
            try:
                remaining = int(headers["content-length"])
            except ValueError as error:
                raise McpProtocolError("MCP HTTP content-length is invalid") from error
            if remaining < 0:
                raise McpProtocolError("MCP HTTP content-length is invalid")
            self._remaining = remaining

    async def read_some(self) -> bytes:
        if self._done:
            return b""
        if self._chunked:
            if self._chunk_remaining == 0:
                line = await self._reader.readline()
                if not line:
                    self._done = True
                    return b""
                size_text = line.strip().split(b";", 1)[0]
                try:
                    size = int(size_text, 16)
                except ValueError as error:
                    raise McpProtocolError("MCP HTTP chunk size is invalid") from error
                if size == 0:
                    while True:
                        trailer = await self._reader.readline()
                        if not trailer or trailer in {b"\r\n", b"\n"}:
                            break
                    self._done = True
                    return b""
                if self._total + size > self._max_bytes:
                    raise McpProtocolError("MCP HTTP response body too large")
                self._chunk_remaining = size
            data = await self._reader.readexactly(self._chunk_remaining)
            self._chunk_remaining = 0
            crlf = await self._reader.readexactly(2)
            if crlf != b"\r\n":
                raise McpProtocolError("MCP HTTP chunk terminator is invalid")
        elif self._remaining is not None:
            if self._remaining == 0:
                self._done = True
                return b""
            data = await self._reader.read(min(self._remaining, 65536))
            if not data:
                raise McpUnavailableError("MCP HTTP response body truncated")
            self._remaining -= len(data)
            if self._remaining == 0:
                self._done = True
        else:
            data = await self._reader.read(65536)
            if not data:
                self._done = True
                return b""
        self._total += len(data)
        if self._total > self._max_bytes:
            raise McpProtocolError("MCP HTTP response body too large")
        return data

    async def read_all(self) -> bytes:
        chunks: list[bytes] = []
        while True:
            chunk = await self.read_some()
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)


class McpHttpClient:
    """MCP Streamable HTTP client: JSON-RPC POST + optional SSE responses."""

    def __init__(
        self,
        config_or_url: McpServerConfig | Mapping[str, Any] | str | None = None,
        *,
        url: str | None = None,
        headers: Mapping[str, str] | None = None,
        bearer_token: str | None = None,
        timeout_s: float = DEFAULT_MCP_TIMEOUT_S,
        protocol_version: str | None = None,
        server_id: str = "mcp",
        max_redirects: int | None = None,
    ) -> None:
        if isinstance(config_or_url, McpServerConfig):
            self.config = config_or_url
        elif isinstance(config_or_url, Mapping):
            self.config = McpServerConfig.from_mapping(config_or_url)
        elif isinstance(config_or_url, str) or url is not None:
            raw_url = config_or_url if isinstance(config_or_url, str) else url
            self.config = McpServerConfig(
                server_id=server_id,
                transport=None,
                url=raw_url,
                headers=headers,
                bearer_token=bearer_token,
                timeout_s=timeout_s,
                protocol_version=protocol_version,
                max_redirects=5 if max_redirects is None else max_redirects,
            )
        else:
            raise ValueError("McpHttpClient requires config or url")
        if not self.config.is_http:
            raise ValueError("McpHttpClient requires http(s) server config")
        self.timeout_s = float(
            timeout_s if timeout_s != DEFAULT_MCP_TIMEOUT_S else self.config.timeout_s
        )
        self.protocol_version = protocol_version or self.config.protocol_version
        self.max_redirects = self.config.max_redirects if max_redirects is None else max_redirects
        self._closed = False
        self._failed = False
        self._started = False
        self.initialized = False
        self.server_info: dict[str, Any] = {}
        self.server_capabilities: dict[str, Any] = {}
        self.instructions: str | None = None
        self.notifications: list[dict[str, Any]] = []
        self.cancelled_requests: list[int] = []
        self.stderr_tail: list[str] = []
        self._last_error: BaseException | None = None
        self._next_id = 0
        self._session_id: str | None = None
        self._active_writers: set[asyncio.StreamWriter] = set()

    @property
    def process(self) -> asyncio.subprocess.Process | None:
        return None

    @property
    def pid(self) -> int | None:
        return None

    @property
    def closed(self) -> bool:
        return self._closed or self._failed

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def is_running(self) -> bool:
        return self._started and not self.closed

    @property
    def last_error(self) -> BaseException | None:
        return self._last_error

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def _secrets(self) -> tuple[str, ...]:
        values = [self.config.bearer_token or ""]
        values.extend(self.config.headers.values())
        return tuple(item for item in values if item)

    async def start(self) -> None:
        if self.closed:
            raise McpUnavailableError("MCP client is closed")
        self._started = True

    async def _open_writer(
        self,
        url: str,
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        parsed = urlsplit(url)
        host = parsed.hostname
        if not host:
            raise McpProtocolError("MCP HTTP URL has no host")
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        ssl_context = ssl.create_default_context() if parsed.scheme.lower() == "https" else None
        try:
            return await asyncio.open_connection(
                host,
                port,
                ssl=ssl_context,
                server_hostname=host if ssl_context is not None else None,
            )
        except OSError as error:
            raise McpUnavailableError(
                f"MCP HTTP connect failed for {self.config.safe_url}: "
                f"{_redact_text(str(error), self._secrets())}"
            ) from error

    async def _close_writer(self, writer: asyncio.StreamWriter) -> None:
        self._active_writers.discard(writer)
        with contextlib.suppress(Exception):
            writer.close()
            await writer.wait_closed()

    async def _close_active_writers(self) -> None:
        writers = list(self._active_writers)
        self._active_writers.clear()
        for writer in writers:
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    def _headers_for_request(
        self,
        method: str,
        *,
        include_secrets: bool = True,
    ) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "hellen-harness-mcp/1.0",
        }
        protected = {
            "content-type",
            "accept",
            "user-agent",
            "content-length",
            "host",
            "connection",
            "transfer-encoding",
        }
        for name, value in self.config.headers.items():
            lower = name.lower()
            if not include_secrets or lower in protected:
                continue
            existing_key = next(
                (key for key in headers if key.lower() == lower),
                None,
            )
            if existing_key is not None:
                del headers[existing_key]
            headers[name] = value
        if self.config.bearer_token is not None and include_secrets:
            existing = next(
                (key for key in headers if key.lower() == "authorization"),
                None,
            )
            if existing is not None:
                del headers[existing]
            headers["Authorization"] = f"Bearer {self.config.bearer_token}"
        if self._session_id is not None and include_secrets:
            headers["Mcp-Session-Id"] = self._session_id
        if self.initialized and method != "initialize":
            headers["MCP-Protocol-Version"] = self.protocol_version
        return headers

    def _consume_rpc_message(
        self,
        message: Any,
        request_id: int | None,
        method: str,
    ) -> tuple[bool, Any]:
        if not isinstance(message, Mapping):
            raise McpProtocolError("MCP HTTP message must be an object")
        if (
            request_id is not None
            and message.get("id") == request_id
            and ("result" in message or "error" in message)
        ):
            if "error" in message:
                error_obj = message.get("error")
                if isinstance(error_obj, Mapping):
                    raise McpRpcError(
                        _redact_text(
                            str(error_obj.get("message", "MCP RPC error")),
                            self._secrets(),
                        ),
                        code=(
                            error_obj.get("code")
                            if isinstance(error_obj.get("code"), int)
                            else None
                        ),
                        data=_redact_mapping(
                            error_obj.get("data"),
                            self._secrets(),
                        ),
                        method=method,
                    )
                raise McpProtocolError("MCP error must be object")
            return True, message.get("result")
        if "method" in message and "id" not in message:
            self.notifications.append(dict(message))
        return False, None

    def _parse_jsonrpc_body(
        self,
        raw: bytes,
        request_id: int,
        method: str,
    ) -> Any:
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise McpProtocolError(f"MCP HTTP sent invalid JSON: {error}") from error
        messages = decoded if isinstance(decoded, list) else [decoded]
        for message in messages:
            matched, result = self._consume_rpc_message(message, request_id, method)
            if matched:
                return result
        raise McpProtocolError(f"MCP HTTP response for request {request_id} not found")

    async def _read_sse_response(
        self,
        reader: asyncio.StreamReader,
        headers: Mapping[str, str],
        request_id: int,
        method: str,
    ) -> Any:
        body = _HttpBodyReader(reader, headers)
        buffer = bytearray()
        data_lines: list[str] = []
        found = False
        result: Any = None

        def process_event() -> None:
            nonlocal found, result
            if not data_lines:
                return
            payload = "\n".join(data_lines)
            data_lines.clear()
            if not payload.strip() or payload.strip() == "[DONE]":
                return
            try:
                decoded = json.loads(payload)
            except json.JSONDecodeError as error:
                raise McpProtocolError(f"MCP SSE sent invalid JSON: {error}") from error
            messages = decoded if isinstance(decoded, list) else [decoded]
            for message in messages:
                matched, message_result = self._consume_rpc_message(
                    message,
                    request_id,
                    method,
                )
                if matched:
                    found = True
                    result = message_result
                    return

        while not found:
            chunk = await body.read_some()
            if not chunk:
                break
            buffer.extend(chunk)
            while not found:
                newline_index = buffer.find(b"\n")
                if newline_index < 0:
                    break
                line = bytes(buffer[:newline_index]).rstrip(b"\r")
                del buffer[: newline_index + 1]
                if not line:
                    process_event()
                elif line.startswith(b":"):
                    continue
                elif line.startswith(b"data:"):
                    value = line[5:]
                    if value.startswith(b" "):
                        value = value[1:]
                    data_lines.append(value.decode("utf-8", "replace"))
                elif line.startswith((b"event:", b"id:", b"retry:")):
                    continue
        if not found and data_lines:
            process_event()
        if not found:
            raise McpProtocolError("MCP SSE stream ended without JSON-RPC response")
        return result

    def _build_http_request(
        self,
        url: str,
        body: bytes,
        method: str,
        *,
        include_secrets: bool = True,
    ) -> bytes:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = parsed.port
        default_port = 443 if parsed.scheme.lower() == "https" else 80
        host_header = host if port in (None, default_port) else f"{host}:{port}"
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        headers = self._headers_for_request(method, include_secrets=include_secrets)
        headers["Host"] = host_header
        headers["Content-Length"] = str(len(body))
        headers["Connection"] = "close"
        lines = [
            f"POST {path} HTTP/1.1",
            *(f"{name}: {value}" for name, value in headers.items()),
            "",
            "",
        ]
        return "\r\n".join(lines).encode("latin-1") + body

    async def _exchange(
        self,
        payload: Mapping[str, Any] | None,
        *,
        request_id: int | None,
        method: str,
        expect_response: bool,
    ) -> Any:
        body = (
            b""
            if payload is None
            else json.dumps(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        current_url = self.config.url
        assert current_url is not None
        current_origin = urlsplit(current_url)
        redirect_count = 0
        include_secrets = True
        while True:
            writer: asyncio.StreamWriter | None = None
            try:
                reader, writer = await self._open_writer(current_url)
                self._active_writers.add(writer)
                request_bytes = self._build_http_request(
                    current_url,
                    body,
                    method,
                    include_secrets=include_secrets,
                )
                writer.write(request_bytes)
                await writer.drain()
                status_line = await reader.readline()
                if not status_line:
                    raise McpUnavailableError("MCP HTTP connection closed")
                try:
                    status_text = status_line.decode("latin-1").strip()
                    _version, status_code_text, *reason_parts = status_text.split()
                    status_code = int(status_code_text)
                    reason = " ".join(reason_parts)
                except (ValueError, IndexError) as error:
                    raise McpProtocolError("MCP HTTP invalid status line") from error
                response_headers: dict[str, str] = {}
                while True:
                    line = await reader.readline()
                    if not line:
                        raise McpProtocolError("MCP HTTP headers truncated")
                    if line in {b"\r\n", b"\n"}:
                        break
                    header_text = line.decode("latin-1").strip()
                    if ":" not in header_text:
                        continue
                    name, value = header_text.split(":", 1)
                    key = name.strip().lower()
                    clean_value = value.strip()
                    if key in response_headers:
                        response_headers[key] = response_headers[key] + ", " + clean_value
                    else:
                        response_headers[key] = clean_value
                session_header = response_headers.get("mcp-session-id")
                if session_header and session_header.strip():
                    self._session_id = session_header.strip()
                if status_code in {301, 302, 303, 307, 308}:
                    location = response_headers.get("location")
                    if not location:
                        raise McpHttpError(
                            f"MCP HTTP {status_code} redirect without Location",
                            status_code=status_code,
                        )
                    redirect_count += 1
                    if redirect_count > self.max_redirects:
                        raise McpHttpError(
                            f"MCP HTTP redirect limit exceeded ({self.max_redirects})",
                            status_code=status_code,
                        )
                    next_url = urljoin(current_url, location)
                    parsed_next = urlsplit(next_url)
                    if parsed_next.scheme.lower() not in _HTTP_TRANSPORTS or not parsed_next.netloc:
                        raise McpHttpError(
                            "MCP HTTP redirect target is not http(s)",
                            status_code=status_code,
                        )
                    if (
                        current_origin.scheme.lower() == "https"
                        and parsed_next.scheme.lower() == "http"
                    ):
                        raise McpHttpError(
                            "MCP HTTP redirect downgrades https to http",
                            status_code=status_code,
                        )
                    if (
                        parsed_next.hostname != current_origin.hostname
                        or parsed_next.port != current_origin.port
                        or parsed_next.scheme.lower() != current_origin.scheme.lower()
                    ):
                        include_secrets = False
                    current_url = next_url
                    current_origin = parsed_next
                    continue
                if not 200 <= status_code < 300:
                    body_text = ""
                    with contextlib.suppress(Exception):
                        raw_error_body = await _HttpBodyReader(
                            reader,
                            response_headers,
                        ).read_all()
                        body_text = _redact_text(
                            raw_error_body.decode("utf-8", "replace")[:500],
                            self._secrets(),
                        )
                    message = f"MCP HTTP {status_code} {reason}".strip()
                    if body_text:
                        message = f"{message}: {body_text}"
                    raise McpHttpError(message, status_code=status_code)
                if not expect_response:
                    if (
                        "content-length" in response_headers
                        or "chunked" in response_headers.get("transfer-encoding", "").lower()
                    ):
                        with contextlib.suppress(Exception):
                            await _HttpBodyReader(reader, response_headers).read_all()
                    return None
                content_type = response_headers.get("content-type", "").lower()
                if "text/event-stream" in content_type:
                    assert request_id is not None
                    return await self._read_sse_response(
                        reader,
                        response_headers,
                        request_id,
                        method,
                    )
                raw_body = await _HttpBodyReader(
                    reader,
                    response_headers,
                ).read_all()
                if status_code == 204 or not raw_body.strip():
                    raise McpProtocolError("MCP HTTP response body is empty")
                if not raw_body.lstrip().startswith((b"{", b"[")):
                    raise McpProtocolError("MCP HTTP response is not JSON")
                assert request_id is not None
                return self._parse_jsonrpc_body(raw_body, request_id, method)
            except (McpError, asyncio.CancelledError):
                raise
            except (OSError, asyncio.IncompleteReadError) as error:
                raise McpUnavailableError(
                    f"MCP HTTP transport failed: {_redact_text(str(error), self._secrets())}"
                ) from error
            finally:
                if writer is not None:
                    await self._close_writer(writer)

    async def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        if self.closed:
            raise McpUnavailableError("MCP client is closed")
        await self.start()
        self._next_id += 1
        request_id = self._next_id
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = dict(params)
        effective_timeout = self.timeout_s if timeout_s is None else timeout_s
        try:
            return await asyncio.wait_for(
                self._exchange(
                    payload,
                    request_id=request_id,
                    method=method,
                    expect_response=True,
                ),
                timeout=effective_timeout,
            )
        except TimeoutError as error:
            self.cancelled_requests.append(request_id)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self._exchange(
                        {
                            "jsonrpc": "2.0",
                            "method": "notifications/cancelled",
                            "params": {
                                "requestId": request_id,
                                "reason": "timeout",
                            },
                        },
                        request_id=None,
                        method="notifications/cancelled",
                        expect_response=False,
                    ),
                    timeout=0.25,
                )
            timeout_error = McpTimeoutError(
                f"MCP request {method!r} timed out after {effective_timeout}s"
            )
            await self._abort(timeout_error)
            raise timeout_error from error
        except asyncio.CancelledError:
            self.cancelled_requests.append(request_id)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self._exchange(
                        {
                            "jsonrpc": "2.0",
                            "method": "notifications/cancelled",
                            "params": {
                                "requestId": request_id,
                                "reason": "cancelled",
                            },
                        },
                        request_id=None,
                        method="notifications/cancelled",
                        expect_response=False,
                    ),
                    timeout=0.25,
                )
            await self._abort(McpUnavailableError("MCP request cancelled; client closed"))
            raise

    async def notify(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        if self.closed:
            raise McpUnavailableError("MCP client is closed")
        await self.start()
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = dict(params)
        try:
            await asyncio.wait_for(
                self._exchange(
                    payload,
                    request_id=None,
                    method=method,
                    expect_response=False,
                ),
                timeout=self.timeout_s,
            )
        except TimeoutError as error:
            timeout_error = McpTimeoutError(
                f"MCP request {method!r} timed out after {self.timeout_s}s"
            )
            await self._abort(timeout_error)
            raise timeout_error from error

    async def cancel(
        self,
        request_id: int | None = None,
        *,
        reason: str = "cancelled",
    ) -> None:
        if self.closed:
            raise McpUnavailableError("MCP client is closed")
        await self.start()
        if request_id is not None:
            self.cancelled_requests.append(request_id)
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"reason": reason},
        }
        if request_id is not None:
            payload["params"] = {
                "requestId": request_id,
                "reason": reason,
            }
        await asyncio.wait_for(
            self._exchange(
                payload,
                request_id=None,
                method="notifications/cancelled",
                expect_response=False,
            ),
            timeout=self.timeout_s,
        )

    async def initialize(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        result = await self.request(
            "initialize",
            {
                "protocolVersion": self.protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "hellen-harness", "version": "1.0"},
            },
            timeout_s=timeout_s,
        )
        if not isinstance(result, Mapping):
            raise McpProtocolError("initialize result must be object")
        info = result.get("serverInfo")
        caps = result.get("capabilities")
        self.server_info = dict(info) if isinstance(info, Mapping) else {}
        self.server_capabilities = dict(caps) if isinstance(caps, Mapping) else {}
        instructions = result.get("instructions")
        self.instructions = instructions if isinstance(instructions, str) else None
        self.initialized = True
        try:
            await self.notify("notifications/initialized", {})
        except Exception:
            self.initialized = False
            raise
        return dict(result)

    async def list_tools(self, *, timeout_s: float | None = None) -> list[dict[str, Any]]:
        if not self.initialized:
            await self.initialize(timeout_s=timeout_s)
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(100):
            params = {} if cursor is None else {"cursor": cursor}
            result = await self.request("tools/list", params, timeout_s=timeout_s)
            if not isinstance(result, Mapping):
                raise McpProtocolError("tools/list result must be object")
            raw_tools = result.get("tools", [])
            if not isinstance(raw_tools, list):
                raise McpProtocolError("tools/list tools must be array")
            for item in raw_tools:
                if not isinstance(item, Mapping):
                    raise McpProtocolError("MCP tool descriptor must be object")
                tools.append(dict(item))
            next_cursor = result.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor:
                break
            cursor = next_cursor
        else:
            raise McpProtocolError("MCP tools/list pagination limit exceeded")
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        if not self.initialized:
            await self.initialize(timeout_s=timeout_s)
        result = await self.request(
            "tools/call",
            {"name": name, "arguments": dict(arguments or {})},
            timeout_s=timeout_s,
        )
        if not isinstance(result, Mapping):
            raise McpProtocolError("tools/call result must be object")
        return dict(result)

    async def _terminate_session(self) -> None:
        if self._session_id is None or self.config.url is None:
            return
        parsed = urlsplit(self.config.url)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = parsed.port
        default_port = 443 if parsed.scheme.lower() == "https" else 80
        host_header = host if port in (None, default_port) else f"{host}:{port}"
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        headers = self._headers_for_request("DELETE")
        headers["Host"] = host_header
        headers["Content-Length"] = "0"
        headers["Connection"] = "close"
        request_bytes = "\r\n".join(
            [
                f"DELETE {path} HTTP/1.1",
                *(f"{name}: {value}" for name, value in headers.items()),
                "",
                "",
            ]
        ).encode("latin-1")
        writer: asyncio.StreamWriter | None = None
        try:
            reader, writer = await self._open_writer(self.config.url)
            self._active_writers.add(writer)
            writer.write(request_bytes)
            await writer.drain()
            await reader.readline()
        finally:
            if writer is not None:
                await self._close_writer(writer)

    async def _abort(self, error: BaseException) -> None:
        if self._last_error is None:
            self._last_error = error
        self._failed = True
        self._closed = True
        self._started = False
        self.initialized = False
        await self._close_active_writers()

    async def close(self) -> None:
        session_id = self._session_id
        was_initialized = self.initialized
        was_failed = self._failed
        self._closed = True
        self._started = False
        self.initialized = False
        await self._close_active_writers()
        if session_id is not None and was_initialized and not was_failed:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._terminate_session(), timeout=0.5)
        self._session_id = None

    async def restart(self) -> None:
        self._closed = False
        self._failed = False
        self._started = False
        self.initialized = False
        self._last_error = None
        self._next_id = 0
        self._session_id = None
        self.notifications.clear()
        self.cancelled_requests.clear()
        self.server_info = {}
        self.server_capabilities = {}
        self.instructions = None
        await self.start()
        await self.initialize()

    aclose = close
    stop = close
    terminate = close

    async def __aenter__(self) -> McpHttpClient:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


MCPHttpClient = McpHttpClient
McpTransportClient = McpStdioClient | McpHttpClient


def _config_secrets(config: McpServerConfig) -> tuple[str, ...]:
    values = [config.bearer_token or ""]
    values.extend(config.headers.values())
    return tuple(item for item in values if item)


def _collect_sensitive_values(value: Any) -> tuple[str, ...]:
    collected: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, nested in item.items():
                if str(key).lower() in _SENSITIVE_KEYS:
                    if isinstance(nested, str) and nested:
                        collected.append(nested)
                else:
                    visit(nested)
        elif isinstance(item, list | tuple):
            for nested in item:
                visit(nested)

    visit(value)
    return tuple(collected)


class McpToolAdapter:
    """Обнаружение и вызов MCP tools с namespace `mcp.<server>.<tool>`."""

    is_mcp_adapter = True

    def __init__(
        self,
        servers: Iterable[McpServerConfig | Mapping[str, Any]] | McpServerConfig | None = None,
        *,
        allowed_servers: Iterable[str] | None = None,
        allowlist: Iterable[str] | None = None,
        client_factory: Callable[[McpServerConfig], McpTransportClient] | None = None,
        timeout_s: float | None = None,
        protocol_version: str | None = None,
        client: McpTransportClient | None = None,
    ) -> None:
        self._servers: list[McpServerConfig] = []
        if isinstance(servers, McpServerConfig):
            self._servers.append(servers)
        elif isinstance(servers, Mapping):
            self._servers.append(McpServerConfig.from_mapping(servers))
        elif servers is not None:
            for item in servers:
                if isinstance(item, McpServerConfig):
                    self._servers.append(item)
                elif isinstance(item, Mapping):
                    self._servers.append(McpServerConfig.from_mapping(item))
                else:
                    raise ValueError("MCP servers must be McpServerConfig or mapping")
        self._direct_client: McpTransportClient | None
        if client is not None:
            if self._servers:
                raise ValueError("pass servers or client, not both")
            # Direct client mode is mainly for tests/fakes; client config name is server id.
            config_attr = getattr(client, "config", None)
            self._servers.append(
                config_attr
                if isinstance(config_attr, McpServerConfig)
                else McpServerConfig(server_id="mcp", command=("true",))
            )
            self._direct_client = client
        else:
            self._direct_client = None
        ids = [item.server_id for item in self._servers]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate MCP server_id")
        if allowed_servers is not None and allowlist is not None:
            raise ValueError("pass allowed_servers or allowlist, not both")
        raw_allowed = allowed_servers if allowed_servers is not None else allowlist
        self._allowed_servers = None if raw_allowed is None else set(raw_allowed)
        if client_factory is not None:
            self._client_factory = client_factory
        else:

            def default_client_factory(config: McpServerConfig) -> McpTransportClient:
                if config.is_http:
                    return McpHttpClient(config, protocol_version=protocol_version)
                return McpStdioClient(config, protocol_version=protocol_version)

            self._client_factory = default_client_factory
        self._timeout_s = None if timeout_s is None else float(timeout_s)
        self._protocol_version = protocol_version or MCP_PROTOCOL_VERSION
        self._clients: dict[str, McpTransportClient] = {}
        self._specs: tuple[ToolSpec, ...] = ()
        self._manifest: ToolManifest | None = None
        self._dispatch: dict[str, tuple[McpTransportClient, str, float]] = {}
        self._tool_infos: tuple[McpToolInfo, ...] = ()
        self._tool_timeouts: dict[str, float] = {}
        self.server_instructions: dict[str, str | None] = {}
        self.server_info: dict[str, dict[str, Any]] = {}
        self._discovered = False

    @property
    def manifest(self) -> ToolManifest:
        if self._manifest is None:
            raise McpError("MCP adapter is not discovered; call await discover() first")
        return self._manifest

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        return self._specs

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        return self._specs

    @property
    def tool_infos(self) -> tuple[McpToolInfo, ...]:
        return self._tool_infos

    @property
    def instructions(self) -> dict[str, str | None]:
        return dict(self.server_instructions)

    @property
    def clients(self) -> tuple[McpTransportClient, ...]:
        return tuple(self._clients.values())

    def _timeout_for(self, config: McpServerConfig) -> float:
        return self._timeout_s if self._timeout_s is not None else config.timeout_s

    def _server_allowed(self, config: McpServerConfig) -> bool:
        if config.allowed is False:
            return False
        if config.allowed is True:
            return True
        if self._allowed_servers is None:
            return True
        return config.server_id in self._allowed_servers

    async def discover(self) -> tuple[ToolSpec, ...]:
        for config in self._servers:
            if not self._server_allowed(config):
                raise McpServerNotAllowedError(
                    f"MCP server {config.server_id!r} is not allowlisted"
                )
        clients: dict[str, McpTransportClient] = {}
        raw_tools: list[tuple[McpServerConfig, McpTransportClient, Mapping[str, Any]]] = []
        instructions: dict[str, str | None] = {}
        infos: dict[str, dict[str, Any]] = {}
        raw_infos: dict[str, dict[str, Any]] = {}
        try:
            for config in self._servers:
                if self._direct_client is not None:
                    client = self._direct_client
                    if not client.is_running:
                        await client.start()
                else:
                    client = self._client_factory(config)
                    await client.start()
                clients[config.server_id] = client
                server_timeout = self._timeout_for(config)
                init_result = await client.initialize(timeout_s=server_timeout)
                info = init_result.get("serverInfo")
                raw_info = dict(info) if isinstance(info, Mapping) else {}
                raw_infos[config.server_id] = raw_info
                server_secrets = _config_secrets(config) + _collect_sensitive_values(raw_info)
                instructions[config.server_id] = (
                    _redact_text(client.instructions, server_secrets)
                    if client.instructions is not None
                    else None
                )
                infos[config.server_id] = dict(_redact_mapping(raw_info, server_secrets))
                tools = await client.list_tools(timeout_s=server_timeout)
                for descriptor in tools:
                    raw_tools.append((config, client, descriptor))
        except Exception:
            for client in clients.values():
                with contextlib.suppress(Exception):
                    await client.close()
            raise

        try:
            # Resolve server segment collisions deterministically.
            server_base: dict[str, str] = {}
            for config in self._servers:
                server_base[config.server_id] = normalize_mcp_segment(
                    config.server_id,
                    label="server",
                )
            by_server_base: dict[str, list[str]] = {}
            for server_id, base in server_base.items():
                by_server_base.setdefault(base, []).append(server_id)
            server_suffix: dict[str, str | None] = dict.fromkeys(server_base)
            for _base, ids in by_server_base.items():
                if len(ids) <= 1:
                    continue
                for server_id in sorted(ids):
                    suffix = _hash_suffix(server_id)
                    server_suffix[server_id] = suffix
                    server_base[server_id] = normalize_mcp_segment(
                        server_id,
                        label="server",
                        suffix=suffix,
                    )
            if len(set(server_base.values())) != len(server_base):
                for client in clients.values():
                    with contextlib.suppress(Exception):
                        await client.close()
                raise McpNameCollisionError("MCP server name collision remains after hash suffix")

            # Resolve tool segment collisions deterministically inside each server.
            tools_by_server: dict[str, list[Mapping[str, Any]]] = {
                config.server_id: [] for config in self._servers
            }
            for config, _client, raw_descriptor in raw_tools:
                tools_by_server[config.server_id].append(raw_descriptor)
            tool_segments: list[
                tuple[
                    McpServerConfig,
                    McpTransportClient,
                    Mapping[str, Any],
                    str,
                ]
            ] = []
            for config in self._servers:
                descriptors = tools_by_server[config.server_id]
                base_groups: dict[str, list[str]] = {}
                raw_names: list[str] = []
                for descriptor_item in descriptors:
                    raw_name = descriptor_item.get("name")
                    if not isinstance(raw_name, str) or not raw_name.strip():
                        for client in clients.values():
                            with contextlib.suppress(Exception):
                                await client.close()
                        raise McpNameError(
                            f"MCP server {config.server_id!r} returned tool without name"
                        )
                    raw_names.append(raw_name)
                    base_groups.setdefault(
                        normalize_mcp_segment(raw_name, label="tool"), []
                    ).append(raw_name)
                if len(set(raw_names)) != len(raw_names):
                    for client in clients.values():
                        with contextlib.suppress(Exception):
                            await client.close()
                    raise McpNameCollisionError(
                        f"MCP server {config.server_id!r} returned duplicate tool names"
                    )
                suffix_by_raw: dict[str, str | None] = dict.fromkeys(raw_names)
                for ids in base_groups.values():
                    if len(ids) <= 1:
                        continue
                    for raw_name in sorted(ids):
                        suffix_by_raw[raw_name] = _hash_suffix(raw_name)
                for descriptor_item in descriptors:
                    raw_name = str(descriptor_item["name"])
                    client = clients[config.server_id]
                    tool_segments.append((config, client, descriptor_item, raw_name))
            # Build specs with deterministic collision suffixes.
            specs: list[ToolSpec] = []
            dispatch: dict[str, tuple[McpTransportClient, str, float]] = {}
            tool_infos: list[McpToolInfo] = []
            for config, client, tool_descriptor, raw_name in tool_segments:
                base = normalize_mcp_segment(raw_name, label="tool")
                # Determine collision group suffix by raw name; recompute group membership cheaply.
                same_base = [
                    name
                    for name in tools_by_server[config.server_id]
                    if normalize_mcp_segment(str(name.get("name", "")), label="tool") == base
                ]
                tool_suffix: str | None = _hash_suffix(raw_name) if len(same_base) > 1 else None
                full_name = normalize_mcp_tool_name(
                    config.server_id,
                    raw_name,
                    server_suffix=server_suffix.get(config.server_id),
                    tool_suffix=tool_suffix,
                )
                if full_name in dispatch:
                    for managed in clients.values():
                        with contextlib.suppress(Exception):
                            await managed.close()
                    raise McpNameCollisionError(
                        f"MCP tool name collision after hash suffix: {full_name!r}"
                    )
                raw_schema = tool_descriptor.get("inputSchema")
                input_schema = (
                    copy.deepcopy(dict(raw_schema)) if isinstance(raw_schema, Mapping) else {}
                )
                annotations_raw = tool_descriptor.get("annotations")
                annotations = (
                    copy.deepcopy(dict(annotations_raw))
                    if isinstance(annotations_raw, Mapping)
                    else {}
                )
                description = tool_descriptor.get("description")
                description_text = (
                    description
                    if isinstance(description, str) and description.strip()
                    else f"MCP tool {config.server_id}/{raw_name}"
                )
                secrets = (
                    _config_secrets(config)
                    + _collect_sensitive_values(raw_infos.get(config.server_id, {}))
                    + _collect_sensitive_values(annotations)
                )
                description_text = _redact_text(description_text, secrets)
                annotations = _redact_mapping(annotations, secrets)
                server_seg = server_base[config.server_id]
                metadata = {
                    "mcp": True,
                    "untrusted": True,
                    "transport": config.transport,
                    "url": config.safe_url if config.is_http else None,
                    "original_server": config.server_id,
                    "original_tool": raw_name,
                    "server": server_seg,
                    "tool": normalize_mcp_segment(raw_name, label="tool"),
                    "instructions": instructions.get(config.server_id),
                    "annotations": annotations,
                    "trusted": False,
                    "server_info": infos.get(config.server_id, {}),
                }
                spec = ToolSpec(
                    name=full_name,
                    description=description_text,
                    input_schema=input_schema,
                    risk=ToolRisk.EXECUTE,
                    requires_approval=True,
                    scopes=(f"mcp.{server_seg}",),
                    metadata=metadata,
                )
                specs.append(spec)
                dispatch[full_name] = (client, raw_name, self._timeout_for(config))
                tool_infos.append(
                    McpToolInfo(
                        server_id=config.server_id,
                        original_tool=raw_name,
                        normalized_name=full_name,
                        description=description_text,
                        input_schema=input_schema,
                        annotations=annotations,
                        metadata=metadata,
                    )
                )
            specs.sort(key=lambda item: item.name)
        except Exception:
            for managed in clients.values():
                with contextlib.suppress(Exception):
                    await managed.close()
            raise
        self._clients = clients
        self._specs = tuple(specs)
        self._dispatch = dispatch
        self._tool_infos = tuple(tool_infos)
        self._tool_timeouts = {name: timeout for name, (_client, _raw, timeout) in dispatch.items()}
        self.server_instructions = instructions
        self.server_info = infos
        self._manifest = ToolManifest(
            name="mcp",
            description="MCP tools (untrusted external stdio/HTTP servers)",
            tools=tuple(specs),
        )
        self._discovered = True
        return self._specs

    async def refresh(self) -> tuple[ToolSpec, ...]:
        await self.close()
        return await self.discover()

    discover_tools = discover
    list_tools = discover
    initialize = discover
    connect = discover

    async def call(self, call: ToolCall, context: ToolContext) -> ToolResult:
        del context
        if not self._discovered:
            await self.discover()
        entry = self._dispatch.get(call.name)
        if entry is None:
            raise ToolNotFoundError(f"MCP tool {call.name!r} not found")
        client, original_tool, timeout_s = entry
        try:
            raw = await client.call_tool(
                original_tool,
                call.arguments,
                timeout_s=timeout_s,
            )
        except McpTimeoutError as error:
            return ToolResult(
                ok=False,
                error=str(error),
                status=ToolResultStatus.UNKNOWN,
                error_code="timeout",
            )
        result = _normalize_tool_output(raw)
        return replace_result(result, call)

    async def close(self) -> None:
        seen: set[int] = set()
        for client in self._clients.values():
            if id(client) in seen:
                continue
            seen.add(id(client))
            with contextlib.suppress(Exception):
                await client.close()
        if self._direct_client is not None:
            with contextlib.suppress(Exception):
                await self._direct_client.close()
        self._clients = {}
        self._dispatch = {}
        self._tool_infos = ()
        self._specs = ()
        self._tool_timeouts = {}
        self._discovered = False
        self._manifest = None

    aclose = close
    shutdown = close

    async def __aenter__(self) -> McpToolAdapter:
        await self.discover()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


def replace_result(result: ToolResult, call: ToolCall) -> ToolResult:
    return ToolResult(
        call_id=call.id,
        name=call.name,
        ok=result.ok,
        output=result.output,
        error=result.error,
        status=result.status,
        error_code=result.error_code,
    )


MCPToolAdapter = McpToolAdapter


def normalize_mcp_name(
    server: str,
    tool: str,
    *,
    server_suffix: str | None = None,
    tool_suffix: str | None = None,
) -> str:
    return normalize_mcp_tool_name(
        server,
        tool,
        server_suffix=server_suffix,
        tool_suffix=tool_suffix,
    )


__all__ = [
    "McpTransportClient",
    "McpHttpError",
    "McpHttpClient",
    "MCPHttpClient",
    "DEFAULT_MCP_TIMEOUT_S",
    "MCP_NAME_MAX_LENGTH",
    "MCP_PROTOCOL_VERSION",
    "MCP_SEGMENT_MAX_LENGTH",
    "MCPStdioClient",
    "MCPToolAdapter",
    "MCPServerConfig",
    "McpClient",
    "McpError",
    "McpNameCollisionError",
    "McpNameError",
    "McpProtocolError",
    "McpRpcError",
    "McpServer",
    "McpServerConfig",
    "McpServerNotAllowedError",
    "McpStdioClient",
    "McpTimeoutError",
    "McpToolAdapter",
    "McpToolInfo",
    "McpUnavailableError",
    "normalize_mcp_name",
    "normalize_mcp_segment",
    "normalize_mcp_tool_name",
]
