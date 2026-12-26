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
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


class McpServerConfig:
    """Явно зарегистрированный stdio MCP server."""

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
    ) -> None:
        raw_id = server_id if server_id is not None else (name if name is not None else id)
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError("MCP server_id must be non-empty")
        if command is None:
            raise ValueError("MCP server command is required")
        argv = shlex.split(command) if isinstance(command, str) else [str(part) for part in command]
        argv.extend(str(part) for part in args)
        if not argv or not argv[0]:
            raise ValueError("MCP server command must be non-empty")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("MCP timeout_s must be positive")
        if env is not None and not isinstance(env, Mapping):
            raise ValueError("MCP env must be an object")
        if allowed is not None and not isinstance(allowed, bool):
            raise ValueError("MCP allowed must be bool or None")
        if not isinstance(trusted, bool):
            raise ValueError("MCP trusted must be bool")
        self.server_id = raw_id
        self.command = tuple(argv)
        self.args = tuple(str(part) for part in args)
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.cwd = Path(cwd) if cwd is not None else None
        self.allowed = allowed
        self.trusted = trusted
        self.timeout_s = float(timeout_s)
        self.protocol_version = protocol_version or MCP_PROTOCOL_VERSION

    @property
    def name(self) -> str:
        return self.server_id

    @property
    def id(self) -> str:
        return self.server_id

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
        )

    def __repr__(self) -> str:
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


class McpToolAdapter:
    """Обнаружение и вызов MCP tools с namespace `mcp.<server>.<tool>`."""

    is_mcp_adapter = True

    def __init__(
        self,
        servers: Iterable[McpServerConfig | Mapping[str, Any]] | McpServerConfig | None = None,
        *,
        allowed_servers: Iterable[str] | None = None,
        allowlist: Iterable[str] | None = None,
        client_factory: Callable[[McpServerConfig], McpStdioClient] | None = None,
        timeout_s: float | None = None,
        protocol_version: str | None = None,
        client: McpStdioClient | None = None,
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
        self._direct_client: McpStdioClient | None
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
        self._client_factory = client_factory or (
            lambda config: McpStdioClient(config, protocol_version=protocol_version)
        )
        self._timeout_s = None if timeout_s is None else float(timeout_s)
        self._protocol_version = protocol_version or MCP_PROTOCOL_VERSION
        self._clients: dict[str, McpStdioClient] = {}
        self._specs: tuple[ToolSpec, ...] = ()
        self._manifest: ToolManifest | None = None
        self._dispatch: dict[str, tuple[McpStdioClient, str, float]] = {}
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
    def clients(self) -> tuple[McpStdioClient, ...]:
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
        clients: dict[str, McpStdioClient] = {}
        raw_tools: list[tuple[McpServerConfig, McpStdioClient, Mapping[str, Any]]] = []
        instructions: dict[str, str | None] = {}
        infos: dict[str, dict[str, Any]] = {}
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
                instructions[config.server_id] = client.instructions
                info = init_result.get("serverInfo")
                infos[config.server_id] = dict(info) if isinstance(info, Mapping) else {}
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
            tool_segments: list[tuple[McpServerConfig, McpStdioClient, Mapping[str, Any], str]] = []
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
            dispatch: dict[str, tuple[McpStdioClient, str, float]] = {}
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
                server_seg = server_base[config.server_id]
                metadata = {
                    "mcp": True,
                    "untrusted": True,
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
            description="MCP stdio tools (untrusted external servers)",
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
