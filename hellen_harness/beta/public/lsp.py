"""Read-only stdio LSP client and `lsp.query` tool (ADR-0006)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import shlex
import signal
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from hellen_harness.psi.contracts.alpha import (
    ToolCall,
    ToolContext,
    ToolManifest,
    ToolResult,
    ToolResultStatus,
    ToolRisk,
)

LSP_PROTOCOL_VERSION = "3.17"
DEFAULT_LSP_TIMEOUT_S = 30.0
DEFAULT_LSP_MAX_MESSAGE_BYTES = 8 * 1024 * 1024


class LspError(RuntimeError):
    """Base LSP error."""

    error_code = "lsp_error"


class LspUnavailableError(LspError):
    error_code = "unavailable"


class LspTimeoutError(LspError):
    error_code = "timeout"


class LspProtocolError(LspError):
    error_code = "lsp_error"


class LspRpcError(LspError):
    error_code = "lsp_error"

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


def _positive_timeout(value: object, what: str = "timeout_s") -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"LSP {what} must be a positive finite number")
    return float(value)


class LspServerConfig:
    """Explicitly configured stdio language server."""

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
        root: Path | str | None = None,
        timeout_s: float = DEFAULT_LSP_TIMEOUT_S,
        language_id: str | None = None,
        initialization_options: Mapping[str, Any] | None = None,
        max_message_bytes: int = DEFAULT_LSP_MAX_MESSAGE_BYTES,
    ) -> None:
        raw_id = server_id if server_id is not None else (name if name is not None else id)
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError("LSP server_id must be non-empty")
        if command is None:
            raise ValueError("LSP server command is required")
        argv = shlex.split(command) if isinstance(command, str) else [str(part) for part in command]
        argv.extend(str(part) for part in args)
        if not argv or not argv[0]:
            raise ValueError("LSP server command must be non-empty")
        if env is not None and not isinstance(env, Mapping):
            raise ValueError("LSP env must be an object")
        if language_id is not None and (
            not isinstance(language_id, str) or not language_id.strip()
        ):
            raise ValueError("LSP language_id must be non-empty or None")
        if initialization_options is not None and not isinstance(
            initialization_options,
            Mapping,
        ):
            raise ValueError("LSP initialization_options must be an object")
        if (
            isinstance(max_message_bytes, bool)
            or not isinstance(max_message_bytes, int)
            or max_message_bytes < 1
        ):
            raise ValueError("LSP max_message_bytes must be a positive integer")
        self.server_id = raw_id
        self.command = tuple(argv)
        self.args = tuple(str(part) for part in args)
        self.env = {str(key): str(value) for key, value in (env or {}).items()}
        self.cwd = Path(cwd) if cwd is not None else None
        self.root = Path(root) if root is not None else None
        self.timeout_s = _positive_timeout(timeout_s)
        self.language_id = language_id
        self.initialization_options = (
            dict(initialization_options) if initialization_options is not None else None
        )
        self.max_message_bytes = max_message_bytes

    @property
    def name(self) -> str:
        return self.server_id

    @property
    def id(self) -> str:
        return self.server_id

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> LspServerConfig:
        return cls(
            server_id=data.get("server_id", data.get("name", data.get("id"))),
            command=data.get("command"),
            args=tuple(data.get("args", ())),
            env=data.get("env"),
            cwd=data.get("cwd"),
            root=data.get("root"),
            timeout_s=float(data.get("timeout_s", DEFAULT_LSP_TIMEOUT_S)),
            language_id=data.get("language_id", data.get("languageId")),
            initialization_options=data.get(
                "initialization_options",
                data.get("initializationOptions"),
            ),
        )

    def __repr__(self) -> str:
        return (
            f"LspServerConfig(server_id={self.server_id!r}, "
            f"command={self.command!r}, root={self.root!r}, "
            f"timeout_s={self.timeout_s!r})"
        )


LspConfig = LspServerConfig
LSPServerConfig = LspServerConfig


@dataclass(frozen=True, slots=True)
class LspDiagnosticUpdate:
    uri: str
    diagnostics: tuple[dict[str, Any], ...]
    version: int | None = None


class StdioLspClient:
    """Minimal Content-Length framed JSON-RPC 2.0 LSP stdio client."""

    def __init__(
        self,
        config: LspServerConfig | Mapping[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> None:
        self.config = (
            config if isinstance(config, LspServerConfig) else LspServerConfig.from_mapping(config)
        )
        self.timeout_s = (
            self.config.timeout_s if timeout_s is None else _positive_timeout(timeout_s)
        )
        self._process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._pending: dict[int, tuple[asyncio.Future[Any], str]] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()
        self._reader_error: BaseException | None = None
        self._closed = False
        self._failed = False
        self.initialized = False
        self.server_info: dict[str, Any] = {}
        self.server_capabilities: dict[str, Any] = {}
        self._init_result: dict[str, Any] = {}
        self.workspace_root: Path | None = None
        self.stderr_tail: list[str] = []
        self.notifications: list[dict[str, Any]] = []
        self.cancelled_requests: list[int] = []
        self._diagnostics_cache: dict[str, list[dict[str, Any]]] = {}
        self._diagnostic_condition = asyncio.Condition()
        self._documents: dict[str, tuple[int, str]] = {}
        self._closed_documents = False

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

    @property
    def diagnostics_cache(self) -> dict[str, list[dict[str, Any]]]:
        return self._diagnostics_cache

    async def start(self) -> None:
        if self.is_running:
            return
        if self._closed or self._failed:
            raise LspUnavailableError("LSP client is closed")
        env = dict(os.environ)
        env.update(self.config.env)
        try:
            self._process = await asyncio.create_subprocess_exec(
                *self.config.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=(None if self.config.cwd is None else str(self.config.cwd)),
                env=env,
                start_new_session=True,
            )
        except OSError as error:
            raise LspUnavailableError(f"LSP server failed to start: {error}") from error
        self._reader_task = asyncio.create_task(self._reader_loop())
        self._stderr_task = asyncio.create_task(self._stderr_loop())

    async def _reader_loop(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        stream = self._process.stdout
        try:
            while True:
                headers: dict[str, str] = {}
                while True:
                    line = await stream.readline()
                    if not line:
                        raise LspUnavailableError("LSP server closed stdout")
                    text = line.decode("ascii", "replace").strip()
                    if not text:
                        if headers:
                            break
                        continue
                    if ":" not in text:
                        raise LspProtocolError(f"LSP header is invalid: {text!r}")
                    key, value = text.split(":", 1)
                    headers[key.strip().lower()] = value.strip()
                raw_length = headers.get("content-length")
                if raw_length is None:
                    raise LspProtocolError("LSP message missing Content-Length")
                try:
                    length = int(raw_length)
                except ValueError as error:
                    raise LspProtocolError("LSP Content-Length is invalid") from error
                if length < 0 or length > self.config.max_message_bytes:
                    raise LspProtocolError("LSP message length is out of bounds")
                body = await stream.readexactly(length)
                try:
                    message = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise LspProtocolError(f"LSP server sent invalid JSON: {error}") from error
                if not isinstance(message, Mapping):
                    raise LspProtocolError("LSP server sent non-object message")
                await self._handle_message(message)
        except asyncio.CancelledError:
            raise
        except LspError as error:
            self._fail_all(error)
        except Exception as error:  # noqa: BLE001
            self._fail_all(LspProtocolError(f"LSP reader failed: {error}"))
        finally:
            if not self._closed:
                tail = "".join(self.stderr_tail)[-500:]
                self._fail_all(
                    LspUnavailableError("LSP server closed stdout" + (f": {tail}" if tail else ""))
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

    async def _handle_message(self, message: Mapping[str, Any]) -> None:
        if "id" in message and ("result" in message or "error" in message):
            raw_message_id = message.get("id")
            if isinstance(raw_message_id, int):
                message_id = raw_message_id
            elif isinstance(raw_message_id, str) and raw_message_id.isdigit():
                message_id = int(raw_message_id)
            else:
                return
            entry = self._pending.pop(message_id, None)
            if entry is None:
                return
            future, method = entry
            if future.done():
                return
            if "error" in message:
                error_obj = message.get("error")
                if isinstance(error_obj, Mapping):
                    future.set_exception(
                        LspRpcError(
                            str(error_obj.get("message", "LSP RPC error")),
                            code=(
                                error_obj.get("code")
                                if isinstance(error_obj.get("code"), int)
                                else None
                            ),
                            data=error_obj.get("data"),
                            method=method,
                        )
                    )
                else:
                    future.set_exception(LspProtocolError("LSP error must be object"))
            else:
                future.set_result(message.get("result"))
            return
        if "method" in message:
            if "id" in message:
                await self._handle_server_request(message)
            else:
                await self._handle_notification(message)

    async def _handle_server_request(self, message: Mapping[str, Any]) -> None:
        request_id = message.get("id")
        method = message.get("method")
        params = message.get("params")
        response: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id}
        if method == "workspace/configuration":
            items = params.get("items") if isinstance(params, Mapping) else None
            count = len(items) if isinstance(items, list) else 0
            response["result"] = [None] * count
        elif method in {
            "client/registerCapability",
            "client/unregisterCapability",
            "window/workDoneProgress/create",
        }:
            response["result"] = None
        elif method == "workspace/applyEdit":
            response["result"] = {"applied": False}
        elif method == "window/showMessageRequest":
            response["result"] = None
        else:
            response["error"] = {
                "code": -32601,
                "message": f"method not found: {method}",
            }
        with contextlib.suppress(Exception):
            await self._send(response)

    async def _handle_notification(self, message: Mapping[str, Any]) -> None:
        copied = dict(message)
        self.notifications.append(copied)
        if message.get("method") != "textDocument/publishDiagnostics":
            return
        params = message.get("params")
        if not isinstance(params, Mapping):
            return
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            return
        raw_diagnostics = params.get("diagnostics", [])
        diagnostics = (
            [dict(item) for item in raw_diagnostics if isinstance(item, Mapping)]
            if isinstance(raw_diagnostics, list)
            else []
        )
        self._diagnostics_cache[uri] = diagnostics
        async with self._diagnostic_condition:
            self._diagnostic_condition.notify_all()

    def _fail_all(
        self,
        error: BaseException,
        *,
        mark_failed: bool = True,
    ) -> None:
        self._reader_error = self._reader_error or error
        if mark_failed:
            self._failed = True
        for future, _method in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()

    async def _send(self, payload: Mapping[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise LspUnavailableError("LSP server is not running")
        if process.returncode is not None:
            raise LspUnavailableError("LSP server process exited")
        body = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        framed = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        async with self._write_lock:
            try:
                process.stdin.write(framed)
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as error:
                raise LspUnavailableError(f"LSP stdin write failed: {error}") from error

    async def notify(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        if not self.is_running:
            await self.start()
        if self._reader_error is not None:
            raise self._reader_error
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
        self._pending[request_id] = (future, method)
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = dict(params)
        effective_timeout = self.timeout_s if timeout_s is None else timeout_s
        try:
            await self._send(payload)
            return await asyncio.wait_for(future, timeout=effective_timeout)
        except TimeoutError as error:
            self._pending.pop(request_id, None)
            if not future.done():
                future.cancel()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self._send_cancel(request_id, "timeout"),
                    timeout=0.2,
                )
            timeout_error = LspTimeoutError(
                f"LSP request {method!r} timed out after {effective_timeout}s"
            )
            raise timeout_error from error
        except asyncio.CancelledError:
            self._pending.pop(request_id, None)
            if not future.done():
                future.cancel()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self._send_cancel(request_id, "cancelled"),
                    timeout=0.2,
                )
            raise
        except (LspUnavailableError, LspProtocolError) as error:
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
                    "method": "$/cancelRequest",
                    "params": {"id": request_id},
                }
            )

    async def initialize(
        self,
        *,
        root: Path | str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        if self.initialized:
            return dict(self._init_result)
        root_raw = root if root is not None else self.config.root
        workspace_root = Path(root_raw).expanduser().resolve() if root_raw is not None else None
        self.workspace_root = workspace_root
        root_uri = workspace_root.as_uri() if workspace_root is not None else None
        params: dict[str, Any] = {
            "processId": os.getpid(),
            "clientInfo": {"name": "hellen-harness", "version": "1.0"},
            "rootUri": root_uri,
            "rootPath": str(workspace_root) if workspace_root is not None else None,
            "workspaceFolders": (
                [
                    {
                        "uri": root_uri,
                        "name": workspace_root.name,
                    }
                ]
                if workspace_root is not None and root_uri is not None
                else None
            ),
            "capabilities": {
                "workspace": {
                    "configuration": True,
                    "workspaceFolders": True,
                },
                "textDocument": {
                    "synchronization": {"dynamicRegistration": False},
                    "definition": {"linkSupport": True},
                    "references": {},
                    "hover": {"contentFormat": ["markdown", "plaintext"]},
                    "diagnostic": {"dynamicRegistration": False},
                    "publishDiagnostics": {},
                },
            },
        }
        if self.config.initialization_options is not None:
            params["initializationOptions"] = dict(self.config.initialization_options)
        result = await self.request(
            "initialize",
            params,
            timeout_s=timeout_s,
        )
        if not isinstance(result, Mapping):
            raise LspProtocolError("LSP initialize result must be object")
        info = result.get("serverInfo")
        capabilities = result.get("capabilities")
        self.server_info = dict(info) if isinstance(info, Mapping) else {}
        self.server_capabilities = dict(capabilities) if isinstance(capabilities, Mapping) else {}
        self._init_result = dict(result)
        self.initialized = True
        try:
            await self.notify("initialized", {})
        except Exception:
            self.initialized = False
            raise
        return dict(result)

    def _infer_language_id(self, path: Path) -> str:
        if self.config.language_id is not None:
            return self.config.language_id
        mapping = {
            ".py": "python",
            ".pyi": "python",
            ".ts": "typescript",
            ".tsx": "typescriptreact",
            ".js": "javascript",
            ".jsx": "javascriptreact",
            ".go": "go",
            ".rs": "rust",
            ".c": "c",
            ".h": "c",
            ".cc": "cpp",
            ".cpp": "cpp",
            ".cxx": "cpp",
            ".hpp": "cpp",
            ".java": "java",
            ".json": "json",
            ".md": "markdown",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".sh": "shellscript",
        }
        return mapping.get(path.suffix.lower(), "plaintext")

    async def _ensure_document(self, path: Path) -> tuple[str, dict[str, Any]]:
        if not self.initialized:
            await self.initialize()
        if not path.exists() or not path.is_file():
            raise ValueError(f"LSP document path {str(path)!r} not found")
        text = path.read_text(encoding="utf-8")
        uri = path.as_uri()
        existing = self._documents.get(uri)
        if existing is None:
            version = 1
            await self.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": self._infer_language_id(path),
                        "version": version,
                        "text": text,
                    }
                },
            )
            self._documents[uri] = (version, text)
        elif existing[1] != text:
            version = existing[0] + 1
            await self.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": uri, "version": version},
                    "contentChanges": [{"text": text}],
                },
            )
            self._documents[uri] = (version, text)
        return uri, {"uri": uri, "path": path, "line": 0, "character": 0}

    @staticmethod
    def _position_params(
        uri: str,
        line: int,
        column: int,
    ) -> dict[str, Any]:
        if (
            isinstance(line, bool)
            or isinstance(column, bool)
            or not isinstance(line, int)
            or not isinstance(column, int)
            or line < 1
            or column < 1
        ):
            raise ValueError("LSP line and column are 1-based positive integers")
        return {
            "textDocument": {"uri": uri},
            "position": {"line": line - 1, "character": column - 1},
        }

    async def definition(
        self,
        path: Path | str,
        line: int,
        column: int,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        uri, _meta = await self._ensure_document(Path(path))
        return await self.request(
            "textDocument/definition",
            self._position_params(uri, line, column),
            timeout_s=timeout_s,
        )

    async def references(
        self,
        path: Path | str,
        line: int,
        column: int,
        *,
        include_declaration: bool = True,
        timeout_s: float | None = None,
    ) -> Any:
        uri, _meta = await self._ensure_document(Path(path))
        params = self._position_params(uri, line, column)
        params["context"] = {"includeDeclaration": bool(include_declaration)}
        return await self.request(
            "textDocument/references",
            params,
            timeout_s=timeout_s,
        )

    async def hover(
        self,
        path: Path | str,
        line: int,
        column: int,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        uri, _meta = await self._ensure_document(Path(path))
        return await self.request(
            "textDocument/hover",
            self._position_params(uri, line, column),
            timeout_s=timeout_s,
        )

    async def workspace_symbol(
        self,
        query: str,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        if not self.initialized:
            await self.initialize()
        if not isinstance(query, str) or not query.strip():
            raise ValueError("LSP workspace symbol query must be non-empty")
        return await self.request(
            "workspace/symbol",
            {"query": query},
            timeout_s=timeout_s,
        )

    async def _wait_for_publish_diagnostics(
        self,
        uri: str,
        timeout_s: float,
    ) -> list[dict[str, Any]]:
        if uri in self._diagnostics_cache:
            return [dict(item) for item in self._diagnostics_cache[uri]]

        async def wait_until_published() -> None:
            async with self._diagnostic_condition:
                await self._diagnostic_condition.wait_for(lambda: uri in self._diagnostics_cache)

        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(wait_until_published(), timeout=timeout_s)
        return [dict(item) for item in self._diagnostics_cache.get(uri, ())]

    async def diagnostics(
        self,
        path: Path | str,
        *,
        timeout_s: float | None = None,
    ) -> list[dict[str, Any]]:
        uri, _meta = await self._ensure_document(Path(path))
        effective_timeout = self.timeout_s if timeout_s is None else timeout_s
        try:
            raw = await self.request(
                "textDocument/diagnostic",
                {"textDocument": {"uri": uri}},
                timeout_s=effective_timeout,
            )
            if isinstance(raw, Mapping):
                items_raw = raw.get("items")
                if isinstance(items_raw, list):
                    items = [dict(item) for item in items_raw if isinstance(item, Mapping)]
                    self._diagnostics_cache[uri] = items
                    async with self._diagnostic_condition:
                        self._diagnostic_condition.notify_all()
                    return [dict(item) for item in items]
                if raw.get("kind") == "unchanged":
                    return [dict(item) for item in self._diagnostics_cache.get(uri, ())]
        except LspRpcError as error:
            if error.code not in {-32601, -32602}:
                raise
        wait_s = min(effective_timeout, 0.5)
        return await self._wait_for_publish_diagnostics(uri, wait_s)

    async def _abort(self, error: BaseException) -> None:
        if self._reader_error is None:
            self._reader_error = error
        self._failed = True
        self._closed = True
        self.initialized = False
        await self._shutdown_process()

    async def _shutdown_process(self) -> None:
        process = self._process
        self._process = None
        self._fail_all(
            LspUnavailableError("LSP client closed"),
            mark_failed=False,
        )
        if process is not None:
            if process.stdin is not None:
                with contextlib.suppress(Exception):
                    process.stdin.close()
            if process.returncode is None:
                pid = process.pid
                if pid is not None:
                    with contextlib.suppress(
                        ProcessLookupError,
                        PermissionError,
                        OSError,
                    ):
                        os.killpg(pid, signal.SIGTERM)
                else:
                    with contextlib.suppress(ProcessLookupError):
                        process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=1.0)
                except TimeoutError:
                    if pid is not None:
                        with contextlib.suppress(
                            ProcessLookupError,
                            PermissionError,
                            OSError,
                        ):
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
        self._documents.clear()

    async def close(self) -> None:
        if self.is_running and not self._closed:
            for uri in list(self._documents):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        self.notify(
                            "textDocument/didClose",
                            {"textDocument": {"uri": uri}},
                        ),
                        timeout=0.2,
                    )
            if self.initialized:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        self.request("shutdown", timeout_s=0.5),
                        timeout=0.7,
                    )
            self._closed = True
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self.notify("exit"),
                    timeout=0.2,
                )
            process = self._process
            if process is not None and process.returncode is None:
                with contextlib.suppress(TimeoutError, Exception):
                    await asyncio.wait_for(process.wait(), timeout=0.5)
        else:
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
        self._diagnostics_cache.clear()
        self._documents.clear()
        self.server_info = {}
        self.server_capabilities = {}
        self._init_result = {}
        self.initialized = False
        await self.start()
        await self.initialize()

    aclose = close
    stop = close
    terminate = close

    async def __aenter__(self) -> StdioLspClient:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


LspClient = StdioLspClient
LSPClient = StdioLspClient


async def _lsp_text_document_definition(
    self: StdioLspClient,
    path: Path | str,
    line: int,
    column: int,
    *,
    timeout_s: float | None = None,
) -> Any:
    return await self.definition(path, line, column, timeout_s=timeout_s)


async def _lsp_text_document_references(
    self: StdioLspClient,
    path: Path | str,
    line: int,
    column: int,
    *,
    include_declaration: bool = True,
    timeout_s: float | None = None,
) -> Any:
    return await self.references(
        path,
        line,
        column,
        include_declaration=include_declaration,
        timeout_s=timeout_s,
    )


async def _lsp_text_document_hover(
    self: StdioLspClient,
    path: Path | str,
    line: int,
    column: int,
    *,
    timeout_s: float | None = None,
) -> Any:
    return await self.hover(path, line, column, timeout_s=timeout_s)


async def _lsp_text_document_diagnostics(
    self: StdioLspClient,
    path: Path | str,
    *,
    timeout_s: float | None = None,
) -> list[dict[str, Any]]:
    return await self.diagnostics(path, timeout_s=timeout_s)


StdioLspClient.text_document_definition = _lsp_text_document_definition  # type: ignore[attr-defined]
StdioLspClient.text_document_references = _lsp_text_document_references  # type: ignore[attr-defined]
StdioLspClient.text_document_hover = _lsp_text_document_hover  # type: ignore[attr-defined]
StdioLspClient.text_document_diagnostics = _lsp_text_document_diagnostics  # type: ignore[attr-defined]


_LSP_METHODS = {
    "definition": "definition",
    "textdocument/definition": "definition",
    "references": "references",
    "textdocument/references": "references",
    "hover": "hover",
    "textdocument/hover": "hover",
    "diagnostics": "diagnostics",
    "diagnostic": "diagnostics",
    "textdocument/diagnostic": "diagnostics",
    "textdocument/diagnostics": "diagnostics",
    "publishdiagnostics": "diagnostics",
    "workspace_symbol": "workspace_symbol",
    "workspacesymbol": "workspace_symbol",
    "workspace/symbol": "workspace_symbol",
    "symbols": "workspace_symbol",
}


def _build_lsp_manifest(timeout_s: float) -> ToolManifest:
    return ToolManifest(
        name="lsp.query",
        description=(
            "Read-only LSP query (definition, references, hover, diagnostics, "
            "workspace symbols); line and column are 1-based and path is "
            "confined to workspace root"
        ),
        input_schema={
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "enum": [
                        "definition",
                        "references",
                        "hover",
                        "diagnostics",
                        "diagnostic",
                        "publishDiagnostics",
                        "workspace_symbol",
                        "workspacesymbol",
                        "symbols",
                        "textDocument/definition",
                        "textDocument/references",
                        "textDocument/hover",
                        "textDocument/diagnostic",
                        "textDocument/diagnostics",
                        "workspace/symbol",
                    ],
                    "description": ("LSP query method; short names or textDocument/... methods"),
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Workspace-confined file path",
                },
                "position": {
                    "type": ["object", "array"],
                    "description": (
                        "1-based line/column position (line >= 1, column >= 1); "
                        "object or [line, column] array; character alias allowed"
                    ),
                    "properties": {
                        "line": {"type": "integer", "minimum": 1},
                        "column": {"type": "integer", "minimum": 1},
                        "character": {"type": "integer", "minimum": 1},
                    },
                    "items": {"type": "integer", "minimum": 1},
                },
                "line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based line alias for position.line",
                },
                "column": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based column alias for position.column",
                },
                "character": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "1-based column alias for position.column",
                },
                "query": {
                    "type": "string",
                    "description": "Symbol query for workspace/symbol",
                },
                "include_declaration": {"type": "boolean"},
                "timeout": {"type": "number", "minimum": 0.01},
                "timeout_s": {"type": "number", "minimum": 0.01},
            },
            "required": ["method"],
            "additionalProperties": False,
        },
        risk=ToolRisk.READ,
        requires_approval=False,
        scopes=("lsp.read",),
        timeout_s=timeout_s,
        idempotent=True,
        metadata={"lsp": True, "read_only": True},
    )


class LspQueryTool:
    """Read-only `lsp.query` tool backed by an explicit stdio LSP server."""

    SCOPE = "lsp.read"
    manifest = _build_lsp_manifest(DEFAULT_LSP_TIMEOUT_S)

    def __init__(
        self,
        config: LspServerConfig | Mapping[str, Any] | None = None,
        *,
        server: LspServerConfig | Mapping[str, Any] | None = None,
        lsp_config: LspServerConfig | Mapping[str, Any] | None = None,
        root: Path | str | None = None,
        timeout_s: float | None = None,
        client_factory: Callable[[LspServerConfig], StdioLspClient] | None = None,
        client: StdioLspClient | None = None,
    ) -> None:
        if config is not None and server is not None:
            raise ValueError("pass config or server, not both")
        if config is not None and lsp_config is not None:
            raise ValueError("pass config or lsp_config, not both")
        if server is not None and lsp_config is not None:
            raise ValueError("pass server or lsp_config, not both")
        selected = config if config is not None else (server if server is not None else lsp_config)
        if selected is not None and client is not None:
            raise ValueError("pass config or client, not both")
        if client is not None and getattr(client, "config", None) is not None:
            client_config = getattr(client, "config", None)
            if isinstance(client_config, LspServerConfig):
                self._config: LspServerConfig | None = client_config
            else:
                self._config = None
        elif isinstance(selected, LspServerConfig):
            self._config = selected
        elif isinstance(selected, Mapping):
            self._config = LspServerConfig.from_mapping(selected)
        elif selected is None:
            self._config = None
        else:
            raise ValueError("LSP config must be LspServerConfig or mapping")
        self._root = Path(root) if root is not None else None
        if timeout_s is not None:
            self._timeout_s = _positive_timeout(timeout_s)
        elif self._config is not None:
            self._timeout_s = self._config.timeout_s
        else:
            self._timeout_s = DEFAULT_LSP_TIMEOUT_S
        self._client_factory = client_factory
        self._client: StdioLspClient | None = client
        self._client_lock = asyncio.Lock()
        self._call_lock = asyncio.Lock()
        self.manifest = _build_lsp_manifest(self._timeout_s)

    @property
    def config(self) -> LspServerConfig | None:
        return self._config

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    @property
    def client(self) -> StdioLspClient | None:
        return self._client

    @staticmethod
    def _error(
        call: ToolCall,
        *,
        message: str,
        error_code: str,
        status: ToolResultStatus = ToolResultStatus.OK,
    ) -> ToolResult:
        return ToolResult(
            call_id=call.id,
            name=call.name,
            ok=False,
            error=message,
            status=status,
            error_code=error_code,
        )

    def _resolve_root(self, context: ToolContext) -> Path:
        raw_root: Path | str | None = self._root
        if raw_root is None and self._config is not None:
            raw_root = self._config.root
        if raw_root is None:
            raw_root = context.metadata.get("lsp_root") or context.metadata.get("workspace_root")
        if raw_root is None:
            raw_root = context.cwd
        if raw_root is None or not str(raw_root).strip():
            raise LspUnavailableError("LSP workspace root is not configured (unavailable)")
        root = Path(raw_root).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise LspUnavailableError(f"LSP workspace root {str(root)!r} is not a directory")
        return root

    @staticmethod
    def _resolve_path(
        arguments: Mapping[str, Any],
        root: Path,
    ) -> Path:
        raw_path = arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("lsp.query requires non-empty path")
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = root / candidate
        resolved = candidate.resolve()
        if resolved != root and root not in resolved.parents:
            raise PermissionError(f"path {raw_path!r} escapes workspace root {root}")
        if not resolved.exists() or not resolved.is_file():
            raise ValueError(f"lsp.query path {raw_path!r} not found")
        return resolved

    @staticmethod
    def _parse_position(
        arguments: Mapping[str, Any],
    ) -> tuple[int, int] | None:
        raw_position = arguments.get("position")
        if raw_position is not None:
            if isinstance(raw_position, Mapping):
                line = raw_position.get("line")
                column = raw_position.get("column", raw_position.get("character"))
            elif isinstance(raw_position, list | tuple):
                if len(raw_position) != 2:
                    raise ValueError("LSP position array must be [line, column]")
                line, column = raw_position
            else:
                raise ValueError("LSP position must be object or [line, column]")
        else:
            line = arguments.get("line")
            column = arguments.get("column", arguments.get("character"))
        if line is None and column is None:
            return None
        if (
            isinstance(line, bool)
            or isinstance(column, bool)
            or not isinstance(line, int)
            or not isinstance(column, int)
            or line < 1
            or column < 1
        ):
            raise ValueError("LSP position line and column must be 1-based positive integers")
        return line, column

    @staticmethod
    def _parse_timeout(
        arguments: Mapping[str, Any],
        default: float,
    ) -> float:
        raw = arguments.get("timeout_s", arguments.get("timeout"))
        if raw is None:
            return default
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(raw)
            or raw <= 0
        ):
            raise ValueError("LSP timeout must be a positive finite number")
        return float(raw)

    async def _ensure_client(
        self,
        root: Path,
        timeout_s: float,
    ) -> StdioLspClient:
        async with self._client_lock:
            if self._client is not None and self._client.closed:
                self._client = None
            if self._client is None:
                if self._config is None:
                    raise LspUnavailableError("LSP server is unavailable (not configured)")
                if self._client_factory is not None:
                    client = self._client_factory(self._config)
                else:
                    client = StdioLspClient(self._config, timeout_s=timeout_s)
                try:
                    await client.start()
                    await client.initialize(root=root, timeout_s=timeout_s)
                except Exception:
                    with contextlib.suppress(Exception):
                        await client.close()
                    raise
                self._client = client
            else:
                client = self._client
                if not client.is_running:
                    await client.start()
                if not client.initialized:
                    await client.initialize(root=root, timeout_s=timeout_s)
            return self._client

    @staticmethod
    def _normalize_locations(raw: Any) -> list[dict[str, Any]]:
        items = raw if isinstance(raw, list) else ([raw] if raw is not None else [])
        locations: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            uri = item.get("uri") or item.get("targetUri")
            if not isinstance(uri, str) or not uri:
                continue
            range_raw = (
                item.get("range") or item.get("targetSelectionRange") or item.get("targetRange")
            )
            range_obj = dict(range_raw) if isinstance(range_raw, Mapping) else {}
            normalized: dict[str, Any] = {
                "uri": uri,
                "range": range_obj,
            }
            if uri.startswith("file://"):
                parsed = urlparse(uri)
                path_text = unquote(parsed.path)
                normalized["path"] = path_text
            start = range_obj.get("start")
            if isinstance(start, Mapping):
                start_line = start.get("line")
                start_character = start.get("character")
                if isinstance(start_line, int) and isinstance(start_character, int):
                    normalized["line"] = start_line + 1
                    normalized["column"] = start_character + 1
                    normalized["position"] = {
                        "line": start_line + 1,
                        "column": start_character + 1,
                    }
            locations.append(normalized)
        return locations

    @staticmethod
    def _extract_hover_text(contents: Any) -> str:
        if isinstance(contents, str):
            return contents
        if isinstance(contents, Mapping):
            value = contents.get("value")
            if isinstance(value, str):
                return value
        if isinstance(contents, list):
            parts: list[str] = []
            for item in contents:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, Mapping):
                    value = item.get("value")
                    if isinstance(value, str):
                        parts.append(value)
            return "\n".join(parts)
        return ""

    async def call(
        self,
        call: ToolCall | Mapping[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        if isinstance(call, Mapping):
            raw_arguments = dict(call)
            call = ToolCall(
                id=str(raw_arguments.pop("call_id", "call")),
                name=str(raw_arguments.pop("name", "lsp.query")),
                arguments=raw_arguments,
            )
        arguments = call.arguments
        try:
            raw_method = arguments.get("method")
            if not isinstance(raw_method, str) or not raw_method.strip():
                raise ValueError("lsp.query requires non-empty method")
            method = _LSP_METHODS.get(raw_method.strip().lower())
            if method is None:
                raise ValueError(f"unsupported LSP query method {raw_method!r}")
            timeout_s = self._parse_timeout(arguments, self._timeout_s)
            root = self._resolve_root(context)
            path: Path | None = None
            if method == "workspace_symbol":
                query = arguments.get("query")
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("workspace/symbol requires non-empty query")
                if arguments.get("path") is not None:
                    path = self._resolve_path(arguments, root)
                position = None
            else:
                if not isinstance(arguments.get("path"), str):
                    raise ValueError("lsp.query requires non-empty path")
                path = self._resolve_path(arguments, root)
                position = self._parse_position(arguments)
                if method != "diagnostics" and position is None:
                    raise ValueError(f"lsp.query method {method!r} requires 1-based position")
                query = None
        except PermissionError as error:
            return self._error(
                call,
                message=str(error),
                error_code="permission_denied",
            )
        except (ValueError, LspUnavailableError) as error:
            error_code = (
                error.error_code if isinstance(error, LspUnavailableError) else "invalid_arguments"
            )
            return self._error(
                call,
                message=str(error),
                error_code=error_code,
            )

        async with self._call_lock:
            try:
                client = await self._ensure_client(root, timeout_s)
                if method == "workspace_symbol":
                    raw = await client.workspace_symbol(
                        str(query),
                        timeout_s=timeout_s,
                    )
                    symbols = raw if isinstance(raw, list) else []
                    return ToolResult(
                        call_id=call.id,
                        name=call.name,
                        ok=True,
                        output={
                            "method": method,
                            "query": query,
                            "symbols": symbols,
                            "result": raw,
                        },
                    )
                assert path is not None
                if method == "diagnostics":
                    diagnostics = await client.diagnostics(
                        path,
                        timeout_s=timeout_s,
                    )
                    uri = path.as_uri()
                    return ToolResult(
                        call_id=call.id,
                        name=call.name,
                        ok=True,
                        output={
                            "method": method,
                            "path": str(path),
                            "uri": uri,
                            "diagnostics": diagnostics,
                            "items": diagnostics,
                            "count": len(diagnostics),
                            "result": diagnostics,
                        },
                    )
                assert position is not None
                line, column = position
                uri = path.as_uri()
                base_output: dict[str, Any] = {
                    "method": method,
                    "path": str(path),
                    "uri": uri,
                    "position": {"line": line, "column": column},
                }
                if method == "definition":
                    raw = await client.definition(
                        path,
                        line,
                        column,
                        timeout_s=timeout_s,
                    )
                    base_output["locations"] = self._normalize_locations(raw)
                    base_output["result"] = raw
                elif method == "references":
                    include_declaration = arguments.get(
                        "include_declaration",
                        True,
                    )
                    if not isinstance(include_declaration, bool):
                        raise ValueError("include_declaration must be bool")
                    raw = await client.references(
                        path,
                        line,
                        column,
                        include_declaration=include_declaration,
                        timeout_s=timeout_s,
                    )
                    base_output["locations"] = self._normalize_locations(raw)
                    base_output["include_declaration"] = include_declaration
                    base_output["result"] = raw
                else:
                    raw = await client.hover(
                        path,
                        line,
                        column,
                        timeout_s=timeout_s,
                    )
                    contents = raw.get("contents") if isinstance(raw, Mapping) else None
                    base_output["hover"] = raw
                    base_output["contents"] = contents
                    base_output["text"] = self._extract_hover_text(contents)
                    base_output["result"] = raw
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=True,
                    output=base_output,
                )
            except LspTimeoutError as error:
                return self._error(
                    call,
                    message=str(error),
                    error_code="timeout",
                    status=ToolResultStatus.UNKNOWN,
                )
            except LspUnavailableError as error:
                return self._error(
                    call,
                    message=str(error),
                    error_code="unavailable",
                )
            except PermissionError as error:
                return self._error(
                    call,
                    message=str(error),
                    error_code="permission_denied",
                )
            except ValueError as error:
                return self._error(
                    call,
                    message=str(error),
                    error_code="invalid_arguments",
                )
            except (LspRpcError, LspProtocolError, LspError) as error:
                return self._error(
                    call,
                    message=str(error),
                    error_code="lsp_error",
                )

    async def close(self) -> None:
        async with self._client_lock:
            client = self._client
            self._client = None
        if client is not None:
            with contextlib.suppress(Exception):
                await client.close()

    aclose = close
    shutdown = close

    async def __aenter__(self) -> LspQueryTool:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


LspTool = LspQueryTool
LSPTool = LspQueryTool
LSPQueryTool = LspQueryTool


__all__ = [
    "DEFAULT_LSP_TIMEOUT_S",
    "LSP_PROTOCOL_VERSION",
    "LSPClient",
    "LSPTool",
    "LspClient",
    "LspConfig",
    "LspDiagnosticUpdate",
    "LspError",
    "LspProtocolError",
    "LspQueryTool",
    "LSPQueryTool",
    "LspRpcError",
    "LspServerConfig",
    "LspTimeoutError",
    "LspTool",
    "LspUnavailableError",
    "LSPServerConfig",
    "StdioLspClient",
]
