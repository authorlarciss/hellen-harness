"""Fake stdio LSP server for hellen-harness tests (stdlib only)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any


class FakeLspServer:
    def __init__(
        self,
        pid_file: str,
        log_file: str,
        spec_file: str,
    ) -> None:
        self.pid_file = pid_file
        self.log_file = log_file
        self.spec: dict[str, Any] = {}
        if spec_file:
            self.spec = json.loads(Path(spec_file).read_text(encoding="utf-8"))
        self.root_uri: str | None = None
        self.root_path: str | None = None
        self.documents: dict[str, str] = {}
        self.write_lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.timers: dict[int, threading.Timer] = {}
        self.cancelled: set[int] = set()
        self.exit_requested = False

    def log(self, payload: dict[str, Any]) -> None:
        if not self.log_file:
            return
        entry = {"at": time.time(), **payload}
        with self.log_lock, Path(self.log_file).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def send(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        framed = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        with self.write_lock:
            try:
                sys.stdout.buffer.write(framed)
                sys.stdout.buffer.flush()
            except (BrokenPipeError, OSError):
                return

    def respond(self, request_id: Any, result: Any) -> None:
        self.send({"jsonrpc": "2.0", "id": request_id, "result": result})

    def respond_error(
        self,
        request_id: Any,
        code: int,
        message: str,
    ) -> None:
        self.send(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": code, "message": message},
            }
        )

    def _uri_for(self, relative: str) -> str:
        if relative.startswith("file://"):
            return relative
        base = self.root_uri.rstrip("/") if self.root_uri else "file:///workspace"
        return f"{base}/{relative.lstrip('/')}"

    def _location(
        self,
        relative: str,
        line: int,
        character: int,
        *,
        end_line: int | None = None,
        end_character: int | None = None,
    ) -> dict[str, Any]:
        return {
            "uri": self._uri_for(relative),
            "range": {
                "start": {"line": line, "character": character},
                "end": {
                    "line": line if end_line is None else end_line,
                    "character": (character + 4 if end_character is None else end_character),
                },
            },
        }

    def _definition_result(self) -> list[dict[str, Any]]:
        relative = str(self.spec.get("definition_path", "other.py"))
        return [
            self._location(
                relative,
                int(self.spec.get("definition_line", 1)),
                int(self.spec.get("definition_character", 2)),
            )
        ]

    def _references_result(self) -> list[dict[str, Any]]:
        raw = self.spec.get("references")
        if isinstance(raw, list):
            result: list[dict[str, Any]] = []
            for item in raw:
                if isinstance(item, dict):
                    result.append(
                        self._location(
                            str(item.get("path", "a.py")),
                            int(item.get("line", 0)),
                            int(item.get("character", 0)),
                        )
                    )
            return result
        return [
            self._location("a.py", 0, 0),
            self._location("other.py", 1, 2),
        ]

    def _hover_result(self) -> dict[str, Any]:
        return {
            "contents": {
                "kind": "markdown",
                "value": str(self.spec.get("hover", "Fake LSP hover")),
            },
            "range": {
                "start": {"line": 0, "character": 0},
                "end": {"line": 0, "character": 4},
            },
        }

    def _diagnostics_items(self) -> list[dict[str, Any]]:
        raw = self.spec.get("diagnostics")
        if isinstance(raw, list):
            return [dict(item) for item in raw if isinstance(item, dict)]
        return [
            {
                "range": {
                    "start": {"line": 0, "character": 0},
                    "end": {"line": 0, "character": 1},
                },
                "severity": 1,
                "message": "fake diagnostic",
                "source": "fake-lsp",
            }
        ]

    def _send_publish_diagnostics(self, uri: str) -> None:
        self.send(
            {
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {
                    "uri": uri,
                    "diagnostics": self._diagnostics_items(),
                },
            }
        )

    def _handle_request(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        method = str(message.get("method"))
        params = message.get("params")
        if method == "initialize":
            if isinstance(params, dict):
                self.root_uri = params.get("rootUri")
                self.root_path = params.get("rootPath")
            self.respond(
                request_id,
                {
                    "capabilities": {
                        "textDocumentSync": 1,
                        "definitionProvider": True,
                        "referencesProvider": True,
                        "hoverProvider": True,
                        "diagnosticProvider": {
                            "interFileDependencies": False,
                            "workspaceDiagnostics": False,
                        },
                    },
                    "serverInfo": {
                        "name": str(self.spec.get("serverName", "fake-lsp")),
                        "version": "1.0",
                    },
                },
            )
            return
        if method == "shutdown":
            self.respond(request_id, None)
            return
        if not self.spec.get("pull_diagnostics", True) and method == ("textDocument/diagnostic"):
            self.respond_error(request_id, -32601, "method not found")
            return
        if method == "textDocument/definition":
            self.respond(request_id, self._definition_result())
            return
        if method == "textDocument/references":
            self.respond(request_id, self._references_result())
            return
        if method == "textDocument/hover":
            self.respond(request_id, self._hover_result())
            return
        if method == "textDocument/diagnostic":
            self.respond(
                request_id,
                {"kind": "full", "items": self._diagnostics_items()},
            )
            return
        if method == "workspace/symbol":
            query = ""
            if isinstance(params, dict):
                query = str(params.get("query", ""))
            self.respond(
                request_id,
                [
                    {
                        "name": query,
                        "kind": 12,
                        "location": self._location("a.py", 0, 0),
                    }
                ],
            )
            return
        self.respond_error(request_id, -32601, f"method not found: {method}")

    def _handle_notification(self, message: dict[str, Any]) -> None:
        method = str(message.get("method"))
        params = message.get("params")
        if method == "initialized":
            if self.spec.get("server_requests_config"):
                self.send(
                    {
                        "jsonrpc": "2.0",
                        "id": 900,
                        "method": "workspace/configuration",
                        "params": {"items": [{"section": "fake"}]},
                    }
                )
            return
        if method == "exit":
            self.exit_requested = True
            return
        if method == "textDocument/didOpen" and isinstance(params, dict):
            document = params.get("textDocument")
            if isinstance(document, dict):
                uri = str(document.get("uri", ""))
                if uri:
                    self.documents[uri] = str(document.get("text", ""))
                    if self.spec.get("publish_on_open"):
                        self._send_publish_diagnostics(uri)
            return
        if method == "textDocument/didClose" and isinstance(params, dict):
            document = params.get("textDocument")
            if isinstance(document, dict):
                self.documents.pop(str(document.get("uri", "")), None)
            return
        if method == "$/cancelRequest" and isinstance(params, dict):
            cancelled_id = params.get("id")
            if isinstance(cancelled_id, int):
                self.cancelled.add(cancelled_id)
                timer = self.timers.pop(cancelled_id, None)
                if timer is not None:
                    timer.cancel()
            return

    def handle(self, message: dict[str, Any]) -> None:
        if "method" in message:
            method = str(message.get("method"))
            is_request = "id" in message
            self.log(
                {
                    "kind": "request" if is_request else "notification",
                    "method": method,
                    "id": message.get("id"),
                    "params": message.get("params"),
                }
            )
            if is_request:
                delay = 0.0
                slow = self.spec.get("slow_methods")
                if isinstance(slow, dict):
                    raw_delay = slow.get(method, 0)
                    if isinstance(raw_delay, int | float) and raw_delay > 0:
                        delay = float(raw_delay)
                if delay > 0:
                    request_id = message.get("id")

                    def delayed() -> None:
                        if isinstance(request_id, int) and request_id in self.cancelled:
                            return
                        self.log(
                            {
                                "kind": "response",
                                "id": request_id,
                                "method": method,
                                "delayed": True,
                            }
                        )
                        self._handle_request(message)

                    timer = threading.Timer(
                        delay,
                        delayed,
                    )
                    timer.daemon = True
                    if isinstance(request_id, int):
                        self.timers[request_id] = timer
                    timer.start()
                    return
                self._handle_request(message)
            else:
                self._handle_notification(message)
            return
        if "id" in message and ("result" in message or "error" in message):
            self.log(
                {
                    "kind": "response",
                    "id": message.get("id"),
                    "result": message.get("result"),
                    "error": message.get("error"),
                }
            )

    def _read_message(self) -> dict[str, Any] | None:
        headers: dict[str, str] = {}
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            text = line.decode("ascii", "replace").strip()
            if not text:
                if headers:
                    break
                continue
            if ":" not in text:
                return None
            key, value = text.split(":", 1)
            headers[key.strip().lower()] = value.strip()
        raw_length = headers.get("content-length")
        if raw_length is None:
            return None
        try:
            length = int(raw_length)
        except ValueError:
            return None
        body = sys.stdin.buffer.read(length)
        if len(body) != length:
            return None
        try:
            message = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            return None
        return message if isinstance(message, dict) else None

    def run(self) -> int:
        if self.pid_file:
            Path(self.pid_file).write_text(str(os.getpid()), encoding="utf-8")
        self.log({"kind": "started", "pid": os.getpid()})
        try:
            while not self.exit_requested:
                message = self._read_message()
                if message is None:
                    break
                self.handle(message)
        finally:
            for timer in self.timers.values():
                timer.cancel()
            self.timers.clear()
            self.log({"kind": "stopped", "pid": os.getpid()})
        return 0


def main() -> int:
    pid_file = sys.argv[1] if len(sys.argv) > 1 else ""
    log_file = sys.argv[2] if len(sys.argv) > 2 else ""
    spec_file = sys.argv[3] if len(sys.argv) > 3 else ""
    return FakeLspServer(pid_file, log_file, spec_file).run()


if __name__ == "__main__":
    raise SystemExit(main())
