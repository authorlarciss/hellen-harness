"""Fake MCP stdio JSON-RPC server for harness adapter tests."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any


def _send(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    pid_file = sys.argv[1] if len(sys.argv) > 1 else ""
    spec_file = sys.argv[2] if len(sys.argv) > 2 else ""
    if pid_file:
        Path(pid_file).write_text(str(os.getpid()), encoding="utf-8")
    spec: dict[str, Any] = {}
    if spec_file:
        spec = json.loads(Path(spec_file).read_text(encoding="utf-8"))
    tools = list(spec.get("tools", []))
    tool_modes = {str(item.get("name")): str(item.get("callMode", "echo")) for item in tools}
    instructions = spec.get("instructions")

    def handle(message: dict[str, Any]) -> None:
        method = message.get("method")
        request_id = message.get("id")
        if method == "initialize":
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": spec.get("serverInfo", "fake"), "version": "1.0"},
                        "instructions": instructions,
                    },
                }
            )
            return
        if method == "notifications/initialized":
            return
        if method == "notifications/cancelled":
            return
        if method == "tools/list":
            _send({"jsonrpc": "2.0", "id": request_id, "result": {"tools": tools}})
            return
        if method == "tools/call":
            params = message.get("params") or {}
            name = params.get("name")
            arguments = params.get("arguments") or {}
            mode = tool_modes.get(str(name), "echo")
            if mode == "slow":
                time.sleep(2.0)
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {"content": [{"type": "text", "text": "late"}]},
                    }
                )
                return
            if mode == "rpc_error":
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32000, "message": "rpc boom", "data": {"x": 1}},
                    }
                )
                return
            if mode == "is_error":
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": "tool failed"}],
                            "isError": True,
                        },
                    }
                )
                return
            if mode == "json":
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {
                            "content": [{"type": "text", "text": '{"ok":true}'}],
                            "structuredContent": {"ok": True, "echo": arguments},
                            "isError": False,
                        },
                    }
                )
                return
            text = str(arguments.get("text", name))
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "content": [{"type": "text", "text": f"echo: {text}"}],
                        "isError": False,
                    },
                }
            )
            return
        if request_id is not None:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": f"unknown method {method}"},
                }
            )

    def on_term(signum: int, frame: object) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_term)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(message, dict):
            handle(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
