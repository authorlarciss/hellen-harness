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
    resources = list(spec.get("resources", []))
    resource_templates = list(spec.get("resourceTemplates", []))
    prompts = list(spec.get("prompts", []))
    capabilities: dict[str, Any] = {"tools": {}}
    if resources or resource_templates or "resources" in spec.get("capabilities", {}):
        resources_capability: dict[str, Any] = {}
        if resource_templates:
            resources_capability["templates"] = True
        explicit_resources_cap = spec.get("capabilities", {}).get("resources")
        if isinstance(explicit_resources_cap, dict):
            resources_capability.update(explicit_resources_cap)
        capabilities["resources"] = resources_capability
    if prompts or "prompts" in spec.get("capabilities", {}):
        capabilities["prompts"] = {}
    for key, value in spec.get("capabilities", {}).items():
        if key not in capabilities:
            capabilities[key] = value

    def public_resource(item: dict[str, Any]) -> dict[str, Any]:
        hidden = {"text", "blob", "contents", "slow", "callMode", "error"}
        return {key: value for key, value in item.items() if key not in hidden}

    def resource_contents(item: dict[str, Any]) -> list[dict[str, Any]]:
        if isinstance(item.get("contents"), list):
            return [dict(entry) for entry in item["contents"]]
        uri = str(item.get("uri", ""))
        entry: dict[str, Any] = {"uri": uri}
        if item.get("mimeType"):
            entry["mimeType"] = item["mimeType"]
        if item.get("text") is not None:
            entry["text"] = str(item["text"])
        if item.get("blob") is not None:
            entry["blob"] = str(item["blob"])
        return [entry]

    def prompt_result(item: dict[str, Any], arguments: Any) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if item.get("description") is not None:
            result["description"] = item["description"]
        if isinstance(item.get("messages"), list):
            result["messages"] = [dict(entry) for entry in item["messages"]]
        else:
            text = item.get("text")
            if not isinstance(text, str):
                text = f"prompt: {item.get('name')}"
            if isinstance(arguments, dict) and arguments:
                text = f"{text} {json.dumps(arguments, sort_keys=True)}"
            result["messages"] = [
                {
                    "role": "user",
                    "content": {"type": "text", "text": text},
                }
            ]
        return result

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
                        "capabilities": capabilities,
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
        if method == "resources/list":
            has_cursor = bool((message.get("params") or {}).get("cursor"))
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "resources": (
                            [] if has_cursor else [public_resource(item) for item in resources]
                        )
                    },
                }
            )
            return
        if method == "resources/templates/list":
            if not resource_templates:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32601,
                            "message": "resources/templates/list not supported",
                        },
                    }
                )
                return
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "resourceTemplates": [public_resource(item) for item in resource_templates]
                    },
                }
            )
            return
        if method == "resources/read":
            params = message.get("params") or {}
            uri = params.get("uri")
            item = next(
                (
                    entry
                    for entry in resources
                    if str(entry.get("uri")) == str(uri)
                    or (
                        entry.get("uriTemplate")
                        and str(uri).startswith(str(entry.get("uriTemplate")).split("{")[0])
                    )
                ),
                None,
            )
            if item is None:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32002,
                            "message": f"resource not found: {uri}",
                        },
                    }
                )
                return
            mode = str(item.get("callMode", "echo"))
            if mode == "slow" or item.get("slow"):
                time.sleep(2.0)
            if mode == "rpc_error" or item.get("error"):
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32000,
                            "message": "resource rpc boom",
                        },
                    }
                )
                return
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"contents": resource_contents(item)},
                }
            )
            return
        if method == "prompts/list":
            has_cursor = bool((message.get("params") or {}).get("cursor"))
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "prompts": (
                            []
                            if has_cursor
                            else [
                                {
                                    key: value
                                    for key, value in item.items()
                                    if key not in {"messages", "text", "slow", "callMode", "error"}
                                }
                                for item in prompts
                            ]
                        )
                    },
                }
            )
            return
        if method == "prompts/get":
            params = message.get("params") or {}
            name = params.get("name")
            arguments = params.get("arguments")
            item = next(
                (entry for entry in prompts if str(entry.get("name")) == str(name)),
                None,
            )
            if item is None:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32002,
                            "message": f"prompt not found: {name}",
                        },
                    }
                )
                return
            mode = str(item.get("callMode", "echo"))
            if mode == "slow" or item.get("slow"):
                time.sleep(2.0)
            if mode == "rpc_error" or item.get("error"):
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {
                            "code": -32000,
                            "message": "prompt rpc boom",
                        },
                    }
                )
                return
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": prompt_result(item, arguments),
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
