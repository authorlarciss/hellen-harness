"""HTTP responder: OpenAI-совместимый `/chat/completions`.

Рантайм не знает провайдера: URL, модель и ключ — конфиг. Prompt уже собран
ролью/историей, поэтому уходит одним user-сообщением.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    ResponderError,
    ResponderReply,
    StreamChunk,
    TokenUsage,
    ToolCall,
)


def _content(message: dict[str, Any]) -> str:
    value = message.get("content")
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [
            part.get("text", "")
            for part in value
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "".join(parts).strip()
    return ""


def _parse_arguments(raw: object) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if raw is None:
        return {}
    if not isinstance(raw, str):
        raise ResponderError("http responder tool arguments must be JSON string")
    if not raw.strip():
        return {}
    try:
        parsed: Any = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ResponderError("http responder returned bad tool arguments JSON") from error
    if not isinstance(parsed, dict):
        raise ResponderError("http responder tool arguments must be an object")
    return parsed


def _tool_calls(message: dict[str, Any]) -> tuple[ToolCall, ...]:
    raw = message.get("tool_calls")
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ResponderError("http responder tool_calls must be a list")
    calls: list[ToolCall] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ResponderError("http responder returned bad tool_call")
        call_id = item.get("id")
        function = item.get("function")
        if not isinstance(call_id, str) or not call_id.strip():
            call_id = f"call_{index}"
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise ResponderError("http responder tool_call lacks function name")
        calls.append(
            ToolCall(
                id=call_id,
                name=function["name"],
                arguments=_parse_arguments(function.get("arguments")),
            )
        )
    return tuple(calls)


def _tool_result_content(result: Any) -> str:
    return json.dumps(
        {"ok": result.ok, "output": result.output, "error": result.error},
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


@dataclass(frozen=True, slots=True)
class HttpResponder:
    """POST в OpenAI-совместимый endpoint; ответ — message.content."""

    url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout: float = 60.0

    def __post_init__(self) -> None:
        parsed = urlsplit(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"responder url must be http(s), got {self.url!r}")
        if not self.model.strip():
            raise ValueError("responder model must be non-empty")
        if self.timeout <= 0:
            raise ValueError("responder timeout must be positive")
        if self.api_key is not None and not self.api_key.strip():
            raise ValueError("responder api_key must be non-empty or None")

    async def respond(self, request: ChatRequest) -> ResponderReply:
        return await asyncio.to_thread(self._respond, request)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """Читать OpenAI SSE `delta.content`/`delta.tool_calls`."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | BaseException | None] = asyncio.Queue()

        def emit(item: str | BaseException | None) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def worker() -> None:
            try:
                with urlopen(  # noqa: S310
                    self._request(request, stream=True), timeout=self.timeout
                ) as response:
                    for raw in response:
                        emit(raw.decode("utf-8", "replace"))
                emit(None)
            except BaseException as error:  # noqa: BLE001 - переносим в loop
                emit(error)

        task = asyncio.create_task(asyncio.to_thread(worker))
        tool_parts: dict[int, dict[str, Any]] = {}
        last_usage: TokenUsage | None = None
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise _as_responder_error(item) from item
                line = item.strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    payload: Any = json.loads(data)
                except json.JSONDecodeError as error:
                    raise ResponderError("http responder returned bad SSE json") from error
                if not isinstance(payload, dict):
                    raise ResponderError("http responder returned non-object SSE")
                if payload.get("error"):
                    raise ResponderError(f"http responder stream error: {payload['error']}")
                choices = payload.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                first = choices[0]
                if not isinstance(first, dict):
                    continue
                delta = first.get("delta")
                if not isinstance(delta, dict):
                    continue
                content = delta.get("content")
                text = ""
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    text = "".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                usage = _usage(payload.get("usage"))
                if usage is not None:
                    last_usage = usage
                if text:
                    yield StreamChunk(text=text)
                raw_calls = delta.get("tool_calls")
                if isinstance(raw_calls, list):
                    for raw_call in raw_calls:
                        if not isinstance(raw_call, dict):
                            raise ResponderError("http responder returned bad stream tool_call")
                        index_raw = raw_call.get("index", len(tool_parts))
                        if isinstance(index_raw, bool) or not isinstance(index_raw, int):
                            raise ResponderError(
                                "http responder stream tool_call index must be int"
                            )
                        entry = tool_parts.setdefault(
                            index_raw,
                            {"id": "", "name": "", "arguments": ""},
                        )
                        if isinstance(raw_call.get("id"), str) and raw_call["id"].strip():
                            entry["id"] = raw_call["id"]
                        function = raw_call.get("function")
                        if isinstance(function, dict):
                            if isinstance(function.get("name"), str) and function["name"].strip():
                                entry["name"] = function["name"]
                            if isinstance(function.get("arguments"), str):
                                entry["arguments"] += function["arguments"]
        finally:
            await task

        if tool_parts:
            parsed_calls: list[ToolCall] = []
            for index in sorted(tool_parts):
                entry = tool_parts[index]
                if not entry["name"]:
                    raise ResponderError("http responder stream tool_call lacks function name")
                parsed_calls.append(
                    ToolCall(
                        id=entry["id"] or f"call_{index}",
                        name=entry["name"],
                        arguments=_parse_arguments(entry["arguments"]),
                    )
                )
            yield StreamChunk(tool_calls=tuple(parsed_calls), usage=last_usage)
        elif last_usage is not None:
            yield StreamChunk(usage=last_usage)

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [{"role": "user", "content": request.prompt}]
        if request.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(
                                    call.arguments,
                                    ensure_ascii=False,
                                    sort_keys=True,
                                    default=str,
                                ),
                            },
                        }
                        for call in request.tool_calls
                    ],
                }
            )
        for result in request.tool_results:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": result.call_id or result.name,
                    "content": _tool_result_content(result),
                }
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.input_schema,
                    },
                }
                for spec in request.tools
            ]
        if stream:
            payload["stream"] = True
        return payload

    def _request(self, request: ChatRequest, *, stream: bool = False) -> Request:
        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return Request(
            self.url,
            data=json.dumps(self._payload(request, stream=stream), ensure_ascii=False).encode(),
            headers=headers,
            method="POST",
        )

    def _respond(self, request: ChatRequest) -> ResponderReply:
        http_request = self._request(request)
        try:
            with urlopen(http_request, timeout=self.timeout) as response:  # noqa: S310
                raw = response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            raise ResponderError(f"http responder {error.code}: {detail}") from error
        except URLError as error:
            raise ResponderError(f"http responder unavailable: {error.reason}") from error
        except TimeoutError as error:
            raise ResponderError(f"http responder timeout after {self.timeout}s") from error

        try:
            data: Any = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ResponderError("http responder returned invalid JSON") from error
        if not isinstance(data, dict):
            raise ResponderError("http responder returned non-object JSON")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ResponderError("http responder returned no choices")
        first = choices[0]
        if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
            raise ResponderError("http responder returned bad choice")
        text = _content(first["message"])
        calls = _tool_calls(first["message"])
        if not text and not calls:
            raise ResponderError("http responder returned empty content")
        return ResponderReply(text=text, usage=_usage(data.get("usage")), tool_calls=calls)


def _usage(value: Any) -> TokenUsage | None:
    if not isinstance(value, dict):
        return None
    try:
        return TokenUsage(
            prompt_tokens=int(value["prompt_tokens"]),
            completion_tokens=int(value["completion_tokens"]),
            total_tokens=int(value["total_tokens"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ResponderError("http responder returned bad usage") from error


def _as_responder_error(error: BaseException) -> ResponderError:
    if isinstance(error, ResponderError):
        return error
    if isinstance(error, HTTPError):
        detail = error.read().decode("utf-8", "replace")[:500]
        return ResponderError(f"http responder {error.code}: {detail}")
    if isinstance(error, URLError):
        return ResponderError(f"http responder unavailable: {error.reason}")
    if isinstance(error, TimeoutError):
        return ResponderError("http responder timeout")
    return ResponderError(str(error))


__all__ = ["HttpResponder"]
