"""HTTP responder: OpenAI-совместимый `/chat/completions`.

Рантайм не знает провайдера: URL, модель и ключ — конфиг. Prompt уже собран
ролью/историей, поэтому уходит одним user-сообщением.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from hellen_storage.psi.contracts.alpha import IBlobStore

from hellen_harness.psi.contracts.alpha import (
    BlobRefBlock,
    ChatRequest,
    ResponderError,
    ResponderReply,
    StreamChunk,
    TextBlock,
    TokenUsage,
    ToolCall,
    extract_tool_description,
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


_OPENAI_TOOL_NAME_RE = re.compile(r"[^A-Za-z0-9_-]")
_OPENAI_TOOL_NAME_MAX = 64


def _safe_tool_alias(name: str, used: dict[str, str]) -> str:
    """Стабильный OpenAI-safe alias для canonical tool name."""
    cleaned = _OPENAI_TOOL_NAME_RE.sub("_", name).strip("_") or "tool"
    candidate = cleaned[:_OPENAI_TOOL_NAME_MAX]
    if candidate not in used or used[candidate] == name:
        return candidate
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    prefix = cleaned[: _OPENAI_TOOL_NAME_MAX - 9].rstrip("_") or "tool"
    candidate = f"{prefix}_{digest}"
    counter = 1
    while candidate in used and used[candidate] != name:
        suffix = f"_{digest}_{counter}"
        candidate = f"{prefix[: _OPENAI_TOOL_NAME_MAX - len(suffix)]}{suffix}"
        counter += 1
    return candidate


def _tool_aliases(request: ChatRequest) -> tuple[dict[str, str], dict[str, str]]:
    """canonical→alias и alias→canonical, стабильные в рамках request."""
    forward: dict[str, str] = {}
    reverse: dict[str, str] = {}
    names: list[str] = []
    for spec in request.tools:
        names.append(spec.name)
    for call in request.tool_calls:
        names.append(call.name)
    for result in request.tool_results:
        if result.name:
            names.append(result.name)
    for name in names:
        if name in forward:
            continue
        alias = _safe_tool_alias(name, reverse)
        forward[name] = alias
        reverse[alias] = name
    return forward, reverse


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


def _tool_calls(
    message: dict[str, Any],
    alias_to_canonical: dict[str, str] | None = None,
) -> tuple[ToolCall, ...]:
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
        name = function["name"]
        if alias_to_canonical is not None:
            name = alias_to_canonical.get(name, name)
        arguments, description = extract_tool_description(
            _parse_arguments(function.get("arguments"))
        )
        if description is None:
            raw_description = item.get("description")
            if not isinstance(raw_description, str):
                raw_description = function.get("description")
            if isinstance(raw_description, str):
                description = raw_description
        calls.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=arguments,
                description=description,
            )
        )
    return tuple(calls)


def _tool_result_content(result: Any) -> str:
    return json.dumps(
        {
            "ok": result.ok,
            "output": result.output,
            "error": result.error,
            "status": result.status.value,
            "error_code": result.error_code,
        },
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
    blob_store: IBlobStore | None = None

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
        if self.blob_store is not None and not all(
            callable(getattr(self.blob_store, method, None)) for method in ("stat", "get")
        ):
            raise ValueError("responder blob_store must provide stat/get")

    async def respond(self, request: ChatRequest) -> ResponderReply:
        payload = await self._build_payload(request, stream=False)
        return await asyncio.to_thread(self._respond, request, payload)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """Читать OpenAI SSE `delta.content`/`delta.tool_calls`."""
        request_payload = await self._build_payload(request, stream=True)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | BaseException | None] = asyncio.Queue()

        def emit(item: str | BaseException | None) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def worker() -> None:
            try:
                with urlopen(  # noqa: S310
                    self._request(request_payload), timeout=self.timeout
                ) as response:
                    for raw in response:
                        emit(raw.decode("utf-8", "replace"))
                emit(None)
            except BaseException as error:  # noqa: BLE001 - переносим в loop
                emit(error)

        task = asyncio.create_task(asyncio.to_thread(worker))
        _, alias_to_canonical = _tool_aliases(request)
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
                            {"id": "", "name": "", "arguments": "", "description": ""},
                        )
                        if isinstance(raw_call.get("id"), str) and raw_call["id"].strip():
                            entry["id"] = raw_call["id"]
                        if isinstance(raw_call.get("description"), str):
                            entry["description"] = raw_call["description"]
                        function = raw_call.get("function")
                        if isinstance(function, dict):
                            if isinstance(function.get("name"), str) and function["name"].strip():
                                entry["name"] = function["name"]
                            if isinstance(function.get("description"), str):
                                entry["description"] = function["description"]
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
                arguments, description = extract_tool_description(
                    _parse_arguments(entry["arguments"])
                )
                if description is None and entry.get("description"):
                    description = entry["description"]
                parsed_calls.append(
                    ToolCall(
                        id=entry["id"] or f"call_{index}",
                        name=alias_to_canonical.get(entry["name"], entry["name"]),
                        arguments=arguments,
                        description=description,
                    )
                )
            yield StreamChunk(tool_calls=tuple(parsed_calls), usage=last_usage)
        elif last_usage is not None:
            yield StreamChunk(usage=last_usage)

    async def _load_blob(self, block: BlobRefBlock) -> tuple[bytes, str]:
        if self.blob_store is None:
            raise ResponderError("http responder vision requires blob_store")
        ref = block.blob_ref
        stat = await self.blob_store.stat(ref.sha256)
        if stat is None:
            raise ResponderError(f"http responder vision blob {ref.sha256!r} not found")
        if stat.sha256 != ref.sha256 or stat.media_type != ref.media_type or stat.size != ref.size:
            raise ResponderError(
                f"http responder vision blob metadata integrity mismatch for {ref.sha256!r}"
            )
        data = await self.blob_store.get(ref.sha256)
        if data is None:
            raise ResponderError(f"http responder vision blob {ref.sha256!r} has no bytes")
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ResponderError("http responder vision blob bytes are invalid")
        payload = bytes(data)
        if hashlib.sha256(payload).hexdigest() != ref.sha256:
            raise ResponderError("http responder vision blob integrity check failed")
        if len(payload) != stat.size:
            raise ResponderError("http responder vision blob integrity size mismatch")
        return payload, stat.media_type

    async def _user_content(self, request: ChatRequest) -> str | list[dict[str, Any]]:
        blocks = tuple(request.blocks or request.content)
        has_image = any(isinstance(block, BlobRefBlock) for block in blocks)
        if not has_image:
            return request.prompt
        parts: list[dict[str, Any]] = []
        has_text = False
        for block in blocks:
            if isinstance(block, TextBlock):
                parts.append({"type": "text", "text": block.text})
                has_text = True
            elif isinstance(block, BlobRefBlock):
                data, media_type = await self._load_blob(block)
                encoded = base64.b64encode(data).decode("ascii")
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{encoded}"},
                    }
                )
        if not has_text and request.prompt.strip():
            parts.insert(0, {"type": "text", "text": request.prompt})
        return parts

    async def _build_payload(
        self,
        request: ChatRequest,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        content = await self._user_content(request)
        return self._payload_with_content(request, content, stream=stream)

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        if any(isinstance(block, BlobRefBlock) for block in request.blocks):
            raise ResponderError("http responder vision payload requires async build")
        return self._payload_with_content(request, request.prompt, stream=stream)

    def _payload_with_content(
        self,
        request: ChatRequest,
        content: str | list[dict[str, Any]],
        *,
        stream: bool,
    ) -> dict[str, Any]:
        canonical_to_alias, _ = _tool_aliases(request)
        messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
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
                                "name": canonical_to_alias.get(call.name, call.name),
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
            call_id = result.call_id
            if not call_id:
                call_id = next(
                    (call.id for call in request.tool_calls if call.name == result.name),
                    result.name,
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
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
                        "name": canonical_to_alias.get(spec.name, spec.name),
                        "description": spec.description,
                        "parameters": spec.input_schema,
                    },
                }
                for spec in request.tools
            ]
        if stream:
            payload["stream"] = True
        return payload

    def _request(self, payload: dict[str, Any]) -> Request:
        headers = {"Content-Type": "application/json"}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers=headers,
            method="POST",
        )

    def _respond(self, request: ChatRequest, payload: dict[str, Any]) -> ResponderReply:
        http_request = self._request(payload)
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
        _, alias_to_canonical = _tool_aliases(request)
        calls = _tool_calls(first["message"], alias_to_canonical)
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
