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
        """Читать OpenAI SSE `delta.content` по мере прихода."""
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
                if text or usage is not None:
                    yield StreamChunk(text=text, usage=usage)
        finally:
            await task

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": request.prompt}],
        }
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
        if not text:
            raise ResponderError("http responder returned empty content")
        return ResponderReply(text=text, usage=_usage(data.get("usage")))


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
