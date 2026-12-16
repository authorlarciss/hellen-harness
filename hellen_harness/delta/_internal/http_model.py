"""HttpModelProvider: production IModelProvider поверх HttpResponder."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from hellen_storage.psi.contracts.alpha import IBlobStore

from hellen_harness.delta._internal.http import HttpResponder
from hellen_harness.psi.contracts.alpha import (
    ChatRequest,
    IModelProvider,
    ModelManifest,
    ResponderReply,
    StreamChunk,
)


@dataclass(frozen=True, slots=True)
class HttpModelProvider:
    """OpenAI-compatible HTTP model provider.

    URL/model/api_key/timeout остаются в адаптере; manifest и repr не
    содержат секретов.
    """

    url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout: float = 60.0
    provider_id: str = "http"
    capabilities: tuple[str, ...] = ("chat", "stream", "usage")
    context_window: int = 8192
    max_output: int = 1024
    tokenizer: str | None = "heuristic"
    usage: bool = True
    tools: bool = True
    blob_store: IBlobStore | None = None
    vision: bool = False
    _responder: HttpResponder = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.vision, bool):
            raise ValueError("model vision flag must be bool")
        responder = HttpResponder(
            url=self.url,
            model=self.model,
            api_key=self.api_key,
            timeout=self.timeout,
            blob_store=self.blob_store,
        )
        object.__setattr__(self, "_responder", responder)
        # Валидируем manifest сразу, чтобы ошибки конфигурации были на границе.
        _ = self.manifest

    @property
    def manifest(self) -> ModelManifest:
        return ModelManifest(
            provider_id=self.provider_id,
            model=self.model,
            capabilities=self.capabilities,
            context_window=self.context_window,
            max_output=self.max_output,
            tools=self.tools,
            vision=self.vision or self.blob_store is not None,
            usage=self.usage,
            tokenizer=self.tokenizer,
            description="OpenAI-compatible HTTP model provider",
        )

    async def complete(self, request: ChatRequest) -> ResponderReply:
        return await self._responder.respond(request)

    async def respond(self, request: ChatRequest) -> ResponderReply:
        return await self.complete(request)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        async for chunk in self._responder.stream(request):
            yield chunk

    def count_tokens(self, text: str) -> int | None:
        if self.manifest.tokenizer is None:
            return None
        if not text:
            return 0
        # Conservative heuristic: ~4 chars/token; exact tokenizer живёт у plugin.
        return max(1, (len(text) + 3) // 4)


#: Явная проверка соответствия контракту для импортёров.
_: type[IModelProvider] = HttpModelProvider

__all__ = ["HttpModelProvider"]
