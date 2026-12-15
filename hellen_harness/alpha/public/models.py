"""Контракт model plugin: манифест, профиль и встроенный echo provider."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from hellen_harness.alpha.public.chat import ChatRequest, ResponderReply, StreamChunk
from hellen_harness.alpha.public.usage import TokenUsage

#: Версия model ABI и диапазон, который понимает harness.
MODEL_CONTRACT = "1"
MODEL_CONTRACT_RANGE = ">=1,<2"

#: Entry point group для model plugins.
MODEL_ENTRY_GROUP = "hellen.model"

_MODEL_ID_RE = re.compile(r"[a-z][a-z0-9_.-]*")


def _validate_id(value: str, *, what: str) -> None:
    if not isinstance(value, str) or _MODEL_ID_RE.fullmatch(value) is None:
        raise ValueError(f"{what} must be a lower-case id, got {value!r}")


def _validate_capabilities(capabilities: tuple[str, ...]) -> tuple[str, ...]:
    normalized = tuple(capabilities)
    for capability in normalized:
        if not isinstance(capability, str) or not capability.strip():
            raise ValueError(f"invalid model capability {capability!r}")
    if len(set(normalized)) != len(normalized):
        raise ValueError("duplicate model capability")
    return normalized


class ModelCapability:
    """Стандартные capability-имена (открытый набор строк)."""

    CHAT = "chat"
    STREAM = "stream"
    TOOLS = "tools"
    VISION = "vision"
    USAGE = "usage"
    REASONING = "reasoning"


@dataclass(frozen=True, slots=True)
class ModelManifest:
    """Манифест model provider/model.

    Метаданные провайдера и модели; секреты/credential_ref сюда не входят.
    """

    provider_id: str
    model: str
    capabilities: tuple[str, ...] = ()
    context_window: int = 8192
    max_output: int = 1024
    tools: bool = False
    vision: bool = False
    usage: bool = False
    tokenizer: str | None = None
    requires_contract: str = MODEL_CONTRACT_RANGE
    version: str = "1"
    description: str = ""

    def __post_init__(self) -> None:
        _validate_id(self.provider_id, what="model provider_id")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model name must be non-empty")
        object.__setattr__(self, "capabilities", _validate_capabilities(self.capabilities))
        for name, value in (
            ("context_window", self.context_window),
            ("max_output", self.max_output),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"model {name} must be a positive integer")
        if self.max_output > self.context_window:
            raise ValueError("model max_output cannot exceed context_window")
        for name, value in (
            ("tools", self.tools),
            ("vision", self.vision),
            ("usage", self.usage),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"model {name} must be bool")
        if self.tokenizer is not None and (
            not isinstance(self.tokenizer, str) or not self.tokenizer.strip()
        ):
            raise ValueError("model tokenizer must be non-empty or None")
        if not isinstance(self.requires_contract, str) or not self.requires_contract.strip():
            raise ValueError("model requires_contract must be non-empty")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("model version must be non-empty")
        if not isinstance(self.description, str):
            raise ValueError("model description must be a string")

    @property
    def key(self) -> str:
        return f"{self.provider_id}/{self.model}"

    @property
    def profile(self) -> ModelProfile:
        return ModelProfile.from_manifest(self)


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Публичные metadata модели: то, что можно показать профилю/UI.

    Секреты и credential_ref сюда не входят.
    """

    provider_id: str
    model: str
    capabilities: tuple[str, ...] = ()
    context_window: int = 8192
    max_output: int = 1024
    tools: bool = False
    vision: bool = False
    usage: bool = False
    tokenizer: str | None = None

    def __post_init__(self) -> None:
        _validate_id(self.provider_id, what="model profile provider_id")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model profile model must be non-empty")
        object.__setattr__(self, "capabilities", _validate_capabilities(self.capabilities))

    @classmethod
    def from_manifest(cls, manifest: ModelManifest) -> ModelProfile:
        return cls(
            provider_id=manifest.provider_id,
            model=manifest.model,
            capabilities=manifest.capabilities,
            context_window=manifest.context_window,
            max_output=manifest.max_output,
            tools=manifest.tools,
            vision=manifest.vision,
            usage=manifest.usage,
            tokenizer=manifest.tokenizer,
        )

    @property
    def provider(self) -> str:
        return self.provider_id


class ModelNotFoundError(LookupError):
    """Model provider/model не найден в registry."""


class ModelNotExecutableError(RuntimeError):
    """Манифест найден, но provider handler не зарегистрирован."""


@runtime_checkable
class IModelProvider(Protocol):
    """Контракт model provider plugin.

    Возвращает существующий `ResponderReply`/`StreamChunk`; новые
    response DTO не вводятся.
    """

    @property
    def manifest(self) -> ModelManifest: ...

    async def complete(self, request: ChatRequest) -> ResponderReply: ...

    def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]: ...

    def count_tokens(self, text: str) -> int | None: ...


@dataclass(frozen=True, slots=True)
class EchoModelProvider:
    """Встроенный детерминированный provider для тестов и echo-цикла."""

    manifest: ModelManifest = field(
        default_factory=lambda: ModelManifest(
            provider_id="echo",
            model="echo-1",
            capabilities=("chat", "stream", "usage"),
            context_window=8192,
            max_output=1024,
            tools=False,
            vision=False,
            usage=True,
            tokenizer="whitespace",
            description="Deterministic echo model provider",
        )
    )

    async def complete(self, request: ChatRequest) -> ResponderReply:
        text = f"echo: {request.user_turn.text}"
        prompt_tokens = self.count_tokens(request.user_turn.text) or 0
        completion_tokens = self.count_tokens(text) or 0
        usage = (
            TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            )
            if self.manifest.usage
            else None
        )
        return ResponderReply(text=text, usage=usage)

    async def respond(self, request: ChatRequest) -> ResponderReply:
        return await self.complete(request)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        reply = await self.complete(request)
        yield StreamChunk(text=reply.text, usage=reply.usage)

    def count_tokens(self, text: str) -> int | None:
        if self.manifest.tokenizer is None:
            return None
        return len(text.split())


__all__ = [
    "EchoModelProvider",
    "IModelProvider",
    "MODEL_CONTRACT",
    "MODEL_CONTRACT_RANGE",
    "MODEL_ENTRY_GROUP",
    "ModelCapability",
    "ModelManifest",
    "ModelNotFoundError",
    "ModelNotExecutableError",
    "ModelProfile",
]
