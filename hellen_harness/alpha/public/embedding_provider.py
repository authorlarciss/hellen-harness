"""Embedding provider contract and deterministic hash fallback (ADR-0016).

First slice: DTOs, async provider protocol, deterministic non-semantic hash
provider for tests/fallback, and an optional in-memory registry/resolver.
No real model dependencies or HTTP adapters live here.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

HASH_PROVIDER_ID = "hellen.hash"
HASH_MODEL_ID = "hash"
HASH_MODEL_KEY = "hellen.hash@1"
HASH_DIMENSION = 64
DEFAULT_HASH_DIMENSION = HASH_DIMENSION
DEFAULT_MAX_TOKENS = 8192
DEFAULT_BATCH = 32

_DTYPE_VALUES = frozenset({"float32", "float16", "int8", "sparse"})
_MODALITY_VALUES = frozenset({"text", "image", "audio", "video", "multimodal"})


class EmbeddingError(ValueError):
    """Base error for embedding provider contract validation."""


class EmbeddingValidationError(EmbeddingError):
    """Invalid embedding spec/request/batch/result."""


class EmbeddingModelMismatchError(EmbeddingValidationError):
    """Requested model key does not match the provider model."""


class EmbeddingProviderNotFoundError(LookupError):
    """No embedding provider registered/resolved for model_key."""

    code = "embedding_provider_not_found"


def _validate_id(value: Any, *, what: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise EmbeddingValidationError(f"{what} must be a non-empty trimmed string")
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value
    ):
        raise EmbeddingValidationError(f"{what} must not contain whitespace or control characters")
    return value


def _validate_positive_int(value: Any, *, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise EmbeddingValidationError(f"{what} must be a positive integer")
    return value


def _validate_text(value: Any, *, what: str = "embedding text") -> str:
    if not isinstance(value, str):
        raise EmbeddingValidationError(f"{what} must be a string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise EmbeddingValidationError(f"{what} must be valid UTF-8") from error
    return value


def _validate_modality(value: Any) -> str:
    text = _validate_id(value, what="modality").lower()
    if text not in _MODALITY_VALUES:
        raise EmbeddingValidationError(
            f"unsupported embedding modality {value!r}; expected one of {sorted(_MODALITY_VALUES)}"
        )
    return text


def _validate_dtype(value: Any) -> str:
    text = _validate_id(value, what="dtype").lower()
    if text not in _DTYPE_VALUES:
        raise EmbeddingValidationError(
            f"unsupported embedding dtype {value!r}; expected one of {sorted(_DTYPE_VALUES)}"
        )
    return text


@dataclass(frozen=True, slots=True)
class EmbeddingModelSpec:
    """Metadata contract for an embedding model/provider (ADR-0016)."""

    provider_id: str
    model_id: str
    model_key: str
    modality: str = "text"
    dimension: int = HASH_DIMENSION
    dtype: str = "float32"
    normalized: bool = True
    max_tokens: int = DEFAULT_MAX_TOKENS
    batch: int = DEFAULT_BATCH

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "provider_id",
            _validate_id(self.provider_id, what="provider_id"),
        )
        object.__setattr__(
            self,
            "model_id",
            _validate_id(self.model_id, what="model_id/model"),
        )
        object.__setattr__(
            self,
            "model_key",
            _validate_id(self.model_key, what="model_key/model"),
        )
        object.__setattr__(self, "modality", _validate_modality(self.modality))
        object.__setattr__(
            self,
            "dimension",
            _validate_positive_int(self.dimension, what="embedding dimension"),
        )
        object.__setattr__(self, "dtype", _validate_dtype(self.dtype))
        if not isinstance(self.normalized, bool):
            raise EmbeddingValidationError("embedding normalized must be a boolean")
        object.__setattr__(
            self,
            "max_tokens",
            _validate_positive_int(self.max_tokens, what="max_tokens"),
        )
        object.__setattr__(
            self,
            "batch",
            _validate_positive_int(self.batch, what="batch"),
        )

    @property
    def key(self) -> str:
        return self.model_key

    @property
    def model(self) -> str:
        return self.model_id

    @property
    def provider(self) -> str:
        return self.provider_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "model_key": self.model_key,
            "modality": self.modality,
            "dimension": self.dimension,
            "dtype": self.dtype,
            "normalized": self.normalized,
            "max_tokens": self.max_tokens,
            "batch": self.batch,
        }


@dataclass(frozen=True, slots=True)
class EmbeddingRequest:
    """One embedding request (texts + optional target model/modality)."""

    texts: tuple[str, ...] = ()
    model_key: str | None = None
    modality: str | None = None
    text: str | None = None

    def __post_init__(self) -> None:
        raw_texts: Any = self.texts
        if isinstance(raw_texts, str):
            raw_texts = (raw_texts,)
        if raw_texts is None:
            raw_texts = ()
        try:
            values = tuple(raw_texts)
        except TypeError as error:
            raise EmbeddingValidationError(
                "embedding texts must be a sequence of strings"
            ) from error
        if self.text is not None:
            single = _validate_text(self.text)
            if not values:
                values = (single,)
            elif single not in values:
                raise EmbeddingValidationError("embedding request text conflicts with texts")
        object.__setattr__(
            self,
            "texts",
            tuple(_validate_text(item) for item in values),
        )
        if self.model_key is not None:
            object.__setattr__(
                self,
                "model_key",
                _validate_id(self.model_key, what="model_key/model"),
            )
        if self.modality is not None:
            object.__setattr__(self, "modality", _validate_modality(self.modality))

    @property
    def empty(self) -> bool:
        return not self.texts

    def __len__(self) -> int:
        return len(self.texts)

    def __iter__(self) -> Iterator[str]:
        return iter(self.texts)

    def batches(self, batch_size: int | None = None) -> tuple[EmbeddingBatch, ...]:
        size = _validate_positive_int(
            DEFAULT_BATCH if batch_size is None else batch_size,
            what="batch size",
        )
        return tuple(
            EmbeddingBatch(
                texts=self.texts[offset : offset + size],
                model_key=self.model_key,
                start=offset,
                modality=self.modality,
            )
            for offset in range(0, len(self.texts), size)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "texts": list(self.texts),
            "model_key": self.model_key,
            "modality": self.modality,
        }


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    """A bounded slice of texts for one embedding batch call."""

    texts: tuple[str, ...] = ()
    model_key: str | None = None
    start: int = 0
    modality: str | None = None
    text: str | None = None

    def __post_init__(self) -> None:
        raw_texts: Any = self.texts
        if isinstance(raw_texts, str):
            raw_texts = (raw_texts,)
        if raw_texts is None:
            raw_texts = ()
        try:
            values = tuple(raw_texts)
        except TypeError as error:
            raise EmbeddingValidationError(
                "embedding batch texts must be a sequence of strings"
            ) from error
        if self.text is not None:
            single = _validate_text(self.text)
            if not values:
                values = (single,)
            elif single not in values:
                raise EmbeddingValidationError("embedding batch text conflicts with texts")
        if isinstance(self.start, bool) or not isinstance(self.start, int) or self.start < 0:
            raise EmbeddingValidationError("embedding batch start must be a non-negative integer")
        object.__setattr__(
            self,
            "texts",
            tuple(_validate_text(item) for item in values),
        )
        if self.model_key is not None:
            object.__setattr__(
                self,
                "model_key",
                _validate_id(self.model_key, what="model_key/model"),
            )
        if self.modality is not None:
            object.__setattr__(self, "modality", _validate_modality(self.modality))

    @property
    def empty(self) -> bool:
        return not self.texts

    @property
    def end(self) -> int:
        return self.start + len(self.texts)

    def __len__(self) -> int:
        return len(self.texts)

    def __iter__(self) -> Iterator[str]:
        return iter(self.texts)

    def to_request(self) -> EmbeddingRequest:
        return EmbeddingRequest(
            texts=self.texts,
            model_key=self.model_key,
            modality=self.modality,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "texts": list(self.texts),
            "model_key": self.model_key,
            "modality": self.modality,
            "start": self.start,
        }


def _validate_vector(values: Any, *, dimension: int, normalized: bool) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise EmbeddingValidationError("embedding vector must be a sequence of numbers")
    if len(values) != dimension:
        raise EmbeddingValidationError(
            f"embedding vector dimension mismatch: {len(values)} != {dimension}"
        )
    vector: list[float] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EmbeddingValidationError(
                f"embedding vector value at {index} must be a finite number"
            )
        number = float(value)
        if not math.isfinite(number):
            raise EmbeddingValidationError(f"embedding vector value at {index} must be finite")
        vector.append(number)
    if normalized and vector:
        norm = math.sqrt(sum(item * item for item in vector))
        if not math.isfinite(norm) or norm <= 0.0:
            raise EmbeddingValidationError("normalized embedding vector must be non-zero")
        if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise EmbeddingValidationError(f"embedding vector must be normalized (norm={norm:.6f})")
    return tuple(vector)


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Embedding vectors returned for a request/batch."""

    model_key: str
    dimension: int
    vectors: tuple[tuple[float, ...], ...]
    provider_id: str = ""
    model_id: str = ""
    modality: str = "text"
    dtype: str = "float32"
    normalized: bool = True
    max_tokens: int = DEFAULT_MAX_TOKENS
    batch: int = DEFAULT_BATCH
    model_spec: EmbeddingModelSpec | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "model_key",
            _validate_id(self.model_key, what="model_key/model"),
        )
        object.__setattr__(
            self,
            "dimension",
            _validate_positive_int(self.dimension, what="embedding dimension"),
        )
        if self.provider_id:
            object.__setattr__(
                self,
                "provider_id",
                _validate_id(self.provider_id, what="provider_id"),
            )
        object.__setattr__(self, "modality", _validate_modality(self.modality))
        object.__setattr__(self, "dtype", _validate_dtype(self.dtype))
        if not isinstance(self.normalized, bool):
            raise EmbeddingValidationError("embedding normalized must be a boolean")
        object.__setattr__(
            self,
            "max_tokens",
            _validate_positive_int(self.max_tokens, what="max_tokens"),
        )
        object.__setattr__(
            self,
            "batch",
            _validate_positive_int(self.batch, what="batch"),
        )
        if self.model_spec is not None:
            if not isinstance(self.model_spec, EmbeddingModelSpec):
                raise EmbeddingValidationError("model_spec must be EmbeddingModelSpec or None")
            if (
                self.model_spec.model_key != self.model_key
                or self.model_spec.dimension != self.dimension
            ):
                raise EmbeddingValidationError(
                    "EmbeddingResult model_spec conflicts with model_key/dimension"
                )
        if isinstance(self.vectors, (str, bytes)) or not isinstance(self.vectors, Sequence):
            raise EmbeddingValidationError("embedding vectors must be a sequence")
        vectors = tuple(
            _validate_vector(
                vector,
                dimension=self.dimension,
                normalized=self.normalized,
            )
            for vector in self.vectors
        )
        object.__setattr__(self, "vectors", vectors)

    @property
    def embeddings(self) -> tuple[tuple[float, ...], ...]:
        return self.vectors

    @property
    def count(self) -> int:
        return len(self.vectors)

    @property
    def empty(self) -> bool:
        return not self.vectors

    @property
    def vector(self) -> tuple[float, ...] | None:
        return self.vectors[0] if self.vectors else None

    @property
    def spec(self) -> EmbeddingModelSpec | None:
        return self.model_spec

    @property
    def provider(self) -> str:
        return self.provider_id

    @property
    def model(self) -> str:
        return self.model_key

    def __len__(self) -> int:
        return len(self.vectors)

    def __iter__(self) -> Iterator[tuple[float, ...]]:
        return iter(self.vectors)

    def __getitem__(self, index: int) -> tuple[float, ...]:
        return self.vectors[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "dimension": self.dimension,
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "modality": self.modality,
            "dtype": self.dtype,
            "normalized": self.normalized,
            "max_tokens": self.max_tokens,
            "batch": self.batch,
            "vectors": [list(vector) for vector in self.vectors],
        }


@runtime_checkable
class IEmbeddingProvider(Protocol):
    """Async embedding provider contract (ADR-0016)."""

    @property
    def spec(self) -> EmbeddingModelSpec: ...

    async def embed(
        self,
        texts: Sequence[str],
        *,
        model_key: str | None = None,
    ) -> EmbeddingResult: ...


def _hash_vector(text: str, spec: EmbeddingModelSpec) -> tuple[float, ...]:
    seed = f"{spec.model_key}\x00{text}".encode()
    needed = spec.dimension * 4
    chunks: list[bytes] = []
    counter = 0
    while sum(len(chunk) for chunk in chunks) < needed:
        chunks.append(hashlib.sha256(seed + counter.to_bytes(8, "big", signed=False)).digest())
        counter += 1
    raw = b"".join(chunks)[:needed]
    values: list[float] = []
    for index in range(spec.dimension):
        unsigned = int.from_bytes(raw[index * 4 : index * 4 + 4], "little")
        values.append((unsigned / 0xFFFFFFFF) * 2.0 - 1.0)
    if spec.normalized:
        norm = math.sqrt(sum(value * value for value in values))
        if norm <= 0.0 or not math.isfinite(norm):
            values[0] = 1.0
            norm = 1.0
        values = [value / norm for value in values]
    return tuple(float(value) for value in values)


class HashEmbeddingProvider:
    """Deterministic, non-semantic hash embeddings for tests/fallback.

    Vectors are stable across processes for the same model_key/text and are
    L2-normalized when ``spec.normalized`` is True.  They have no semantic
    meaning and must not be used for production relevance.
    """

    def __init__(
        self,
        dimension: int = HASH_DIMENSION,
        *,
        normalized: bool = True,
        spec: EmbeddingModelSpec | None = None,
        provider_id: str = HASH_PROVIDER_ID,
        model_id: str = HASH_MODEL_ID,
        model_key: str = HASH_MODEL_KEY,
        modality: str = "text",
        dtype: str = "float32",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        batch: int = DEFAULT_BATCH,
    ) -> None:
        if spec is not None:
            self._spec = spec
        else:
            self._spec = EmbeddingModelSpec(
                provider_id=provider_id,
                model_id=model_id,
                model_key=model_key,
                modality=modality,
                dimension=dimension,
                dtype=dtype,
                normalized=normalized,
                max_tokens=max_tokens,
                batch=batch,
            )

    @property
    def spec(self) -> EmbeddingModelSpec:
        return self._spec

    @property
    def model_spec(self) -> EmbeddingModelSpec:
        return self._spec

    @property
    def provider_id(self) -> str:
        return self._spec.provider_id

    @property
    def model_id(self) -> str:
        return self._spec.model_id

    @property
    def model_key(self) -> str:
        return self._spec.model_key

    @property
    def modality(self) -> str:
        return self._spec.modality

    @property
    def dimension(self) -> int:
        return self._spec.dimension

    @property
    def dtype(self) -> str:
        return self._spec.dtype

    @property
    def normalized(self) -> bool:
        return self._spec.normalized

    @property
    def max_tokens(self) -> int:
        return self._spec.max_tokens

    @property
    def batch(self) -> int:
        return self._spec.batch

    def _resolve_input(
        self,
        texts: Sequence[str] | str | EmbeddingRequest | EmbeddingBatch | None,
        *,
        request: EmbeddingRequest | EmbeddingBatch | None = None,
        model_key: str | None = None,
        model: str | None = None,
    ) -> tuple[tuple[str, ...], str | None]:
        request_model: str | None = None
        if isinstance(texts, EmbeddingRequest | EmbeddingBatch):
            if request is not None:
                raise EmbeddingValidationError("pass texts or request, not both")
            request = texts
            texts = None
        if request is not None:
            if texts is not None:
                raise EmbeddingValidationError("pass texts or request, not both")
            texts = request.texts
            request_model = request.model_key
            if request.modality is not None and request.modality != self._spec.modality:
                raise EmbeddingModelMismatchError(
                    f"modality mismatch: provider supports {self._spec.modality!r}, "
                    f"requested {request.modality!r}"
                )
        if texts is None:
            texts = ()
        if isinstance(texts, str):
            values: tuple[Any, ...] = (texts,)
        else:
            if isinstance(texts, (bytes, bytearray)):
                raise EmbeddingValidationError("embedding texts must be strings, not bytes")
            try:
                values = tuple(texts)
            except TypeError as error:
                raise EmbeddingValidationError(
                    "embedding texts must be a sequence of strings"
                ) from error
        normalized_texts = tuple(_validate_text(item) for item in values)
        selected = model_key
        if model is not None:
            validated_model = _validate_id(model, what="model_key/model")
            if selected is not None and selected != validated_model:
                raise EmbeddingModelMismatchError(
                    "model_key and model refer to different embedding models"
                )
            selected = validated_model
        if selected is None:
            selected = request_model
        elif request_model is not None and selected != request_model:
            raise EmbeddingModelMismatchError("request model_key conflicts with embed model_key")
        if selected is not None:
            selected = _validate_id(selected, what="model_key/model")
            if selected != self._spec.model_key:
                raise EmbeddingModelMismatchError(
                    f"model mismatch: provider {self._spec.model_key!r} cannot serve {selected!r}"
                )
        return normalized_texts, selected

    async def embed(
        self,
        texts: Sequence[str] | str | EmbeddingRequest | EmbeddingBatch | None = None,
        *,
        model_key: str | None = None,
        model: str | None = None,
        request: EmbeddingRequest | EmbeddingBatch | None = None,
    ) -> EmbeddingResult:
        normalized_texts, _selected = self._resolve_input(
            texts,
            request=request,
            model_key=model_key,
            model=model,
        )
        vectors = tuple(_hash_vector(text, self._spec) for text in normalized_texts)
        return EmbeddingResult(
            model_key=self._spec.model_key,
            dimension=self._spec.dimension,
            vectors=vectors,
            provider_id=self._spec.provider_id,
            model_id=self._spec.model_id,
            modality=self._spec.modality,
            dtype=self._spec.dtype,
            normalized=self._spec.normalized,
            max_tokens=self._spec.max_tokens,
            batch=self._spec.batch,
            model_spec=self._spec,
        )

    async def embed_request(
        self,
        request: EmbeddingRequest,
        *,
        model_key: str | None = None,
    ) -> EmbeddingResult:
        return await self.embed(request, model_key=model_key)

    async def embed_batch(
        self,
        batch: EmbeddingBatch,
        *,
        model_key: str | None = None,
    ) -> EmbeddingResult:
        return await self.embed(batch, model_key=model_key)

    embed_many = embed_batch


class EmbeddingProviderRegistry:
    """Optional in-memory embedding provider registry keyed by model_key."""

    def __init__(
        self,
        providers: Iterable[IEmbeddingProvider] = (),
        *,
        include_hash: bool = True,
    ) -> None:
        self._providers: dict[str, IEmbeddingProvider] = {}
        if include_hash:
            self.register(HashEmbeddingProvider())
        for provider in providers:
            self.register(provider)

    @property
    def providers(self) -> tuple[IEmbeddingProvider, ...]:
        return tuple(self._providers.values())

    @property
    def model_keys(self) -> tuple[str, ...]:
        return tuple(self._providers)

    def register(self, provider: IEmbeddingProvider) -> IEmbeddingProvider:
        if not isinstance(provider, IEmbeddingProvider):
            raise EmbeddingValidationError("embedding provider must expose spec and async embed()")
        key = provider.spec.model_key
        existing = self._providers.get(key)
        if existing is not None and existing.spec != provider.spec:
            raise EmbeddingValidationError(
                f"embedding provider model_key {key!r} conflicts with an existing spec"
            )
        self._providers[key] = provider
        return provider

    def get(self, model_key: str) -> IEmbeddingProvider:
        key = _validate_id(model_key, what="model_key/model")
        provider = self._providers.get(key)
        if provider is None:
            raise EmbeddingProviderNotFoundError(
                f"embedding provider for model_key {key!r} not found"
            )
        return provider

    def resolve(self, model_key: str | None = None) -> IEmbeddingProvider:
        key = HASH_MODEL_KEY if model_key is None else model_key
        return self.get(key)

    def __contains__(self, model_key: object) -> bool:
        return isinstance(model_key, str) and model_key in self._providers

    def __getitem__(self, model_key: str) -> IEmbeddingProvider:
        return self.get(model_key)

    def __iter__(self) -> Iterator[IEmbeddingProvider]:
        return iter(self._providers.values())

    def __len__(self) -> int:
        return len(self._providers)


class EmbeddingProviderResolver:
    """Thin resolver wrapper over an EmbeddingProviderRegistry."""

    def __init__(
        self,
        registry: EmbeddingProviderRegistry | None = None,
        *,
        providers: Iterable[IEmbeddingProvider] = (),
        include_hash: bool = True,
    ) -> None:
        self._registry = registry or EmbeddingProviderRegistry(
            providers,
            include_hash=include_hash,
        )

    @property
    def registry(self) -> EmbeddingProviderRegistry:
        return self._registry

    def resolve(self, model_key: str | None = None) -> IEmbeddingProvider:
        return self._registry.resolve(model_key)

    get = resolve


EmbeddingRegistry = EmbeddingProviderRegistry
EmbeddingResolver = EmbeddingProviderResolver
EmbeddingProvider = IEmbeddingProvider
DeterministicHashEmbeddingProvider = HashEmbeddingProvider


def resolve_embedding_provider(
    model_key: str | None = None,
    *,
    registry: EmbeddingProviderRegistry | None = None,
    providers: Iterable[IEmbeddingProvider] | None = None,
) -> IEmbeddingProvider:
    key = HASH_MODEL_KEY if model_key is None else model_key
    if registry is not None:
        return registry.resolve(key)
    if providers is not None:
        local = EmbeddingProviderRegistry(providers, include_hash=True)
        return local.resolve(key)
    if key == HASH_MODEL_KEY:
        return HashEmbeddingProvider()
    raise EmbeddingProviderNotFoundError(f"embedding provider for model_key {key!r} not found")


get_embedding_provider = resolve_embedding_provider

__all__ = [
    "get_embedding_provider",
    "DeterministicHashEmbeddingProvider",
    "EmbeddingProvider",
    "EmbeddingResolver",
    "EmbeddingRegistry",
    "DEFAULT_HASH_DIMENSION",
    "DEFAULT_BATCH",
    "DEFAULT_MAX_TOKENS",
    "HASH_DIMENSION",
    "HASH_MODEL_ID",
    "HASH_MODEL_KEY",
    "HASH_PROVIDER_ID",
    "EmbeddingBatch",
    "EmbeddingError",
    "EmbeddingModelMismatchError",
    "EmbeddingModelSpec",
    "EmbeddingProviderNotFoundError",
    "EmbeddingProviderRegistry",
    "EmbeddingProviderResolver",
    "EmbeddingRequest",
    "EmbeddingResult",
    "EmbeddingValidationError",
    "HashEmbeddingProvider",
    "IEmbeddingProvider",
    "resolve_embedding_provider",
]
